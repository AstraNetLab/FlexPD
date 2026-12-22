"""Double DQN 训练脚本（与 train_pairwise.py 的 bandit 方案完全独立）。

与 bandit 版的区别：
- 使用时序 DDQN 损失: Q(s, a) → r + γ·max_{a'} Q_target(s', a')
- 保留 target 网络，定期硬同步
- 完整 transition（s, a, r, s', done）存入 replay buffer
- reward 函数由 reward_mode 选择：goodput（v2，与 token goodput 同向）/ legacy（原口径）

特征口径 v7：state = [EWMA 任务难度 ×2, p/d 健康度, 积压趋势, pair_scale, cap_scale]，
pair 6 维不变；改维度后旧 checkpoint 会因 FEATURE_VERSION 校验而拒绝加载。

训练流程（课程学习）：
1. QPS 课程：4 → 4,5 → 4,5,6 → 4,5,6,7 → 4,5,6,7,8，
   每阶段每个 QPS 各 episodes_per_qps（默认 100）个 episode；
2. 随机增减池：再跑 topology_episodes（默认 400）个 episode，
   按 topology_dropout_prob / topology_expand_prob 随机 drop / expand 池子。

权重独立存到 checkpoints_ddqn/，不覆盖 bandit 训练的 checkpoints/latest.pt。

用法：

    # 从仓库根目录（FlexPD）
    cd E:\\FILES\\SDN\\MyProject\\FlexPD2\\FlexPD
    python -m simulator_v5.rl.training.train_ddqn            # 完整课程（约 1900 ep）
    python -m simulator_v5.rl.training.train_ddqn --device cuda
    python -m simulator_v5.rl.training.train_ddqn --episodes-per-qps 50 --topology-episodes 100
    python -m simulator_v5.rl.training.train_ddqn --pso-pretrain   # 先做 PSO 教师预训练
    python -m simulator_v5.rl.training.train_ddqn --no-curriculum --train-qps 50,60,70

    # 训练完成后跨拓扑评测（seed 可复现）
    python -m simulator_v5.rl.analysis.eval_topologies \\
        --model-path simulator_v5/checkpoints_ddqn/latest.pt --qps 4,5,6,7,8 --rounds 3
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# 允许两种运行方式
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulator_v5.env.simulator import BanditEnv  # type: ignore
    from simulator_v5.env.topology import DEFAULT_DATASET  # type: ignore
    from simulator_v5.controller.slo_config import SLO_TTFT_MS  # type: ignore
    from simulator_v5.rl.training.train_pairwise import (  # type: ignore
        make_env_args, reference_tokens, resolve_dataset, resolve_reward_fn,
    )
else:
    from ...env.simulator import BanditEnv
    from ...env.topology import DEFAULT_DATASET
    from ...controller.slo_config import SLO_TTFT_MS
    from .train_pairwise import make_env_args, reference_tokens, resolve_dataset, resolve_reward_fn


def _torch_deps():
    if __package__ in (None, ""):
        from simulator_v5.rl.agents.ddqn import (  # type: ignore
            PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path,
        )
        from simulator_v5.rl.training.replay_buffer import ReplayBuffer  # type: ignore
        from simulator_v5.rl.training.trainer import train_step_ddqn  # type: ignore
    else:
        from ..agents.ddqn import PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path
        from .replay_buffer import ReplayBuffer
        from .trainer import train_step_ddqn
    return PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path, ReplayBuffer, train_step_ddqn


# ============================================================================
# 全局配置（与 train_pairwise.py 保持相近的超参方便对比）
# ============================================================================
_DEFAULT_CHECKPOINT_DIR = str(Path(__file__).resolve().parents[2] / "checkpoints_ddqn")

CONFIG = {
    # ---- 训练 ----
    # episodes=None 表示由课程表自动推导（见 curriculum）；可用 --episodes 截断
    "episodes": None,
    "limit": 1000,
    "qps": 6,                            # evaluate 默认值
    "train_qps": [4, 5, 6, 7, 8],        # 无课程时的轮转池（兼容旧配置）
    # 课程学习：QPS 逐级扩圈；每个阶段里每个 QPS 各跑 episodes_per_qps 个 episode
    #   阶段1: 4 → 阶段2: 4,5 → ... → 阶段5: 4,5,6,7,8
    "curriculum": {
        "qps_stages": [[4], [4, 5], [4, 5, 6], [4, 5, 6, 7], [4, 5, 6, 7, 8]],
        "episodes_per_qps": 100,
    },
    # QPS 课程结束后，再跑若干个"随机增减池"的 episode
    "topology_episodes": 400,
    "topology_dropout_prob": 0.25,
    "topology_expand_prob": 0.50,
    "eval_qps": {"main": 6, "low": 4},
    # None=全局统一 SLO；"tier"=QoServe 风格逐请求 SLO 分档（tight/medium/loose）
    "per_request_slo": None,
    "seed": 42,
    "lr": 3e-4,
    "batch_size": 256,
    "buffer_capacity": 100_000,
    # gamma 扫描建议：0.0 / 0.05 / 0.1 / 0.5 / 0.99。
    # 当前系统里 s→s' 的转移中只有一小部分由 (s,a) 因果决定（请求属性是外生随机变量），
    # 大部分转移来自其他请求的到达/完成。因此把 gamma 设小让 DDQN 更接近 bandit
    # 回归：target ≈ r + 很小的 γ·噪声 ≈ r。target 网络的稳定训练价值仍然保留。
    "gamma": 0.05,                       # DQN 折扣因子（默认小值，时序 target 近似消失）
    "target_sync_episodes": 5,           # 每 N 个 episode 硬同步一次 target 网络
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_episodes": None,          # None = 按总 episode 的 80% 自动设置
    "updates_per_step": 4,
    "hidden": 128,
    # 特征口径 v7：双塔 dueling，7 维 state + 6 维 pair
    "state_dim": 7,
    "pair_dim": 6,
    # 标称链路带宽 / RTT（实机前端显示数值）
    "local_bandwidth_mbps": 20000.0,
    "cross_bandwidth_mbps": 1000.0,
    "local_rtt_ms": 0.05,
    "cross_rtt_ms": 2.0,
    # 与评测口径对齐：3P3D × 2 实例 + 机器级网卡共享（750Mbps / PS）
    "instances_per_pool": 2,
    "enable_nic_sharing": True,
    "nic_bandwidth_mbps": 750.0,
    "nic_efficiency": 1.0,
    "nic_queue": "ps",
    # 训练集：与 qps_scan / 评测一致的 Azure trace（前 1000 条，按 seed 打乱到达顺序）
    "dataset": str(Path(__file__).resolve().parents[2] / "dataset" / "data"
                   / "AzureLLMInferenceTrace_conv_hot_1hour.csv"),
    "eval_dataset": None,               # None=评估集跟随训练集，也可单独指定
    "dataset_pool_limit": 1000,
    # 42 = 每 episode 在固定前缀内按 (shuffle_seed + episode_seed) 重新抽样，
    # 保证训练有多样性；复现时固定 seed 即可。
    "shuffle_seed": 42,
    "pool_dropout_prob": 0.0,
    "pool_expand_prob": 0.0,
    "min_pools_per_side": 2,
    # legacy=原奖励（token权重×时延质量）；goodput=新奖励（累加后正比于 token goodput）
    "reward_mode": "legacy",
    "eval_every": 10,
    "eval_episodes": 1,
    "checkpoint_every": 50,          # 每 N 个 episode 保存一次快照（0=不保存定期快照）
    "device": "cuda",
    "mode": "train",
    "init_model": None,               # PSO 监督预训练权重（None=随机初始化）
    # ---- 二级调度覆盖（None=沿用 learned_scorer 默认的 slo_aware）----
    "instance_prefill_policy": None,
    "instance_decode_policy": None,
    "log_csv": str(Path(_DEFAULT_CHECKPOINT_DIR) / "train_log.csv"),
    "checkpoint_dir": _DEFAULT_CHECKPOINT_DIR,
}


def greedy_action(model, obs, epsilon: float, device: str) -> int:
    import torch

    valid = np.flatnonzero(obs.mask)
    if np.random.rand() < epsilon:
        return int(np.random.choice(valid))
    state = torch.from_numpy(obs.state).unsqueeze(0).to(device)
    pf = torch.from_numpy(obs.pair_feats).unsqueeze(0).to(device)
    mask = torch.from_numpy(obs.mask).unsqueeze(0).to(device)
    with torch.no_grad():
        q = model(state, pf, mask)
    return int(q.argmax(-1).item())


def _linear_decay(start: float, end: float, ep: int, decay: int) -> float:
    if decay <= 0:
        return end
    frac = min(1.0, ep / float(decay))
    return start + (end - start) * frac


def initialize_models(config: dict, device: str):
    """创建 online + target 网络；若指定 init_model 则加载并严格校验。

    online 加载后切到 train mode；target 严格复制 online 权重并冻结。
    optimizer / replay buffer 始终新建，不恢复旧状态。
    """
    PairwiseScorer, _save, _load, _resolve, ReplayBuffer, train_step = _torch_deps()

    init_model = config.get("init_model")
    if init_model:
        path = Path(init_model).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"init_model 不存在: {path}")
        model = _load(path, map_location="cpu")
        expected = (config["state_dim"], config["pair_dim"], config["hidden"])
        actual = (model.state_dim, model.pair_dim, model.hidden)
        if actual != expected:
            raise ValueError(
                f"init_model 维度不匹配: state_dim={model.state_dim}, pair_dim={model.pair_dim}, "
                f"hidden={model.hidden}（期望 state_dim={config['state_dim']}, "
                f"pair_dim={config['pair_dim']}, hidden={config['hidden']}）"
            )
        model = model.to(device)
    else:
        model = PairwiseScorer(
            state_dim=config["state_dim"],
            pair_dim=config["pair_dim"],
            hidden=config["hidden"],
        ).to(device)
    model.train()

    target_model = PairwiseScorer(
        state_dim=config["state_dim"],
        pair_dim=config["pair_dim"],
        hidden=config["hidden"],
    ).to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad = False
    return model, target_model


def _save_training_curves(log_path: Path, out_path: Path) -> None:
    """训练结束后画总曲线 + 按 QPS 的奖励曲线。"""
    try:
        from ..analysis.analyze_training import plot_curves, plot_reward_by_qps
    except ImportError:
        try:
            from simulator_v5.rl.analysis.analyze_training import (  # type: ignore
                plot_curves, plot_reward_by_qps,
            )
        except ImportError:
            print("无法导入 analyze_training 绘图函数，跳过绘图。")
            return
    try:
        plot_curves(log_path, out_path)
    except Exception as exc:
        print(f"总曲线绘图失败（不影响训练结果）: {exc}")
    try:
        plot_reward_by_qps(log_path, out_path.parent / "reward_by_qps.png")
    except Exception as exc:
        print(f"按 QPS 奖励绘图失败（不影响训练结果）: {exc}")


# ============================================================================
# 评估
# ============================================================================

def evaluate(model, config, episodes: int = 1, qps: float = None) -> dict:
    if config.get("eval_dataset"):
        config = {**config, "dataset": config["eval_dataset"]}
    qps = config["qps"] if qps is None else qps
    totals = {"all_slo": 0.0, "goodput": 0.0, "ttft_p99": 0.0, "reward": 0.0}
    reward_fn = resolve_reward_fn(config.get("reward_mode", "goodput"))
    for i in range(episodes):
        env_args = make_env_args(config["limit"], qps, config)
        env = BanditEnv()
        env.reset(args=env_args)
        ref_tokens = reference_tokens(dataset_path=config.get("dataset"))
        while not env.done:
            obs = env.peek_observation()
            if obs is None:
                env.step(0)
                continue
            a = greedy_action(model, obs, 0.0, config["device"])
            env.step(a)
        result = env.get_result()
        att = result["slo_attainment"]
        totals["all_slo"] += att["all"]
        totals["goodput"] += result["goodput_tokens_per_second"]
        totals["ttft_p99"] += result["latency"]["ttft"]["p99"]
        records = result["request_records"]
        if records:
            totals["reward"] += float(np.mean([
                reward_fn(
                    SimpleNamespace(
                        ttft_ms=r["ttft_ms"],
                        tpot_ms=r["tpot_ms"],
                        e2e_ms=r["e2e_ms"],
                        slo_ttft_ms=env_args.slo_ttft_ms,
                        slo_tpot_ms=env_args.slo_tpot_ms,
                        slo_e2e_ms=env_args.slo_e2e_ms,
                        prompt_tokens=r.get("prompt_tokens", 0),
                        response_tokens=r.get("response_tokens", 0),
                    ),
                    ref_tokens,
                )
                for r in records
            ]))
    return {k: v / max(1, episodes) for k, v in totals.items()}


# ============================================================================
# 课程学习
# ============================================================================

def build_curriculum(config: dict):
    """生成逐 episode 课程表 ``[(qps, stage_idx, is_topology)]``。

    QPS 阶段按 ``qps_stages`` 逐级扩圈（4 → 4,5 → 4,5,6 → ...），每个阶段内
    每个 QPS 各跑 ``episodes_per_qps`` 个 episode，阶段内按列表顺序交替。
    之后追加 ``topology_episodes`` 个随机增减池的 episode，QPS 在最后一阶段内轮转。
    """
    curriculum = config.get("curriculum") or {}
    stages = curriculum.get("qps_stages") or [config["train_qps"]]
    per_qps = int(curriculum.get("episodes_per_qps", 100))
    plan = []
    for stage_idx, stage in enumerate(stages):
        stage_qps = [float(q) for q in stage]
        for _ in range(per_qps):
            for qps in stage_qps:
                plan.append((qps, stage_idx, False))
    topo_eps = int(config.get("topology_episodes", 0) or 0)
    topo_qps = [float(q) for q in stages[-1]]
    for i in range(topo_eps):
        plan.append((topo_qps[i % len(topo_qps)], len(stages), True))
    return plan


# ============================================================================
# 训练
# ============================================================================

def train(config: dict) -> object:
    import torch

    PairwiseScorer, _save, _load, _resolve, ReplayBuffer, train_step = _torch_deps()

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    device = config["device"]
    model, target_model = initialize_models(config, device)

    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    buffer = ReplayBuffer(config["buffer_capacity"], mode="ddqn")
    reward_fn = resolve_reward_fn(config.get("reward_mode", "goodput"))

    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(config["log_csv"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    # 列名与 train_pairwise.py 完全对齐，便于 analyze_training.py 统一画图
    log_writer.writerow(["episode", "step", "epsilon", "loss", "mean_reward", "cumsum_r",
                         "buffer_size", "eval_all_slo", "eval_goodput", "eval_ttft_p99",
                         "episode_sec", "sim_sec", "eval_reward",
                         "qps", "eval_all_slo_low", "eval_goodput_low", "eval_reward_low",
                         "train_goodput", "target_synced", "stage", "topology",
                         "n_prefill_pools", "n_decode_pools"])

    eval_dataset = config.get("eval_dataset") or config.get("dataset", DEFAULT_DATASET)
    plan = build_curriculum(config)
    n_episodes = min(int(config["episodes"]), len(plan)) if config.get("episodes") else len(plan)
    eps_decay = int(config.get("eps_decay_episodes") or max(1, int(0.8 * n_episodes)))
    print(f"train_dataset={Path(config.get('dataset', DEFAULT_DATASET)).resolve()}")
    print(f"eval_dataset={Path(eval_dataset).resolve()}")
    init_model = config.get("init_model")
    init_display = str(Path(init_model).resolve()) if init_model else "random"
    print(f"device={device} episodes={n_episodes} limit={config['limit']} "
          f"reward_mode={config.get('reward_mode', 'goodput')} "
          f"pool_limit={config.get('dataset_pool_limit')} "
          f"curriculum_stages={config.get('curriculum', {}).get('qps_stages')} "
          f"topology_episodes={config.get('topology_episodes')} "
          f"eval_qps={config['eval_qps']} "
          f"gamma={config['gamma']} target_sync_ep={config['target_sync_episodes']} "
          f"updates_per_step={config['updates_per_step']} eps_decay={eps_decay} "
          f"init_model={init_display}")

    # 各指标最优值：all_slo / goodput 越高越好，ttft_p99 越低越好
    best_metrics = {"all_slo": float("-inf"), "goodput": float("-inf"), "ttft_p99": float("inf")}

    for ep in range(n_episodes):
        # 硬同步 target 网络
        do_target_sync = (ep % config["target_sync_episodes"] == 0)
        if do_target_sync:
            target_model.load_state_dict(model.state_dict())

        env = BanditEnv()
        train_qps, stage_idx, is_topology = plan[ep]
        ep_config = config
        if is_topology:
            # 随机增减池：drop / expand 概率生效，环境 seed=config.seed+ep 保证可复现
            ep_config = {
                **config,
                "pool_dropout_prob": config.get("topology_dropout_prob", 0.25),
                "pool_expand_prob": config.get("topology_expand_prob", 0.5),
            }
        obs = env.reset(
            seed=config["seed"] + ep,
            args=make_env_args(config["limit"], train_qps, ep_config),
        )
        ref_tokens = reference_tokens(dataset_path=config.get("dataset"))
        eps = _linear_decay(config["eps_start"], config["eps_end"], ep, eps_decay)

        pending_map = {}   # request_id → buffer 写入索引（延迟回填 reward）
        step_idx = 0
        rewards_this_ep = []
        cum_r = 0.0
        slo_tokens_ep = 0
        last_done_ms = 0.0
        ep_t0 = time.perf_counter()
        sim_sec = 0.0
        update_sec = 0.0
        n_updates = 0

        while not env.done:
            a = greedy_action(model, obs, eps, device)
            idx = buffer.push(
                obs.state.copy(), obs.pair_feats.copy(), obs.mask.copy(),
                a,
                r=None,  # reward 延迟回填
                s_next=None, pf_next=None, mask_next=None, done=False,
            )
            rid = obs.current_request["request_id"] if obs.current_request else None
            if rid is not None:
                pending_map[rid] = idx

            _t = time.perf_counter()
            result = env.step(a)
            sim_sec += time.perf_counter() - _t

            # 回填 reward：请求完成时按 reward_mode 计算
            for rec in result.completed:
                last_done_ms = max(last_done_ms, float(rec.completed_ms))
                if (rec.ttft_ms <= rec.slo_ttft_ms and rec.tpot_ms <= rec.slo_tpot_ms
                        and rec.e2e_ms <= rec.slo_e2e_ms):
                    slo_tokens_ep += int(rec.prompt_tokens) + int(rec.response_tokens)
                if rec.request_id in pending_map:
                    trans_idx = pending_map.pop(rec.request_id)
                    r = reward_fn(rec, ref_tokens)
                    buffer.set_reward(trans_idx, r)
                    rewards_this_ep.append(r)
                    cum_r += r

            # 写入 s_next / done：env.step 后更新刚 push 的那条 transition
            slot = buffer._slots[idx % buffer.capacity]
            if slot is not None and slot["idx"] == idx:
                if result.observation is not None:
                    slot["s_next"] = result.observation.state.copy()
                    slot["pf_next"] = result.observation.pair_feats.copy()
                    slot["mask_next"] = result.observation.mask.copy()
                    slot["done"] = False
                else:
                    # env 已结束：done=True，s_next 用 dummy 占位（target 会被清零不会被用到）
                    slot["s_next"] = np.zeros_like(slot["s"])
                    slot["pf_next"] = np.zeros_like(slot["pf"])
                    slot["mask_next"] = np.ones_like(slot["mask"])
                    slot["done"] = True

            loss = 0.0
            if len(buffer) >= config["batch_size"]:
                _t = time.perf_counter()
                for _ in range(config["updates_per_step"]):
                    loss = train_step(model, target_model, buffer, opt,
                                      config["batch_size"], config["gamma"], device)
                update_sec += time.perf_counter() - _t
                n_updates += config["updates_per_step"]

            step_idx += 1
            obs = result.observation
            if obs is None:
                # 没有新的决策点，手动推进一下让 env 继续走到下一个决策点
                _ = env.step(0)
                obs = env.peek_observation()

        mean_r = float(np.mean(rewards_this_ep)) if rewards_this_ep else 0.0
        train_goodput = (slo_tokens_ep / (last_done_ms / 1000.0)) if last_done_ms > 0 else 0.0

        eval_metrics = {"all_slo": "", "goodput": "", "ttft_p99": "", "reward": "",
                        "all_slo_low": "", "goodput_low": "", "reward_low": ""}
        do_eval = ep % config["eval_every"] == 0 or ep == n_episodes - 1
        if do_eval:
            main = evaluate(model, config, config["eval_episodes"], qps=config["eval_qps"]["main"])
            low = evaluate(model, config, config["eval_episodes"], qps=config["eval_qps"]["low"])
            eval_metrics = {**main,
                            "all_slo_low": low["all_slo"],
                            "goodput_low": low["goodput"],
                            "reward_low": low["reward"]}
            # 各指标分别保存最优权重；best.pt 保留为 all_slo 最优（向后兼容）
            cur_slo = float(eval_metrics["all_slo"])
            if cur_slo > best_metrics["all_slo"]:
                best_metrics["all_slo"] = cur_slo
                _save(model, checkpoint_dir / "best.pt")
            cur_goodput = float(eval_metrics["goodput"])
            if cur_goodput > best_metrics["goodput"]:
                best_metrics["goodput"] = cur_goodput
                _save(model, checkpoint_dir / "best_goodput.pt")
            cur_p99 = float(eval_metrics["ttft_p99"])
            if cur_p99 < best_metrics["ttft_p99"]:
                best_metrics["ttft_p99"] = cur_p99
                _save(model, checkpoint_dir / "best_ttft_p99.pt")

        ep_sec = time.perf_counter() - ep_t0
        if do_eval:
            print(f"[ep {ep:03d}] eps={eps:.3f} loss={loss:.4f} "
                  f"mean_r={mean_r:+.3f} cum={cum_r:.1f} "
                  f"slo@{config['eval_qps']['main']:.0f}={eval_metrics['all_slo']:.4f} "
                  f"slo@{config['eval_qps']['low']:.0f}={eval_metrics['all_slo_low']:.4f} "
                  f"goodput={eval_metrics['goodput']:.1f} tg={train_goodput:.0f} "
                  f"target={'✓' if do_target_sync else '·'} | {ep_sec:.1f}s "
                  f"(sim {sim_sec:.1f} / update {update_sec:.1f}[{n_updates}]) "
                  f"qps={train_qps:.0f} buf={len(buffer)}")

        log_writer.writerow([ep, step_idx, f"{eps:.4f}", f"{loss:.5f}", f"{mean_r:.4f}",
                             f"{cum_r:.3f}", len(buffer), eval_metrics["all_slo"],
                             eval_metrics["goodput"], eval_metrics["ttft_p99"],
                             f"{ep_sec:.2f}", f"{sim_sec:.2f}", eval_metrics["reward"],
                             f"{train_qps:g}", eval_metrics["all_slo_low"],
                             eval_metrics["goodput_low"], eval_metrics["reward_low"],
                             f"{train_goodput:.1f}", 1 if do_target_sync else 0,
                             stage_idx, 1 if is_topology else 0,
                             len(env.prefill_pools), len(env.decode_pools)])
        log_file.flush()

        _save(model, checkpoint_dir / "latest.pt")
        checkpoint_every = int(config.get("checkpoint_every", 0) or 0)
        if checkpoint_every > 0 and (ep + 1) % checkpoint_every == 0:
            _save(model, checkpoint_dir / f"scorer_ep{ep}.pt")

    log_file.close()
    curves_path = checkpoint_dir / "training_curves.png"
    _save_training_curves(log_path, curves_path)
    print(f"DDQN 训练完成。权重 -> {checkpoint_dir.resolve()}, 日志 -> {log_path.resolve()}")
    if best_metrics["all_slo"] > float("-inf"):
        print(
            f"最优权重: all_slo={best_metrics['all_slo']:.4f}, "
            f"goodput={best_metrics['goodput']:.1f}, "
            f"ttft_p99={best_metrics['ttft_p99']:.1f}ms"
        )
    print(f"对比 bandit 训练的权重：{Path(__file__).resolve().parents[3] / 'checkpoints' / 'latest.pt'}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Double DQN 训练（与 bandit 方案独立）")
    parser.add_argument("--device", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument(
        "--dataset", default=None,
        help="训练数据集：azure / burstgpt，或自定义 CSV 文件路径",
    )
    parser.add_argument(
        "--eval-dataset", default=None,
        help="评估数据集：azure / burstgpt，或自定义 CSV 文件路径；缺省跟随训练集",
    )
    parser.add_argument(
        "--init-model", default=None,
        help="PSO 监督预训练权重（.pt）；不指定则随机初始化",
    )
    parser.add_argument("--episodes-per-qps", type=int, default=None,
                        help="课程每个阶段里每个 QPS 的 episode 数（默认 100）")
    parser.add_argument("--topology-episodes", type=int, default=None,
                        help="QPS 课程结束后随机增减池的 episode 数（默认 400）")
    parser.add_argument("--no-curriculum", action="store_true",
                        help="关闭课程学习，退回 train_qps 轮转")
    parser.add_argument("--checkpoint-dir", default=None, help="权重与日志输出目录")
    parser.add_argument("--limit", type=int, default=None, help="每个 episode 的请求数（默认 1000）")
    parser.add_argument("--eval-every", type=int, default=None, help="每 N 个 episode 评估一次")
    parser.add_argument("--eval-episodes", type=int, default=None, help="每次评估跑几轮")
    parser.add_argument("--updates-per-step", type=int, default=None, help="每个 step 的梯度更新次数")
    parser.add_argument("--batch-size", type=int, default=None, help="replay batch size")
    parser.add_argument("--pso-pretrain", action="store_true",
                        help="训练前先跑 PSO 教师监督预训练，并用其 latest.pt 初始化")
    args = parser.parse_args()
    if args.device:
        CONFIG["device"] = args.device
    if args.episodes is not None:
        CONFIG["episodes"] = args.episodes
    if args.episodes_per_qps is not None:
        CONFIG["curriculum"]["episodes_per_qps"] = args.episodes_per_qps
    if args.topology_episodes is not None:
        CONFIG["topology_episodes"] = args.topology_episodes
    if args.no_curriculum:
        CONFIG["curriculum"] = {"qps_stages": [CONFIG["train_qps"]], "episodes_per_qps": 1}
        CONFIG["topology_episodes"] = 0
        CONFIG["episodes"] = CONFIG["episodes"] or 300
    if args.checkpoint_dir:
        CONFIG["checkpoint_dir"] = args.checkpoint_dir
        CONFIG["log_csv"] = str(Path(args.checkpoint_dir) / "train_log.csv")
    if args.limit is not None:
        CONFIG["limit"] = args.limit
        CONFIG["dataset_pool_limit"] = args.limit
    if args.eval_every is not None:
        CONFIG["eval_every"] = args.eval_every
    if args.eval_episodes is not None:
        CONFIG["eval_episodes"] = args.eval_episodes
    if args.updates_per_step is not None:
        CONFIG["updates_per_step"] = args.updates_per_step
    if args.batch_size is not None:
        CONFIG["batch_size"] = args.batch_size
    try:
        CONFIG["dataset"] = resolve_dataset(args.dataset or CONFIG["dataset"])
        CONFIG["eval_dataset"] = (
            resolve_dataset(args.eval_dataset) if args.eval_dataset else CONFIG["dataset"]
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.init_model:
        CONFIG["init_model"] = args.init_model
    if args.pso_pretrain:
        CONFIG["init_model"] = _run_pso_pretrain(CONFIG, parser)
    train(CONFIG)


def _run_pso_pretrain(config: dict, parser) -> str:
    """调用 PSO 教师监督预训练脚本（独立进程），返回其 latest.pt 路径。"""
    import subprocess

    out_dir = Path(config["checkpoint_dir"]) / "pso_pretrain"
    cmd = [
        sys.executable, "-m", "simulator_v5.rl.training.train_pso_supervised",
        "--mode", "both",
        "--datasets", str(config["dataset"]),
        "--qps", ",".join(str(q) for q in (config["curriculum"]["qps_stages"][-1])),
        "--limit", str(config["limit"]),
        "--device", str(config["device"]),
        "--seed", str(config["seed"]),
        "--output-dir", str(out_dir),
    ]
    print("PSO 预训练:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=str(Path(__file__).resolve().parents[3]))
    except Exception as exc:  # noqa: BLE001
        parser.error(f"PSO 预训练失败: {exc}")
    return str(out_dir / "latest.pt")


if __name__ == "__main__":
    main()
