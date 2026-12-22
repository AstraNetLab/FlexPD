"""Double DQN 训练脚本（与 train_pairwise.py 的 bandit 方案完全独立）。

与 bandit 版的区别：
- 使用时序 DDQN 损失: Q(s, a) → r + γ·max_{a'} Q_target(s', a')
- 保留 target 网络，定期硬同步
- 完整 transition（s, a, r, s', done）存入 replay buffer
- reward 函数由 reward_mode 选择：goodput（v2，与 token goodput 同向）/ legacy（原口径）

权重独立存到 checkpoints_ddqn/，不覆盖 bandit 训练的 checkpoints/latest.pt。

用法：

    # 从仓库根目录（FlexPD）
    cd E:\\FILES\\SDN\\MyProject\\FlexPD2\\FlexPD
    python -m simulator.controller.train_ddqn

    # 直接跑脚本
    python simulator\\controller\\train_ddqn.py

    # 常用覆盖参数
    python -m simulator.controller.train_ddqn --episodes 300 --device cuda
    python -m simulator.controller.train_ddqn --dataset azure --eval-dataset azure
    python -m simulator.controller.train_ddqn --dataset burstgpt --eval-dataset azure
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simulator.controller.rl_env import BanditEnv  # type: ignore
    from simulator.controller.controller_bandwidth_simulation import DEFAULT_DATASET  # type: ignore
    from simulator.controller.slo_config import SLO_TTFT_MS  # type: ignore
    from simulator.controller.train_pairwise import (  # type: ignore
        make_env_args, reference_tokens, resolve_dataset, resolve_reward_fn,
    )
else:
    from .rl_env import BanditEnv
    from .controller_bandwidth_simulation import DEFAULT_DATASET
    from .slo_config import SLO_TTFT_MS
    from .train_pairwise import make_env_args, reference_tokens, resolve_dataset, resolve_reward_fn


def _torch_deps():
    if __package__ in (None, ""):
        from simulator.controller.pairwise_scorer import (  # type: ignore
            PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path,
        )
        from simulator.controller.replay_buffer import ReplayBuffer  # type: ignore
        from simulator.controller.trainer import train_step_ddqn  # type: ignore
    else:
        from .pairwise_scorer import PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path
        from .replay_buffer import ReplayBuffer
        from .trainer import train_step_ddqn
    return PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path, ReplayBuffer, train_step_ddqn


# ============================================================================
# 全局配置（与 train_pairwise.py 保持相近的超参方便对比）
# ============================================================================
_DEFAULT_CHECKPOINT_DIR = str(Path(__file__).resolve().parents[1] / "checkpoints_ddqn")

CONFIG = {
    # ---- 训练 ----
    "episodes": 300,
    "limit": 1000,
    "qps": 60,                           # evaluate 默认值
    "train_qps": [50, 60, 70],           # 轮转每 3 个 episode 走一圈，与 bandit/v2 一致
    "eval_qps": {"main": 60, "low": 10},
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
    "eps_decay_episodes": 200,
    "updates_per_step": 4,
    "hidden": 128,
    # 特征口径 v6：双塔 dueling，5 维 state + 6 维 pair
    "state_dim": 5,
    "pair_dim": 6,
    # 标称链路带宽 / RTT（实机前端显示数值）
    "local_bandwidth_mbps": 20000.0,
    "cross_bandwidth_mbps": 1000.0,
    "local_rtt_ms": 0.05,
    "cross_rtt_ms": 0.2,
    # 临时回归：最初使用的 BurstGPT 前 1000 条、固定顺序，隔离 v3 模型输入的影响
    "dataset": str(Path(__file__).resolve().parents[1] / "dataset" / "BurstGPT_1.csv"),
    "eval_dataset": None,               # None=评估集跟随训练集，也可单独指定
    "dataset_pool_limit": 1000,
    "shuffle_seed": None,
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
    """训练结束后画训练曲线。优先复用 simulator_v3 的 plot_curves。"""
    try:
        from .analyze_training import plot_curves
    except ImportError:
        try:
            from simulator.controller.analyze_training import plot_curves  # type: ignore
        except ImportError:
            print("无法导入 analyze_training.plot_curves，跳过绘图。")
            return
    try:
        plot_curves(log_path, out_path)
    except Exception as exc:
        print(f"绘图失败（不影响训练结果）: {exc}")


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
                         "train_goodput", "target_synced"])

    eval_dataset = config.get("eval_dataset") or config.get("dataset", DEFAULT_DATASET)
    print(f"train_dataset={Path(config.get('dataset', DEFAULT_DATASET)).resolve()}")
    print(f"eval_dataset={Path(eval_dataset).resolve()}")
    init_model = config.get("init_model")
    init_display = str(Path(init_model).resolve()) if init_model else "random"
    print(f"device={device} episodes={config['episodes']} limit={config['limit']} "
          f"reward_mode={config.get('reward_mode', 'goodput')} "
          f"pool_limit={config.get('dataset_pool_limit')} "
          f"train_qps={config['train_qps']} eval_qps={config['eval_qps']} "
          f"gamma={config['gamma']} target_sync_ep={config['target_sync_episodes']} "
          f"updates_per_step={config['updates_per_step']} "
          f"init_model={init_display}")

    # 各指标最优值：all_slo / goodput 越高越好，ttft_p99 越低越好
    best_metrics = {"all_slo": float("-inf"), "goodput": float("-inf"), "ttft_p99": float("inf")}

    for ep in range(config["episodes"]):
        # 硬同步 target 网络
        do_target_sync = (ep % config["target_sync_episodes"] == 0)
        if do_target_sync:
            target_model.load_state_dict(model.state_dict())

        env = BanditEnv()
        qps_list = config["train_qps"]
        train_qps = float(qps_list[ep % len(qps_list)])
        obs = env.reset(
            seed=config["seed"] + ep,
            args=make_env_args(config["limit"], train_qps, config),
        )
        ref_tokens = reference_tokens(dataset_path=config.get("dataset"))
        eps = _linear_decay(config["eps_start"], config["eps_end"], ep, config["eps_decay_episodes"])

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
        do_eval = ep % config["eval_every"] == 0 or ep == config["episodes"] - 1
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
                             f"{train_qps:.0f}", eval_metrics["all_slo_low"],
                             eval_metrics["goodput_low"], eval_metrics["reward_low"],
                             f"{train_goodput:.1f}", 1 if do_target_sync else 0])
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
    print(f"对比 bandit 训练的权重：{Path(__file__).resolve().parents[1] / 'checkpoints' / 'latest.pt'}")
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
    args = parser.parse_args()
    if args.device:
        CONFIG["device"] = args.device
    if args.episodes is not None:
        CONFIG["episodes"] = args.episodes
    try:
        CONFIG["dataset"] = resolve_dataset(args.dataset or CONFIG["dataset"])
        CONFIG["eval_dataset"] = (
            resolve_dataset(args.eval_dataset) if args.eval_dataset else CONFIG["dataset"]
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.init_model:
        CONFIG["init_model"] = args.init_model
    train(CONFIG)


if __name__ == "__main__":
    main()
