"""离线反事实数据集：采集与训练。

背景：在线 bandit 训练每个决策只有 1 个动作有监督标签（其余 8 个动作的真实
回报未知），样本效率很低。这个脚本利用仿真器可 clone 的特性，在抽样的决策点
上把 9 个配对**各真的跑一遍**，得到全标签 (s, a, r) 数据集，再离线回归。

train_pairwise.py 的在线训练路径完全不动，两种方式可随时切换。

用法（仓库根目录 E:\\FILES\\SDN\\MyProject 下）：

    # 1) 只采集数据集
    python -m simulator.controller.train_counterfactual --mode collect

    # 2) 只做离线训练（需要先有数据集）
    python -m simulator.controller.train_counterfactual --mode train

    # 3) 采集 + 训练一条龙
    python -m simulator.controller.train_counterfactual --mode both

    # 也可以直接跑脚本
    python simulator\\controller\\train_counterfactual.py --mode both

离线训练产出的权重默认写到 simulator/checkpoints_cf/，不覆盖在线训练的
simulator/checkpoints/latest.pt；对比时记得传 --model-path。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# 允许 `python simulator/controller/train_counterfactual.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simulator.controller.rl_env import PAIRS, BanditEnv  # type: ignore
    from simulator.controller.train_pairwise import (  # type: ignore
        compute_train_reward, evaluate, greedy_action, make_env_args, reference_tokens,
    )
else:
    from .rl_env import PAIRS, BanditEnv
    from .train_pairwise import (
        compute_train_reward, evaluate, greedy_action, make_env_args, reference_tokens,
    )


_DEFAULT_DIR = Path(__file__).resolve().parents[1] / "checkpoints_cf"

CONFIG = {
    # ---- 采集 ----
    # 采集分布必须与在线训练的真实工作负载一致（qps 80-280、limit 1000），
    # 否则离线数据集里 P/D 池几乎没压力，9 个配对奖励差异 <5%，模型学不到
    # 任何决策边界，一到真实高负载就"所有动作都乱选"。
    "collect_episodes": 30,
    "collect_limit": 1000,
    "train_qps_range": (80.0, 280.0),     # 与在线训练 CONFIG["train_qps"] 同区间
    "sample_every": 4,                    # 每 k 个决策采集一次（1000 决策点 → 250 个样本）
    "behavior_eps": 0.3,                  # 采集时的探索率，保证 9 个动作都有覆盖
    "max_rollout_steps": 1500,            # rollout 上限，应 >= collect_limit
    "dataset": str(_DEFAULT_DIR / "cf_dataset.npz"),

    # ---- 离线训练 ----
    "epochs": 500,
    "batch_size": 256,
    "lr": 3e-4,
    "hidden": 128,
    "state_dim": 5,
    "pair_dim": 10,
    "eval_limit": 1000,
    "eval_qps": {"main": 200, "low": 100},
    "eval_every": 10,
    "eval_episodes": 1,

    # ---- 通用 ----
    "seed": 42,
    "device": "cuda",
    "log_csv": str(_DEFAULT_DIR / "train_log_cf.csv"),
    "checkpoint_dir": str(_DEFAULT_DIR),
    "mode": "both",
}


def _deps():
    """延迟导入 torch 相关依赖。"""
    if __package__ in (None, ""):
        from simulator.controller.pairwise_scorer import (  # type: ignore
            PairwiseScorer, load_checkpoint, resolve_checkpoint_path, save_checkpoint,
        )
    else:
        from .pairwise_scorer import (
            PairwiseScorer, load_checkpoint, resolve_checkpoint_path, save_checkpoint,
        )
    return PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path


def _find_record(records, request_id):
    for record in records:
        if record.request_id == request_id:
            return record
    return None


def _behavior_action(obs, model, device, eps: float) -> int:
    valid = np.flatnonzero(obs.mask)
    if model is None:
        return int(np.random.choice(valid))
    if eps > 0 and np.random.rand() < eps:
        return int(np.random.choice(valid))
    return greedy_action(model, obs, 0.0, device)


def _rollout_reward(env, obs, action, request_id, ref_tokens, model, device, config) -> float:
    """在决策点复制一份环境，执行 action 后滚到该请求完成，返回它的训练奖励。

    与在线训练保持完全相同的奖励口径：compute_train_reward(record, ref)。
    """
    sub = env.clone()
    result = sub.step(action)
    record = _find_record(result.completed, request_id)
    steps = 0
    while record is None and not sub.done and steps < config["max_rollout_steps"]:
        next_obs = sub.peek_observation()
        next_action = _behavior_action(next_obs, model, device, 0.0) if next_obs is not None else 0
        result = sub.step(next_action)
        record = _find_record(result.completed, request_id)
        steps += 1
    if record is None:
        return float("nan")
    return compute_train_reward(record, ref_tokens)


# ============================================================================
# 采集
# ============================================================================

def collect(config: dict, device: str) -> Path:
    _scorer, _save, load_checkpoint, resolve_checkpoint_path = _deps()

    model = None
    policy_path = resolve_checkpoint_path(None)
    if Path(policy_path).exists():
        model = load_checkpoint(policy_path).to(device)
        print(f"behavior policy: {Path(policy_path).resolve()}")
    else:
        print("behavior policy: 均匀随机（未找到已有权重）")

    states, feats, masks, rewards, qps_list = [], [], [], [], []
    t_start = time.perf_counter()

    for ep in range(config["collect_episodes"]):
        qps = float(np.random.uniform(*config["train_qps_range"]))
        env = BanditEnv()
        obs = env.reset(
            seed=config["seed"] + ep,
            args=make_env_args(config["collect_limit"], qps),
        )
        # 与在线训练口径一致：全集中位数，token 权重基准
        ref_tokens = reference_tokens()

        ep_t0 = time.perf_counter()
        n_samples = 0
        n_actions = 0
        idx = 0
        while not env.done and obs is not None:
            if idx % config["sample_every"] == 0 and obs.current_request is not None:
                request_id = obs.current_request["request_id"]
                r = np.full(len(PAIRS), np.nan, dtype=np.float32)
                for action in range(len(PAIRS)):
                    if not obs.mask[action]:
                        continue
                    r[action] = _rollout_reward(
                        env, obs, action, request_id, ref_tokens, model, device, config,
                    )
                if not np.all(np.isnan(r)):
                    states.append(obs.state.copy())
                    feats.append(obs.pair_feats.copy())
                    masks.append(obs.mask.copy())
                    rewards.append(r)
                    qps_list.append(qps)
                    n_samples += 1
                    n_actions += int(np.sum(~np.isnan(r)))
            obs = env.step(_behavior_action(obs, model, device, config["behavior_eps"])).observation
            idx += 1

        print(f"[collect {ep:03d}] qps={qps:.1f} 决策 {idx} 采样 {n_samples} "
              f"标签 {n_actions} | {time.perf_counter() - ep_t0:.1f}s")

    if not states:
        raise SystemExit("没有采集到任何样本，请调小 sample_every 或增大 collect_limit")

    dataset = Path(config["dataset"])
    dataset.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset,
        state=np.asarray(states, dtype=np.float32),
        pair_feats=np.asarray(feats, dtype=np.float32),
        mask=np.asarray(masks, dtype=bool),
        rewards=np.asarray(rewards, dtype=np.float32),
        qps=np.asarray(qps_list, dtype=np.float32),
    )

    reward_arr = np.asarray(rewards, dtype=np.float32)
    valid = ~np.isnan(reward_arr)
    full = np.all(valid, axis=1).sum()
    print(f"\n数据集已保存: {dataset.resolve()}")
    print(f"  决策点 {len(states)}，有效 (s,a) 标签 {int(valid.sum())}，"
          f"9 个动作全标签的决策点 {int(full)}")
    print(f"  平均每点有效动作 {valid.sum() / max(1, len(states)):.2f}，"
          f"采集耗时 {(time.perf_counter() - t_start) / 60:.1f} 分钟")
    return dataset


# ============================================================================
# 离线训练
# ============================================================================

def train_offline(config: dict, device: str) -> Path:
    import torch
    import torch.nn.functional as F

    PairwiseScorer, save_checkpoint, _load, _resolve = _deps()

    dataset = Path(config["dataset"])
    if not dataset.exists():
        raise SystemExit(f"找不到数据集: {dataset}\n请先运行 --mode collect")

    data = np.load(dataset)
    state = data["state"]
    feats = data["pair_feats"]
    mask = data["mask"].astype(bool)
    rewards = data["rewards"]
    valid = mask & ~np.isnan(rewards)
    n_samples = int(state.shape[0])
    if n_samples == 0:
        raise SystemExit("数据集为空")

    mu = float(np.nanmean(rewards[valid]))
    sd = float(np.nanstd(rewards[valid]) + 1e-8)
    print(f"dataset: {dataset.resolve()}")
    print(f"  决策点 {n_samples}，有效标签 {int(valid.sum())}，"
          f"平均每点 {valid.sum() / n_samples:.2f} 个动作")
    print(f"  奖励均值 {mu:+.3f}，标准差 {sd:.3f}（训练时做全局标准化）")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    model = PairwiseScorer(
        state_dim=config["state_dim"], pair_dim=config["pair_dim"], hidden=config["hidden"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])

    S = torch.from_numpy(state).to(device)
    Pf = torch.from_numpy(feats).to(device)
    Mk = torch.from_numpy(valid).to(device)
    target = np.where(valid, (rewards - mu) / sd, 0.0).astype(np.float32)
    T = torch.from_numpy(target).to(device)
    pair_mask = torch.from_numpy(mask).to(device)

    eval_config = {
        "limit": config["eval_limit"],
        "qps": config["eval_qps"]["main"],
        "device": device,
        "eval_episodes": config["eval_episodes"],
    }
    ckpt_dir = Path(config["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(config["log_csv"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    # 保持 analyze_training.py 所需列与 train_pairwise.py 一致
    # （离线训练没有分段奖励，因此不写 mean_reward_<stage> 这些列）
    writer.writerow(["episode", "step", "epsilon", "loss", "mean_reward",
                     "buffer_size", "eval_all_slo", "eval_goodput", "eval_ttft_p99",
                     "episode_sec", "sim_sec", "eval_reward",
                     "qps", "eval_all_slo_low", "eval_goodput_low", "eval_reward_low"])

    for epoch in range(config["epochs"]):
        ep_t0 = time.perf_counter()
        model.train()
        perm = np.random.permutation(n_samples)
        losses = []
        picked = []
        for start in range(0, n_samples, config["batch_size"]):
            idx = perm[start:start + config["batch_size"]]
            b_idx = torch.from_numpy(idx).to(device)
            q = model(S[b_idx], Pf[b_idx], pair_mask[b_idx])
            b_valid = Mk[b_idx]
            if not bool(b_valid.any()):
                continue
            loss = F.smooth_l1_loss(q[b_valid], T[b_idx][b_valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            # 当前贪心策略在离线数据集上的真实回报（全标签，所以可精确计算）
            picked.append(float(T[b_idx].gather(1, q.argmax(1, keepdim=True)).mean().item()))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        mean_picked = float(np.mean(picked)) if picked else float("nan")

        do_eval = epoch % config["eval_every"] == 0 or epoch == config["epochs"] - 1
        main = low = None
        if do_eval:
            model.eval()
            main = evaluate(model, eval_config, config["eval_episodes"],
                            qps=config["eval_qps"]["main"])
            low = evaluate(model, eval_config, config["eval_episodes"],
                           qps=config["eval_qps"]["low"])
            print(f"[ep {epoch:03d}] loss={mean_loss:.4f} "
                  f"policy_r={mean_picked:+.3f} "
                  f"slo@{config['eval_qps']['main']:.0f}={main['all_slo']:.4f} "
                  f"slo@{config['eval_qps']['low']:.0f}={low['all_slo']:.4f} "
                  f"goodput={main['goodput']:.1f} reward={main['reward']:+.3f} "
                  f"| {time.perf_counter() - ep_t0:.1f}s")

        writer.writerow([
            epoch, int(valid.sum()), 0.0, f"{mean_loss:.5f}", f"{mean_picked:.4f}",
            n_samples,
            main["all_slo"] if main else "",
            main["goodput"] if main else "",
            main["ttft_p99"] if main else "",
            f"{time.perf_counter() - ep_t0:.2f}", "",
            main["reward"] if main else "",
            f"{config['eval_qps']['main']:.0f}",
            low["all_slo"] if low else "",
            low["goodput"] if low else "",
            low["reward"] if low else "",
        ])
        log_file.flush()
        save_checkpoint(model, ckpt_dir / f"scorer_ep{epoch}.pt")
        save_checkpoint(model, ckpt_dir / "latest.pt")

    log_file.close()
    print(f"\n离线训练完成。权重 -> {ckpt_dir.resolve()}，日志 -> {log_path.resolve()}")
    print("对比时请传: --model-path " + str(ckpt_dir / "latest.pt"))
    return ckpt_dir / "latest.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="离线反事实数据集采集与训练")
    parser.add_argument("--mode", choices=["collect", "train", "both"], default=CONFIG["mode"])
    parser.add_argument("--device", default=None, help="覆盖 CONFIG 的 device，如 cpu / cuda")
    parser.add_argument("--dataset", type=Path, default=Path(CONFIG["dataset"]))
    parser.add_argument("--collect-episodes", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.device:
        CONFIG["device"] = args.device
    CONFIG["dataset"] = str(args.dataset)
    if args.collect_episodes is not None:
        CONFIG["collect_episodes"] = args.collect_episodes
    if args.sample_every is not None:
        CONFIG["sample_every"] = args.sample_every
    if args.epochs is not None:
        CONFIG["epochs"] = args.epochs

    if args.mode in ("collect", "both"):
        collect(CONFIG, CONFIG["device"])
    if args.mode in ("train", "both"):
        train_offline(CONFIG, CONFIG["device"])


if __name__ == "__main__":
    main()
