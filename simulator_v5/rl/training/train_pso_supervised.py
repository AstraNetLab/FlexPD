"""PSO 教师监督预训练 PairwiseScorer（v6: 5 维 state + 6 维 pair）。

设计目标：
- 不修改 PSO fitness / 环境调度语义，只把现有 pso_slo 当成确定性教师打标签。
- 教师与环境行为解耦：每个 arrival 都计算 PSO 教师动作，但环境可由
  pso / round_robin / random 三种行为推进，从而把 PSO 标签覆盖到更广泛的状态。
- 监督样本保存为可复用 NPZ，支持 collect / train / both 三种模式。
- 直接对模型 Q 输出做 masked cross-entropy（无效动作已在 forward 中置 -inf）。
- 输出 best.pt / latest.pt，供 train_ddqn.py 的 --init-model 加载继续训练。

用法：

    # 完整覆盖采集 + 训练
    python -m simulator_v5.rl.training.train_pso_supervised --mode both

    # 只采集
    python -m simulator_v5.rl.training.train_pso_supervised --mode collect

    # 只训练（依赖已有的 samples.npz）
    python -m simulator_v5.rl.training.train_pso_supervised --mode train
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 允许 `python simulator/controller/train_pso_supervised.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulator_v5.env.simulator import BanditEnv, PAIRS  # type: ignore
    from simulator_v5.rl.training.train_pairwise import make_env_args, resolve_dataset  # type: ignore
    from simulator_v5.controller.joint_controller_instance_simulation import select_pair_pso  # type: ignore
    from simulator_v5.rl.agents.ddqn import (  # type: ignore
        FEATURE_VERSION, PAIR_DIM, STATE_DIM, PairwiseScorer, save_checkpoint, load_checkpoint,
    )
else:
    from ...env.simulator import BanditEnv, PAIRS
    from .train_pairwise import make_env_args, resolve_dataset
    from ...controller.joint_controller_instance_simulation import select_pair_pso
    from ..agents.ddqn import (
        FEATURE_VERSION, PAIR_DIM, STATE_DIM, PairwiseScorer, save_checkpoint, load_checkpoint,
    )


# ============================================================================
# 配置
# ============================================================================
_DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / "checkpoints_pso")

CONFIG = {
    # ---- 采集 ----
    "datasets": ["azure", "burstgpt"],
    "qps": [10, 30, 50, 60, 70, 90],
    "behaviors": ["pso", "round_robin", "random"],
    "limit": 1000,
    "dataset_pool_limit": 20000,
    "train_episodes": 4,
    "val_episodes": 1,
    "shuffle_seed": 42,
    "seed": 42,
    # ---- 训练 ----
    "epochs": 50,
    "batch_size": 256,
    "lr": 3e-4,
    "hidden": 128,
    "state_dim": STATE_DIM,
    "pair_dim": PAIR_DIM,
    "device": "cuda",
    # ---- 输出 ----
    "output_dir": _DEFAULT_OUTPUT_DIR,
    # ---- 环境参数（与 train_pairwise / train_ddqn 的评测口径保持一致）----
    "local_bandwidth_mbps": 20000.0,
    "cross_bandwidth_mbps": 1000.0,
    "local_rtt_ms": 0.05,
    "cross_rtt_ms": 2.0,
    "enable_nic_sharing": True,
    "nic_bandwidth_mbps": 750.0,
    "nic_efficiency": 1.0,
    "nic_queue": "ps",
    "instances_per_pool": 2,
    "pool_dropout_prob": 0.0,
    "pool_expand_prob": 0.0,
    "min_pools_per_side": 2,
}

VALID_BEHAVIORS = {"pso", "round_robin", "random"}
NUM_ACTIONS = len(PAIRS)


# ============================================================================
# 教师动作
# ============================================================================
def pso_teacher_action(env: BanditEnv, obs) -> int:
    """复用 pso_slo 分支完全相同的输入，返回 PSO 教师动作索引。"""
    payload = obs.current_request
    prefill_loads = env._normalized_prefill_loads()
    decode_loads = env._normalized_decode_loads()
    req_rank, _decode_req_rank = env._request_ranks(payload)
    p_name, d_name = select_pair_pso(
        req_rank,
        int(payload["prompt_tokens"]),
        prefill_loads,
        decode_loads,
        env.network_loads,
        env.args,
    )
    action = env.pairs.index((p_name, d_name))
    assert 0 <= action < NUM_ACTIONS and obs.mask[action], (
        f"PSO 教师动作越界或无效: action={action}, mask={obs.mask.tolist()}"
    )
    return action


# ============================================================================
# 行为动作
# ============================================================================
def behavior_action(
    behavior: str,
    obs,
    teacher: int,
    rr_counter: int,
    rng: random.Random,
) -> Tuple[int, int]:
    """返回实际送入 env.step 的动作；教师标签始终是 PSO 动作。"""
    valid = [int(i) for i in range(NUM_ACTIONS) if obs.mask[i]]
    if behavior == "pso":
        return teacher, rr_counter
    if behavior == "round_robin":
        action = valid[rr_counter % len(valid)]
        return action, rr_counter + 1
    if behavior == "random":
        return rng.choice(valid), rr_counter
    raise ValueError(f"未知行为: {behavior}")


# ============================================================================
# 采集
# ============================================================================
def collect_episode(
    dataset: str,
    qps: float,
    behavior: str,
    seed: int,
    split: str,
    config: dict,
) -> List[dict]:
    """采集单个完整 episode 的监督样本。teacher 与行为解耦。"""
    cfg = {**config, "dataset": dataset}
    env = BanditEnv()
    obs = env.reset(seed=seed, args=make_env_args(config["limit"], qps, cfg))

    rng = random.Random(seed)
    rr_counter = 0
    records: List[dict] = []

    while not env.done:
        obs = env.peek_observation()
        if obs is None:
            # 没有到达事件，推进到下一个 decision point
            env.step(0)
            continue
        teacher = pso_teacher_action(env, obs)
        action, rr_counter = behavior_action(behavior, obs, teacher, rr_counter, rng)
        records.append({
            "state": obs.state.astype(np.float32).copy(),
            "pair_feats": obs.pair_feats.astype(np.float32).copy(),
            "mask": obs.mask.copy(),
            "action": int(teacher),
            "behavior_action": int(action),
            "episode_id": seed,
            "split": split,
            "dataset": str(Path(dataset).name),
            "qps": float(qps),
            "behavior": behavior,
        })
        env.step(action)

    return records


def _split_seed(base: int, combo_idx: int, ep_idx: int, split: str) -> int:
    """为每个 dataset×qps×behavior×split×episode 生成不重叠 seed。"""
    split_offset = 0 if split == "train" else 1_000_000
    return base + combo_idx * 1000 + ep_idx + split_offset


def collect_samples(config: dict) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(config["seed"])
    combos: List[Tuple[str, float, str]] = []
    for ds in config["datasets"]:
        for q in config["qps"]:
            for b in config["behaviors"]:
                combos.append((ds, float(q), b))

    all_records: List[dict] = []
    for combo_idx, (dataset, qps, behavior) in enumerate(combos):
        resolved = resolve_dataset(dataset)
        for ep_idx in range(config["train_episodes"]):
            seed = _split_seed(config["seed"], combo_idx, ep_idx, "train")
            recs = collect_episode(resolved, qps, behavior, seed, "train", config)
            all_records.extend(recs)
            print(f"[collect] {Path(dataset).name} qps={qps} behavior={behavior} "
                  f"train ep{ep_idx} samples={len(recs)}")
        for ep_idx in range(config["val_episodes"]):
            seed = _split_seed(config["seed"], combo_idx, ep_idx, "val")
            recs = collect_episode(resolved, qps, behavior, seed, "val", config)
            all_records.extend(recs)
            print(f"[collect] {Path(dataset).name} qps={qps} behavior={behavior} "
                  f"val ep{ep_idx} samples={len(recs)}")

    if not all_records:
        raise RuntimeError("采集到 0 条样本，请检查数据集 / QPS / 行为配置")

    n = len(all_records)
    samples = {
        "state": np.stack([r["state"] for r in all_records]).astype(np.float32),
        "pair_feats": np.stack([r["pair_feats"] for r in all_records]).astype(np.float32),
        "mask": np.stack([r["mask"] for r in all_records]).astype(bool),
        "action": np.array([r["action"] for r in all_records], dtype=np.int64),
        "behavior_action": np.array([r["behavior_action"] for r in all_records], dtype=np.int64),
        "episode_id": np.array([r["episode_id"] for r in all_records], dtype=np.int64),
        "split": np.array([r["split"] for r in all_records], dtype="<U8"),
        "dataset": np.array([r["dataset"] for r in all_records], dtype="<U32"),
        "qps": np.array([r["qps"] for r in all_records], dtype=np.float32),
        "behavior": np.array([r["behavior"] for r in all_records], dtype="<U16"),
        "feature_version": np.array(FEATURE_VERSION, dtype=np.int64),
    }
    _validate_samples(samples)
    return samples


def _validate_samples(samples: Dict[str, np.ndarray]) -> None:
    n = samples["state"].shape[0]
    assert n > 0
    assert samples["state"].shape == (n, CONFIG["state_dim"])
    assert samples["pair_feats"].shape == (n, NUM_ACTIONS, CONFIG["pair_dim"])
    assert samples["mask"].shape == (n, NUM_ACTIONS)
    assert samples["action"].shape == (n,)
    assert samples["behavior_action"].shape == (n,)
    assert np.isfinite(samples["state"]).all()
    assert np.isfinite(samples["pair_feats"]).all()
    assert samples["action"].min() >= 0 and samples["action"].max() < NUM_ACTIONS
    # 教师动作必须落在有效 mask 内
    mask_idx = np.arange(n)
    assert bool(samples["mask"][mask_idx, samples["action"]].all())
    # train/val episode 不能交叉
    train_eps = set(samples["episode_id"][samples["split"] == "train"].tolist())
    val_eps = set(samples["episode_id"][samples["split"] == "val"].tolist())
    assert train_eps.isdisjoint(val_eps), "train/val episode 交叉"
    # 每个样本至少有一个有效动作
    assert bool(samples["mask"].any(axis=1).all())


def save_samples(samples: Dict[str, np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **samples)


def load_samples(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        samples = {k: data[k] for k in data.files}
    if "feature_version" in samples:
        v = int(np.asarray(samples["feature_version"]).item())
        if v != FEATURE_VERSION:
            raise ValueError(f"NPZ 特征版本不匹配: {v} != {FEATURE_VERSION}")
    _validate_samples(samples)
    return samples


# ============================================================================
# 覆盖报告
# ============================================================================
def build_coverage(samples: Dict[str, np.ndarray]) -> dict:
    n = samples["state"].shape[0]
    actions = samples["action"]
    state = samples["state"]
    pair_feats = samples["pair_feats"]
    mask = samples["mask"]

    def _action_dist(a: np.ndarray) -> dict:
        counts = np.bincount(a, minlength=NUM_ACTIONS).tolist()
        total = max(1, int(a.size))
        probs = [c / total for c in counts]
        missing = [i for i, c in enumerate(counts) if c == 0]
        return {
            "n": int(a.size),
            "counts": counts,
            "probs": [float(p) for p in probs],
            "majority": float(max(probs)) if probs else 0.0,
            "missing_actions": missing,
        }

    def _feat_stats(arr: np.ndarray) -> list:
        return [{
            "min": float(np.min(arr[:, i])) if arr.size else None,
            "max": float(np.max(arr[:, i])) if arr.size else None,
            "mean": float(np.mean(arr[:, i])) if arr.size else None,
            "std": float(np.std(arr[:, i])) if arr.size else None,
            "p05": float(np.percentile(arr[:, i], 5)) if arr.size else None,
            "p50": float(np.percentile(arr[:, i], 50)) if arr.size else None,
            "p95": float(np.percentile(arr[:, i], 95)) if arr.size else None,
        } for i in range(arr.shape[1])]

    def _group_stats(indices: np.ndarray) -> dict:
        g_state = state[indices]
        # pair 统计只看 mask 内的槽位
        pair_rows = pair_feats[indices][mask[indices]]
        return {
            "action_dist": _action_dist(actions[indices]),
            "state_stats": _feat_stats(g_state),
            "pair_stats": _feat_stats(pair_rows),
        }

    overall = _group_stats(np.arange(n))
    groups: Dict[str, dict] = {}
    for split in ("train", "val"):
        for ds in sorted(set(samples["dataset"].tolist())):
            for qps in sorted(set(samples["qps"].tolist())):
                for beh in sorted(set(samples["behavior"].tolist())):
                    idx = np.where(
                        (samples["split"] == split)
                        & (samples["dataset"] == ds)
                        & (np.isclose(samples["qps"], qps))
                        & (samples["behavior"] == beh)
                    )[0]
                    if idx.size:
                        groups[f"{split}|{ds}|qps={qps}|{beh}"] = _group_stats(idx)

    return {
        "feature_version": FEATURE_VERSION,
        "n_total": n,
        "overall": overall,
        "groups": groups,
    }


# ============================================================================
# 监督训练
# ============================================================================
def train_supervised(samples: Dict[str, np.ndarray], config: dict) -> Tuple[PairwiseScorer, list]:
    import torch
    import torch.nn.functional as F

    train_idx = np.where(samples["split"] == "train")[0]
    val_idx = np.where(samples["split"] == "val")[0]
    assert train_idx.size > 0 and val_idx.size > 0, "train / val 不能为空"

    device = config["device"]
    model = PairwiseScorer(
        state_dim=config["state_dim"],
        pair_dim=config["pair_dim"],
        hidden=config["hidden"],
    ).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])

    s_tr = torch.from_numpy(samples["state"][train_idx]).to(device)
    pf_tr = torch.from_numpy(samples["pair_feats"][train_idx]).to(device)
    m_tr = torch.from_numpy(samples["mask"][train_idx]).to(device)
    a_tr = torch.from_numpy(samples["action"][train_idx]).to(device)
    s_va = torch.from_numpy(samples["state"][val_idx]).to(device)
    pf_va = torch.from_numpy(samples["pair_feats"][val_idx]).to(device)
    m_va = torch.from_numpy(samples["mask"][val_idx]).to(device)
    a_va = torch.from_numpy(samples["action"][val_idx]).to(device)

    # 多数类基线
    counts = np.bincount(samples["action"][val_idx], minlength=NUM_ACTIONS)
    majority_baseline = float(counts.max() / max(1, val_idx.size))

    n_tr = train_idx.size
    bs = config["batch_size"]
    history: list = []
    best_val_loss = float("inf")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.csv"
    log_file = log_path.open("w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["epoch", "train_loss", "val_loss", "val_top1", "val_majority", "epoch_sec"])

    for ep in range(config["epochs"]):
        t0 = time.perf_counter()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        for start in range(0, n_tr, bs):
            b = perm[start:start + bs]
            logits = model(s_tr[b], pf_tr[b], m_tr[b])
            loss = F.cross_entropy(logits, a_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * b.size(0)
        train_loss = ep_loss / n_tr

        model.eval()
        with torch.no_grad():
            v_logits = model(s_va, pf_va, m_va)
            v_loss = float(F.cross_entropy(v_logits, a_va).item())
            pred = v_logits.argmax(-1)
            top1 = float((pred == a_va).float().mean().item())
            per_action_recall = []
            for a in range(NUM_ACTIONS):
                support = (a_va == a)
                if support.any():
                    recall = float((pred[support] == a).float().mean().item())
                    per_action_recall.append(recall)
                else:
                    per_action_recall.append(None)
        model.train()

        sec = time.perf_counter() - t0
        log_writer.writerow([ep, f"{train_loss:.5f}", f"{v_loss:.5f}", f"{top1:.4f}",
                             f"{majority_baseline:.4f}", f"{sec:.2f}"])
        log_file.flush()
        save_checkpoint(model, output_dir / "latest.pt")
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            save_checkpoint(model, output_dir / "best.pt")

        print(f"[epoch {ep:03d}] train_loss={train_loss:.4f} val_loss={v_loss:.4f} "
              f"val_top1={top1:.4f} majority={majority_baseline:.4f} ({sec:.1f}s)")
        history.append({
            "epoch": ep, "train_loss": train_loss, "val_loss": v_loss,
            "val_top1": top1, "val_majority": majority_baseline,
            "per_action_recall": per_action_recall,
        })

    log_file.close()
    return model, history


# ============================================================================
# CLI
# ============================================================================
def _parse_csv(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _parse_float_csv(value: str) -> List[float]:
    return [float(x) for x in _parse_csv(value)]


def main() -> None:
    parser = argparse.ArgumentParser(description="PSO 教师监督预训练 PairwiseScorer")
    parser.add_argument("--mode", choices=["collect", "train", "both"], default="both")
    parser.add_argument("--datasets", type=str, default=None,
                        help="逗号分隔: azure,burstgpt 或自定义 CSV 路径")
    parser.add_argument("--qps", type=str, default=None, help="逗号分隔 QPS")
    parser.add_argument("--behaviors", type=str, default=None,
                        help="逗号分隔: pso,round_robin,random")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-pool-limit", type=int, default=None)
    parser.add_argument("--train-episodes", type=int, default=None)
    parser.add_argument("--val-episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.datasets:
        config["datasets"] = _parse_csv(args.datasets)
    if args.qps:
        config["qps"] = _parse_float_csv(args.qps)
    if args.behaviors:
        config["behaviors"] = _parse_csv(args.behaviors)
    for key in ("limit", "dataset_pool_limit", "train_episodes", "val_episodes",
                "epochs", "batch_size", "lr", "device", "seed", "output_dir"):
        val = getattr(args, key)
        if val is not None:
            config[key] = val

    bad = set(config["behaviors"]) - VALID_BEHAVIORS
    if bad:
        parser.error(f"未知行为: {bad}")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_path = output_dir / "samples.npz"
    coverage_path = output_dir / "coverage.json"

    if args.mode in ("collect", "both"):
        print(f"开始采集: datasets={config['datasets']} qps={config['qps']} "
              f"behaviors={config['behaviors']} limit={config['limit']} "
              f"train_ep={config['train_episodes']} val_ep={config['val_episodes']}")
        samples = collect_samples(config)
        save_samples(samples, samples_path)
        coverage = build_coverage(samples)
        coverage_path.write_text(json.dumps(coverage, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"采集完成: {samples_path.resolve()} ({samples['state'].shape[0]} 条)")
        print(f"覆盖报告: {coverage_path.resolve()}")

    if args.mode in ("train", "both"):
        if not samples_path.exists():
            parser.error(f"样本文件不存在: {samples_path}，请先 --mode collect")
        samples = load_samples(samples_path)
        print(f"加载样本: {samples['state'].shape[0]} 条 "
              f"(train={(samples['split'] == 'train').sum()}, "
              f"val={(samples['split'] == 'val').sum()})")
        model, history = train_supervised(samples, config)
        # 把最终验证指标写回 coverage.json
        if coverage_path.exists():
            coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        else:
            coverage = {}
        coverage["validation"] = history[-1]
        coverage["best_val_loss"] = min(h["val_loss"] for h in history)
        coverage_path.write_text(json.dumps(coverage, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"训练完成: best.pt -> {(output_dir / 'best.pt').resolve()}")


if __name__ == "__main__":
    main()
