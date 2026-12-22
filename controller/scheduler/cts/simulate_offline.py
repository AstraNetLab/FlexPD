"""
Neural TS 离线预训练。

关键修改：
  · 训练用归一化 reward
  · 保存预训练的固定桶基线（fixed 模式）
  · 保存 bucket_edges 到 checkpoint

用法（在 cts/ 目录下运行）：
  python3 simulate_offline.py \
      --data /path/to/awr_merge_npso_1000 ... \
      --out logs/cts_pretrain \
      --steps 20000
"""
import os
import sys
import glob
import pickle
import logging
import argparse
from collections import defaultdict
from typing import Dict, List

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from controller.scheduler.cts.config import CTSConfig
from controller.scheduler.cts.state import (
    extract_state, state_bucket, fit_bucket_edges, reset_bucket_edges
)
from controller.scheduler.cts.reward import (
    BucketStats, compute_base_reward, normalize_reward
)
from controller.scheduler.cts.thompson import NeuralThompsonSampling


COLLECTOR_TO_STRATEGY = {
    "random_round_robin": 5,
    "min_compute_load":   0,
    "min_network_load":   2,
    "strongest_compute":  1,
    "heuristic":          4,
    "match_pd":           4,
    "pmatch_dbalance":    4,
    "dmatch_pbalance":    4,
    "balance_pd":         4,
    "match_net":          2,
}
DEFAULT_STRATEGY = 4


def setup_logging(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(out_dir, "sim.log")),
        ],
    )


def resolve_files(path):
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.pkl")))
    d = os.path.dirname(path) or "."
    b = os.path.basename(path)
    s, e = os.path.splitext(b)
    return sorted(glob.glob(os.path.join(d, s + "_*" + (e or ".pkl"))))


def load_records(path):
    files = resolve_files(path)
    recs = []
    for fp in files:
        with open(fp, "rb") as f:
            recs.extend(pickle.load(f))
    recs.sort(key=lambda x: x.get("timestamp", 0))
    return recs


class MockPool:
    def __init__(self, d):
        self.pool_id = d.get("pool_id", 0)
        self.flops = d.get("flops", 0)
        self.mem_bw = d.get("mem_bw", 0)
        self.compute_load = d.get("compute_load", 0)
        self.nic_load = d.get("nic_load", 0)
        self.nic_bandwidth = d.get("nic_bandwidth", 0)


class MockIdent:
    def __init__(self, d):
        self.input_idx = d.get("input_idx", 0)
        self.output_idx = d.get("output_idx", 0)


class MockNetworkState:
    def __init__(self, d):
        self.prefill_pool_id = d.get("prefill_pool_id", 0)
        self.decode_pool_id = d.get("decode_pool_id", 0)
        self.latency = d.get("latency", 1e6)
        self.bandwidth = d.get("bandwidth", 0.0)


def _extract_state_from_rec(rec):
    ident = MockIdent(rec.get("identifier", {}))
    p_pools = [MockPool(p) for p in rec.get("prefill_pools", [])]
    d_pools = [MockPool(p) for p in rec.get("decode_pools", [])]
    if not p_pools or not d_pools:
        return None
    net_dict = {}
    for ns in rec.get("network_states", []):
        p_id = ns.get("prefill_pool_id")
        d_id = ns.get("decode_pool_id")
        if p_id is not None and d_id is not None:
            net_dict[(p_id, d_id)] = MockNetworkState(ns)
    try:
        return extract_state(ident, p_pools, d_pools, net_dict)
    except Exception:
        return None


def build_env_table(records, bucket_stats: BucketStats):
    """构造环境表 + 同时构建 fixed 基线。

    bucket_stats: 传入一个 online 模式的 BucketStats，用于累积绝对奖励
    """
    bucket_states = defaultdict(list)
    bucket_strategy_rewards = defaultdict(lambda: defaultdict(list))

    for rec in records:
        state = _extract_state_from_rec(rec)
        if state is None:
            continue
        bucket = state_bucket(state)
        strategy = COLLECTOR_TO_STRATEGY.get(
            rec.get("collector_name", ""), DEFAULT_STRATEGY)
        ttft = rec.get("ttft")
        if ttft is None:
            continue
        r_base = compute_base_reward(ttft, 6.0)

        bucket_states[bucket].append(state)
        bucket_strategy_rewards[bucket][strategy].append(r_base)

        # ★ 累积到 bucket_stats（用于生成 fixed 基线）
        bucket_stats.update(bucket, r_base)

    table = {}
    for b in range(256):
        if b not in bucket_states:
            continue
        rep_state = np.mean(np.stack(bucket_states[b]), axis=0).astype(np.float32)
        strategy_stats = {}
        for k in range(6):
            samples = bucket_strategy_rewards[b].get(k, [])
            if len(samples) >= 3:
                strategy_stats[k] = (
                    float(np.mean(samples)),
                    float(np.std(samples)),
                    len(samples),
                )
            else:
                strategy_stats[k] = None
        table[b] = {
            "rep_state": rep_state,
            "strategy_stats": strategy_stats,
        }
    return table


class EnvTable:
    """环境表：返回绝对 reward 和归一化 reward。"""

    def __init__(self, table, bucket_stats: BucketStats, min_samples=20):
        self.table = table
        self.bucket_stats = bucket_stats
        self.min_samples = min_samples
        self.valid_buckets = list(table.keys())
        all_rewards = []
        for b, info in table.items():
            for k, s in info["strategy_stats"].items():
                if s is not None:
                    all_rewards.append(s[0])
        self.global_mean = float(np.mean(all_rewards)) if all_rewards else 0.5
        self.global_std = float(np.std(all_rewards)) if all_rewards else 0.15

    def sample(self, rng):
        b = int(rng.choice(self.valid_buckets))
        return self.table[b]["rep_state"], b

    def sample_reward_raw(self, bucket, strategy, rng):
        info = self.table.get(bucket)
        if info is None:
            return float(np.clip(
                rng.normal(self.global_mean, self.global_std), 0, 1))
        s = info["strategy_stats"].get(strategy)
        if s is None:
            return float(np.clip(
                rng.normal(self.global_mean, self.global_std * 1.5), 0, 1))
        mean, std, _ = s
        return float(np.clip(rng.normal(mean, max(std, 0.02)), 0, 1))

    def sample_reward_norm(self, bucket, strategy, rng):
        """采样后做桶内归一化（用 fixed 基线）。"""
        r_raw = self.sample_reward_raw(bucket, strategy, rng)
        return normalize_reward(
            r_raw, bucket, self.bucket_stats,
            min_samples=self.min_samples, sigmoid_scale=1.0,
        )


def simulate(env, num_steps=20000, config=None):
    if config is None:
        config = CTSConfig()

    ts = NeuralThompsonSampling(
        state_dim=config.state_dim,
        num_strategies=config.num_strategies,
        hidden=config.hidden,
        lr=config.learning_rate,
        buffer_size=config.buffer_size,
        batch_size=config.batch_size,
        update_every=config.update_every,
        l2_coef=config.l2_coef,
    )

    WARMUP_STEPS = 500
    cum_reward = []
    total_reward = 0.0
    strategy_counts = np.zeros(config.num_strategies, dtype=int)
    rng = np.random.default_rng(42)

    logging.info("Simulating %d steps (warmup=%d, fixed baseline)...",
                 num_steps, WARMUP_STEPS)

    for step in range(num_steps):
        state, bucket = env.sample(rng)
        if step < WARMUP_STEPS:
            strat = int(rng.integers(0, config.num_strategies))
        else:
            strat = ts.select(state)

        # 用绝对 reward 计算指标，用归一化 reward 训练
        r_raw = env.sample_reward_raw(bucket, strat, rng)
        r_train = env.sample_reward_norm(bucket, strat, rng)

        ts.update(state, strat, r_train)

        total_reward += r_raw
        cum_reward.append(total_reward / (step + 1))
        strategy_counts[strat] += 1

        if (step + 1) % 2000 == 0:
            logging.info("  step %5d | avg_raw = %.4f | updates = %d",
                         step + 1, total_reward / (step + 1), ts.total_updates)

    return {
        "cumulative_reward": cum_reward,
        "strategy_counts": strategy_counts.tolist(),
        "ts": ts,
    }


def plot_simulation(history, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(10, 6))
    rewards = np.array(history["cumulative_reward"])
    window = 100
    if len(rewards) > window:
        smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
        ax.plot(smoothed, linewidth=2, color='steelblue')
    else:
        ax.plot(rewards, linewidth=2, color='steelblue')
    ax.axvline(x=500, color='red', linestyle='--', alpha=0.7,
               label='Warmup end')
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Cumulative Avg r_base (raw, absolute performance)",
                  fontsize=12)
    ax.set_title("Neural TS Offline Pretraining Curve", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "training_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["min_load", "max_compute", "min_network",
             "max_kv", "balanced", "random"]
    ax.bar(names, history["strategy_counts"], color='steelblue')
    ax.set_xlabel("Strategy", fontsize=12)
    ax.set_ylabel("Times Selected", fontsize=12)
    ax.set_title("Strategy Selection Frequency", fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=30)
    fig.savefig(os.path.join(out_dir, "strategy_freq.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    loss_hist = history["ts"].loss_history
    if loss_hist:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(loss_hist, linewidth=1.5, color='coral')
        ax.set_xlabel("Update Step", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_title("Neural TS Training Loss", fontsize=14)
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(out_dir, "loss.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    logging.info("Curves saved to %s", out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--out", default="logs/cts_pretrain")
    parser.add_argument("--steps", type=int, default=20000)
    args = parser.parse_args()

    setup_logging(args.out)
    logging.info("=" * 70)
    logging.info("Neural TS Offline Pretraining (fixed baseline)")
    logging.info("=" * 70)

    # 1. 加载数据
    all_records = []
    for p in args.data:
        recs = load_records(p)
        logging.info("Loaded %s: %d records", p, len(recs))
        all_records.extend(recs)
    logging.info("Total: %d records", len(all_records))

    if not all_records:
        logging.error("No data loaded")
        return

    # 2. 收集 state 拟合桶边界
    logging.info("Collecting states for bucket edges fitting...")
    all_states_list = []
    for rec in all_records:
        state = _extract_state_from_rec(rec)
        if state is not None:
            all_states_list.append(state)

    if all_states_list:
        all_states = np.stack(all_states_list)
        logging.info("Collected %d states (shape=%s)",
                     len(all_states), all_states.shape)
        logging.info("State statistics (关键维):")
        for d, name in [(0, "input_rank"), (5, "p_load_mean"),
                         (9, "d_load_mean"), (12, "net_lat_mean")]:
            vals = all_states[:, d]
            logging.info("  dim %2d (%s): min=%.4f max=%.4f "
                         "P25=%.4f P50=%.4f P75=%.4f",
                         d, name, vals.min(), vals.max(),
                         np.percentile(vals, 25),
                         np.percentile(vals, 50),
                         np.percentile(vals, 75))
        fit_bucket_edges(all_states)
    else:
        logging.warning("No states collected, using fixed thresholds")

    # 3. 构造环境表 + 累积 fixed 基线
    logging.info("Building environment table and fixed baseline...")
    pretrain_stats = BucketStats(mode="online")   # 先 online 累积，最后 snapshot
    table = build_env_table(all_records, pretrain_stats)
    logging.info("Covered buckets: %d / 256", len(table))

    full_coverage = sum(
        1 for b, info in table.items()
        if sum(1 for s in info["strategy_stats"].values() if s is not None) >= 3
    )
    logging.info("Buckets with >=3 strategies covered: %d", full_coverage)

    # ★ 把 online 累积的统计冻结成 fixed
    pretrain_stats.snapshot_baseline()

    # 4. 模拟训练
    env = EnvTable(table, pretrain_stats, min_samples=1)  # fixed 模式已经够 1000 样本
    history = simulate(env, num_steps=args.steps)

    final = history["cumulative_reward"][-1]
    warmup = history["cumulative_reward"][499]
    logging.info("")
    logging.info("Results (raw reward):")
    logging.info("  Warmup (step 500): %.4f", warmup)
    logging.info("  Final (step %d):   %.4f", args.steps, final)
    logging.info("  Improvement:       %.4f (%.1f%%)",
                 final - warmup, (final - warmup) / warmup * 100)

    plot_simulation(history, args.out)

    # 5. 保存模型
    model_path = os.path.join(args.out, "cts_state.pt")
    history["ts"].save(model_path)
    logging.info("Model saved to %s", model_path)

    # 6. ★ 保存 fixed 基线到 stats 文件
    stat_path = os.path.join(args.out, "cts_state_stats.pkl")
    with open(stat_path, "wb") as f:
        pickle.dump({
            "stats": pretrain_stats.to_dict(),
            "total_requests": 0,
            "reward_step": 0,
            "steps_since_sync": 0,
            "sync_count": 0,
        }, f)
    logging.info("Fixed baseline stats saved to %s", stat_path)

    logging.info("=" * 70)
    logging.info("Done. Copy BOTH files to deploy:")
    logging.info("  %s", model_path)
    logging.info("  %s", stat_path)


if __name__ == "__main__":
    main()