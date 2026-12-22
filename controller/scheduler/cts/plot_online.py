"""
在线训练结果可视化。

★ 主曲线：r_base（绝对性能）—— 反映系统真实表现
★ 副曲线：r_final（归一化后）—— 反映训练信号
★ 对比：不同窗口大小、累计 vs 滑窗

用法：
  python3 plot_online.py \
      --csv /path/to/online_metrics_v2.csv \
      --out logs/cts_online_viz
"""
import os
import argparse
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams['axes.unicode_minus'] = False


STRATEGY_NAMES = [
    "min_load", "max_compute", "min_network",
    "max_kv", "balanced", "random",
]


def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(message)s')


# ============================================================
# 图 1：主曲线 —— r_base 与 r_final 对比
# ============================================================

def plot_main_curves(df, out_dir):
    """主图：同时画 r_base 和 r_final 的滑窗平均。

    y 轴含义：
      · r_base  : 绝对性能（越高越好，直接反映系统 SLO）
      · r_final : 训练信号（归一化后，中心 0.5）
    """
    n = len(df)
    rewards_base = df["r_base"].values
    rewards_final = df["r_final"].values

    window = 500

    fig, ax = plt.subplots(figsize=(14, 7))

    # 累计平均
    cum_base = np.cumsum(rewards_base) / np.arange(1, n + 1)
    cum_final = np.cumsum(rewards_final) / np.arange(1, n + 1)

    # 滑窗
    if n >= window:
        sw_base = np.convolve(rewards_base, np.ones(window) / window, mode='valid')
        sw_final = np.convolve(rewards_final, np.ones(window) / window, mode='valid')
        x_sw = np.arange(window - 1, n)
    else:
        sw_base = cum_base
        sw_final = cum_final
        x_sw = np.arange(n)

    # ★ 主曲线：r_base（绝对性能）
    ax.plot(cum_base, linewidth=1.5, color='gray', alpha=0.5,
            label='r_base (cumulative avg)')
    ax.plot(x_sw, sw_base, linewidth=3, color='steelblue',
            label=f'r_base (sliding window {window})  ← 系统性能')

    # ★ 副曲线：r_final（训练信号）
    ax.plot(cum_final, linewidth=1.5, color='lightcoral', alpha=0.5,
            label='r_final (cumulative avg)')
    ax.plot(x_sw, sw_final, linewidth=2, color='coral', linestyle='--',
            label=f'r_final (sliding window {window})  ← 训练信号')

    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5,
               label='r_final baseline (0.5)')

    # 标 SYNC 点
    if "is_sync" in df.columns:
        sync_steps = df[df["is_sync"] == 1]["step"].values
        for s in sync_steps:
            ax.axvline(x=s, color='orange', alpha=0.15, linewidth=0.5)

    ax.set_xlabel("Request Step", fontsize=13)
    ax.set_ylabel("Reward", fontsize=13)
    ax.set_title("Online Learning: Absolute Performance vs Training Signal",
                 fontsize=15)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "main_curves.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("Saved main_curves.png")


# ============================================================
# 图 2：不同窗口大小对比
# ============================================================

def plot_window_comparison(df, out_dir):
    """对比不同滑窗大小下的 r_base 曲线，看长期趋势。"""
    n = len(df)
    rewards = df["r_base"].values

    windows = [100, 500, 1000, 2000]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    fig, ax = plt.subplots(figsize=(14, 7))

    # 累计平均作为最平滑的参考
    cum = np.cumsum(rewards) / np.arange(1, n + 1)
    ax.plot(cum, linewidth=2.5, color='gray',
            label='Cumulative Avg (最平滑)', alpha=0.7)

    for w, c in zip(windows, colors):
        if n >= w:
            sw = np.convolve(rewards, np.ones(w) / w, mode='valid')
            x = np.arange(w - 1, n)
            ax.plot(x, sw, linewidth=1.5, color=c, alpha=0.85,
                    label=f'r_base Window={w}')

    # SYNC 点
    if "is_sync" in df.columns:
        sync_steps = df[df["is_sync"] == 1]["step"].values
        for s in sync_steps:
            ax.axvline(x=s, color='orange', alpha=0.1, linewidth=0.5)

    ax.set_xlabel("Request Step", fontsize=13)
    ax.set_ylabel("r_base (Absolute Performance)", fontsize=13)
    ax.set_title("r_base Under Different Smoothing Windows", fontsize=15)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "window_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("Saved window_comparison.png")


# ============================================================
# 图 3：分阶段平均 —— 每 1000 步一个点
# ============================================================

def plot_stage_averages(df, out_dir, stage_size=1000):
    """每 stage_size 步算一个平均，画出阶段性能。"""
    n = len(df)
    n_stages = n // stage_size
    if n_stages < 2:
        logging.warning("Not enough data for stage averages")
        return

    stages = []
    base_means = []
    final_means = []
    slo_rates = []

    for i in range(n_stages):
        sub = df.iloc[i * stage_size:(i + 1) * stage_size]
        stages.append((i + 1) * stage_size)
        base_means.append(sub["r_base"].mean())
        final_means.append(sub["r_final"].mean())
        # SLO 通过率近似：r_base 高表示 TTFT 低
        slo_rates.append((sub["r_base"] > 0.5).mean())

    fig, ax1 = plt.subplots(figsize=(14, 7))

    x = np.arange(len(stages))
    width = 0.35

    ax1.bar(x - width / 2, base_means, width, color='steelblue',
            label='r_base (绝对性能)')
    ax1.bar(x + width / 2, final_means, width, color='coral',
            label='r_final (训练信号)')
    ax1.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax1.set_xlabel(f"Stage (每 {stage_size} 步)", fontsize=13)
    ax1.set_ylabel("Mean Reward", fontsize=13)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}" for s in stages])
    ax1.set_title(f"Stage Averages (每 {stage_size} 步)", fontsize=15)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')

    fig.savefig(os.path.join(out_dir, "stage_averages.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("Saved stage_averages.png")


# ============================================================
# 图 4：策略使用频率随时间变化
# ============================================================

def plot_strategy_usage(df, out_dir, n_bins=20):
    n = len(df)
    bin_size = max(1, n // n_bins)
    strategy_counts = defaultdict(list)
    steps = []

    for b in range(n_bins):
        start = b * bin_size
        end = min((b + 1) * bin_size, n)
        if start >= n:
            break
        sub = df.iloc[start:end]
        counts = sub["strategy"].value_counts()
        total = len(sub)
        steps.append(end)
        for k in range(6):
            strategy_counts[k].append(counts.get(k, 0) / total)

    fig, ax = plt.subplots(figsize=(14, 7))
    bottom = np.zeros(len(steps))
    colors = plt.cm.tab10(np.linspace(0, 1, 6))
    for k in range(6):
        y = np.array(strategy_counts[k])
        ax.bar(steps, y, bottom=bottom, label=STRATEGY_NAMES[k],
                color=colors[k], alpha=0.85, width=bin_size * 0.9)
        bottom += y

    ax.set_xlabel("Request Step", fontsize=13)
    ax.set_ylabel("Strategy Usage Ratio", fontsize=13)
    ax.set_title("Strategy Usage Over Time", fontsize=15)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    fig.savefig(os.path.join(out_dir, "strategy_usage_over_time.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved strategy_usage_over_time.png")


# ============================================================
# 图 5：SYNC 前后对比（如果有 is_sync 标记）
# ============================================================

def plot_sync_impact(df, out_dir, window=100):
    """看每次 SYNC 前后的 reward 变化。"""
    if "is_sync" not in df.columns:
        logging.info("No is_sync column, skipping sync impact plot")
        return

    sync_rows = df[df["is_sync"] == 1]
    if len(sync_rows) < 2:
        logging.info("Not enough sync points")
        return

    # 每次 SYNC 附近 window 步的平均 r_base
    n = len(df)
    rewards = df["r_base"].values
    sync_steps = sync_rows["step"].values

    deltas = []
    for s in sync_steps:
        # s 是 step（从 1 开始），转换到 index（从 0 开始）
        idx = int(s) - 1
        before_lo = max(0, idx - window)
        after_hi = min(n, idx + window)
        if before_lo >= idx or after_hi <= idx:
            continue
        before_mean = rewards[before_lo:idx].mean()
        after_mean = rewards[idx:after_hi].mean()
        deltas.append(after_mean - before_mean)

    if not deltas:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(np.arange(len(deltas)), deltas,
           color=['green' if d > 0 else 'red' for d in deltas])
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_xlabel("SYNC #", fontsize=13)
    ax.set_ylabel(f"Δ r_base (after {window} - before {window})", fontsize=13)
    ax.set_title("Performance Change Around Each SYNC", fontsize=15)
    ax.grid(True, alpha=0.3, axis='y')
    fig.savefig(os.path.join(out_dir, "sync_impact.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info(f"Saved sync_impact.png (mean Δ={np.mean(deltas):+.4f})")


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="logs/cts_online_viz")
    args = parser.parse_args()

    setup_logging()
    os.makedirs(args.out, exist_ok=True)

    logging.info("Loading %s", args.csv)
    df = pd.read_csv(args.csv)
    logging.info("Loaded %d rows, columns: %s", len(df), list(df.columns))

    if len(df) < 100:
        logging.warning("Too few rows (%d)", len(df))
        return

    # 打印关键统计
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total requests: {len(df)}")
    print(f"\n[r_base 绝对性能]")
    print(f"  First 10%: mean={df.iloc[:len(df)//10]['r_base'].mean():.4f}")
    print(f"  Last  10%: mean={df.iloc[-len(df)//10:]['r_base'].mean():.4f}")
    print(f"  Overall:   mean={df['r_base'].mean():.4f}, std={df['r_base'].std():.4f}")
    print(f"\n[r_final 训练信号]")
    print(f"  Overall:   mean={df['r_final'].mean():.4f}, std={df['r_final'].std():.4f}")
    print(f"\n[bucket 分布]")
    print(f"  唯一值数: {df['bucket'].nunique()}")
    print(f"\n[策略使用]")
    for k, name in enumerate(STRATEGY_NAMES):
        cnt = (df['strategy'] == k).sum()
        ratio = cnt / len(df)
        print(f"  {name:<14} {cnt:>6} ({ratio:.3f})")
    if 'is_sync' in df.columns:
        n_sync = (df['is_sync'] == 1).sum()
        print(f"\n[SYNC 次数] {n_sync}")
    print("=" * 70)

    # 画图
    plot_main_curves(df, args.out)
    plot_window_comparison(df, args.out)
    plot_stage_averages(df, args.out)
    plot_strategy_usage(df, args.out)
    plot_sync_impact(df, args.out)

    logging.info("")
    logging.info("All plots saved to %s", args.out)


if __name__ == "__main__":
    main()