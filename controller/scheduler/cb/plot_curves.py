"""CB 训练曲线绘制脚本。

从 training_metrics.csv 读取指标，生成 4 张图：
  1. SLO 通过率 vs update
  2. goodput vs update
  3. 奖励 vs update
  4. PPO 损失 vs update

用法：
    python -m controller.scheduler.cb.plot_curves --log_dir logs/cb
"""
import argparse
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curves(log_dir: str, output_dir: str):
    csv_path = os.path.join(log_dir, "training_metrics.csv")
    if not os.path.exists(csv_path):
        print(f"❌ {csv_path} not found")
        return

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        print("⚠️ Empty metrics file")
        return

    os.makedirs(output_dir, exist_ok=True)
    x = df["update_count"]

    # ---- 图 1: SLO 通过率 ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, df["slo_pass_rate"] * 100, marker='o', linewidth=2, color='blue')
    ax.set_xlabel("Update")
    ax.set_ylabel("SLO Attainment (%)")
    ax.set_title("SLO Attainment vs Update")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "slo_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("✅ slo_curve.png")

    # ---- 图 2: goodput ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, df["goodput"], marker='^', linewidth=2, color='red')
    ax.set_xlabel("Update")
    ax.set_ylabel("Goodput (tokens/s)")
    ax.set_title("Goodput vs Update")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "goodput_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("✅ goodput_curve.png")

    # ---- 图 3: 奖励 ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, df["avg_step_reward"], marker='s', linewidth=2,
            color='green', label='Avg Step Reward')
    ax.set_xlabel("Update")
    ax.set_ylabel("Avg Step Reward")
    ax.set_title("Reward vs Update")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(output_dir, "reward_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("✅ reward_curve.png")

    # ---- 图 4: 损失 ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, df["policy_loss"], marker='o', linewidth=2,
            color='blue', label='Policy Loss')
    ax.plot(x, df["value_loss"], marker='s', linewidth=2,
            color='red', label='Value Loss')
    ax2 = ax.twinx()
    ax2.plot(x, df["entropy"], marker='^', linewidth=2,
             color='green', label='Entropy')
    ax.set_xlabel("Update")
    ax.set_ylabel("Loss")
    ax2.set_ylabel("Entropy", color='green')
    ax.set_title("Losses vs Update")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    fig.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("✅ loss_curve.png")

    print(f"\n✅ All plots saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="logs/cb")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.log_dir, "plots")
    plot_curves(args.log_dir, output_dir)