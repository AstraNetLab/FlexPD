"""
Neural TS 模型状态可视化。

读取 cts_state.pt，绘制：
  1. mean 分布（每个策略）
  2. std 分布（每个策略）
  3. 训练 loss 曲线

用法：
  python3 plot_state.py --state /path/to/cts_state.pt --out logs/cts_state_viz
"""
import os
import sys
import argparse
import logging

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from controller.scheduler.cts.model import NeuralTSModel


STRATEGY_NAMES = [
    "min_load", "max_compute", "min_network",
    "max_kv", "balanced", "random",
]


def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(message)s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", default="logs/cts_state_viz")
    args = parser.parse_args()

    setup_logging()
    os.makedirs(args.out, exist_ok=True)

    logging.info("Loading %s", args.state)
    ckpt = torch.load(args.state, map_location="cpu")

    if "model" not in ckpt:
        logging.error("Not a Neural TS state file (no 'model' key)")
        return

    model = NeuralTSModel(state_dim=16, num_strategies=6, hidden=32)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # 采样 state 输入
    n = 500
    states = torch.rand(n, 16)

    with torch.no_grad():
        mean, log_std = model(states)
        std = torch.exp(log_std)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams['axes.unicode_minus'] = False

    # 1. mean 分布
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in range(6):
        ax.hist(mean[:, k].numpy(), bins=30, alpha=0.5, label=STRATEGY_NAMES[k])
    ax.set_xlabel("Mean μ(s, k)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Neural TS — Mean per Strategy", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(args.out, "mean_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. std 分布
    fig, ax = plt.subplots(figsize=(10, 6))
    for k in range(6):
        ax.hist(std[:, k].numpy(), bins=30, alpha=0.5, label=STRATEGY_NAMES[k])
    ax.set_xlabel("Std σ(s, k)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Neural TS — Std per Strategy", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(args.out, "std_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. loss 曲线
    loss_hist = ckpt.get("loss_history", [])
    if loss_hist:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(loss_hist, linewidth=1.5, color='coral')
        ax.set_xlabel("Update Step", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_title("Neural TS Training Loss", fontsize=14)
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(args.out, "loss.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    logging.info("Total updates: %d", ckpt.get("total_updates", 0))
    logging.info("Done. Check %s", args.out)


if __name__ == "__main__":
    main()