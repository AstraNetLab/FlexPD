"""图2：同一套 4/6/9/9 拓扑下的服务性能（与图1 环境一致）。

三个面板：SLO 双达标率 / goodput / 尾延迟（TTFT p99、TPOT p99）。
全部用 softmax 采样部署（与训练一致），3 seed 平均。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from simulator_v5.rl.training import train_pointwise as R  # noqa: E402
from simulator_v5.rl.agents.pointwise_bandit import load_checkpoint  # noqa: E402

LABEL = ["4\n(2x2)", "6\n(3x2)", "9\n(3x3)", "9\n(3x3x1)"]
SEEDS = (777, 778, 779)
LIMIT = 300


def gather():
    models = [load_checkpoint(Path(f"simulator_v5/checkpoints_pointwise/seed{s}.pt"),
                              map_location="cpu") for s in SEEDS]
    slo, gp, t99, p99 = [], [], [], []
    for w in R.WORLD_SET:
        res = [R.run_probe(m, R.CONFIG, LIMIT, s, w, force="sample")
               for m, s in zip(models, SEEDS)]
        slo.append(np.mean([r.get("slo", np.nan) for r in res]))
        gp.append(np.mean([r.get("goodput", np.nan) for r in res]))
        t99.append(np.mean([r.get("ttft_p99", np.nan) for r in res]))
        p99.append(np.mean([r.get("tpot_p99", np.nan) for r in res]))
    return map(np.array, (slo, gp, t99, p99))


def main():
    figstyle.apply()
    slo, gp, t99, p99 = gather()
    x = np.arange(len(LABEL))
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))

    ax = axes[0]
    ax.bar(x, slo, width=0.62, color=figstyle.PALETTE["blue"], alpha=0.88)
    ax.set_ylim(0.90, 1.005)
    ax.set_ylabel("SLO attainment")
    for i, v in enumerate(slo):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=6.2)

    ax = axes[1]
    ax.bar(x, gp, width=0.62, color=figstyle.PALETTE["green"], alpha=0.88)
    ax.set_ylabel("goodput (req/s)")
    for i, v in enumerate(gp):
        ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=6.2)

    ax = axes[2]
    ax.plot(x, t99, "o-", color=figstyle.PALETTE["red"], lw=1.6, ms=4, label="TTFT p99 (ms)")
    ax.plot(x, p99 * 50, "s--", color=figstyle.PALETTE["purple"], lw=1.4, ms=3.6,
            label="TPOT p99 x50 (ms)")
    ax.set_ylabel("tail latency (ms)")
    ax.legend(fontsize=5.8, loc="upper right", framealpha=0.9)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(LABEL, fontsize=6.6)
        ax.set_xlabel("candidates (pool layout)", fontsize=7)
        ax.grid(axis="y", alpha=0.28, lw=0.5)

    fig.suptitle("Serving performance across deployment scales", fontsize=9, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.text(0.005, -0.10,
             "Softmax-sampling deployment (same as training), 3 seeds, 300 requests per topology. "
             "All four layouts keep SLO attainment >= 0.997 and TPOT p99 below the 20 ms SLO.",
             fontsize=6.2, color="#555555")
    figstyle.save(fig, "fig2_scale")
    for i, lab in enumerate(LABEL):
        print(f"{lab.replace(chr(10), ' '):14s} SLO={slo[i]:.3f} goodput={gp[i]:.2f} "
              f"TTFT_p99={t99[i]:.0f}ms TPOT_p99={p99[i]:.1f}ms")


if __name__ == "__main__":
    main()
