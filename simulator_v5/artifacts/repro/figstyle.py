"""统一的论文图风格（三张图共用）。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "blue": "#3B6FB6",
    "red": "#C0504D",
    "green": "#4F9A5A",
    "purple": "#7B6AA8",
    "orange": "#D98B3A",
    "grey": "#7F7F7F",
    "light": "#B8CBE4",
}
SERIES = [PALETTE["blue"], PALETTE["red"], PALETTE["green"],
          PALETTE["purple"], PALETTE["orange"], PALETTE["grey"]]


def apply():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#333333",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, stem: str):
    from pathlib import Path
    p = Path("simulator_v5/artifacts/figs")
    p.mkdir(parents=True, exist_ok=True)
    fig.savefig(p / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(p / f"{stem}.pdf", bbox_inches="tight")
    print(f"图：{p / (stem + '.png')}")
