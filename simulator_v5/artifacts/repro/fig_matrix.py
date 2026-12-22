"""矩阵扫描出图：SLO 满足率 / GoodPut 随 QPS 变化，以及两者的权衡前沿。"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CSV = Path("simulator_v5/artifacts/data/matrix_sweep.csv")
PANELS = [
    ("pointwise", "Learned (pointwise bandit)"),
    ("pso", "PSO"),
    ("rr", "Round Robin (primary)"),
    ("distserve", "DistServe"),
]
SEC_ORDER = [("rr", "RR"), ("slo", "SLO-aware"), ("balance", "SLO Balance")]
SEC_COLOR = {"rr": figstyle.PALETTE["grey"], "slo": figstyle.PALETTE["blue"],
             "balance": figstyle.PALETTE["red"]}
SEC_STYLE = {"rr": (0, (1, 1.2)), "slo": (0, (5, 2)), "balance": "-"}
SEC_MARK = {"rr": "s", "slo": "^", "balance": "o"}
BAND = (2.0, 7.0)


def load():
    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    data = {}
    for r in rows:
        data.setdefault((r["l1"], r["l2"]), []).append(
            (float(r["qps"]), float(r["slo_all"] or 0), float(r["gput_tok"] or 0)))
    for v in data.values():
        v.sort()
    return data


def xy(pts):
    return [p[0] for p in pts], [p[1] for p in pts]


def draw_panels(data, key, ylabel, title, stem, ylim):
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()
    for i, (l1, name) in enumerate(PANELS):
        ax = axes[i]
        ax.axvspan(*BAND, color="#F2F2F2", zorder=0)
        has_sec = any((l1, s) in data for s, _ in SEC_ORDER)
        if has_sec:
            for s, label in SEC_ORDER:
                pts = data.get((l1, s))
                if not pts:
                    continue
                xs, ys = zip(*[(p[0], p[key]) for p in pts])
                ax.plot(xs, ys, color=SEC_COLOR[s], ls=SEC_STYLE[s],
                        marker=SEC_MARK[s], ms=3.0, lw=1.5, label=label, zorder=3)
        else:
            pts = data.get((l1, "native"))
            xs, ys = zip(*[(p[0], p[key]) for p in pts])
            ax.plot(xs, ys, color=figstyle.PALETTE["purple"], ls="-",
                    marker="D", ms=3.0, lw=1.6, label="DistServe (end-to-end)", zorder=3)
        ax.set_title(name, loc="left", fontsize=8.5)
        ax.set_ylim(*ylim)
        ax.set_xlim(1.5, 30.5)
        ax.legend(loc="lower left" if key == 1 else "upper left",
                  fontsize=6.4, framealpha=0.9, frameon=True)
        if i >= 2:
            ax.set_xlabel("offered load (QPS)")
        if i % 2 == 0:
            ax.set_ylabel(ylabel)
    fig.suptitle(title, fontsize=9, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.text(0.005, -0.03,
             "3 prefill x 3 decode pools, 2 instances per pool, Azure trace (first 1000 requests), "
             "cross-machine KV link 750 Mbps, seed 0. Shaded band = 2-7 QPS.",
             fontsize=6.2, color="#555555")
    figstyle.save(fig, stem)


def draw_frontier(data):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for l1, name in PANELS:
        has_sec = any((l1, s) in data for s, _ in SEC_ORDER)
        if not has_sec:
            pts = data[(l1, "native")]
            ax.plot([p[1] * 100 for p in pts], [p[2] / 1000 for p in pts],
                    color=figstyle.PALETTE["purple"], ls="-", marker="D", ms=3.2,
                    lw=1.3, label="DistServe", zorder=3)
            continue
        for s, label in SEC_ORDER:
            pts = data.get((l1, s))
            if not pts:
                continue
            ax.plot([p[1] * 100 for p in pts], [p[2] / 1000 for p in pts],
                    color=SEC_COLOR[s], ls=SEC_STYLE[s], marker=SEC_MARK[s], ms=2.6,
                    lw=1.1, alpha=0.85,
                    label=f"{name.split(' ')[0]} + {label}" if s == "balance" else None,
                    zorder=3)
    ax.set_xlabel("SLO attainment (%)")
    ax.set_ylabel("GoodPut (k tokens/s)")
    ax.set_title("SLO attainment vs GoodPut, one point per load level", loc="left", fontsize=8.5)
    ax.set_xlim(20, 101)
    handles = [
        plt.Line2D([], [], color=figstyle.PALETTE["blue"], label="Learned primary"),
        plt.Line2D([], [], color=figstyle.PALETTE["green"], label="PSO primary"),
        plt.Line2D([], [], color=figstyle.PALETTE["orange"], label="RR primary"),
        plt.Line2D([], [], color=figstyle.PALETTE["purple"], marker="D", ls="-",
                   label="DistServe (end-to-end)"),
        plt.Line2D([], [], color="#444444", ls="-", marker="o", label="SLO Balance"),
        plt.Line2D([], [], color="#444444", ls=(0, (5, 2)), marker="^", label="SLO-aware"),
        plt.Line2D([], [], color="#444444", ls=(0, (1, 1.2)), marker="s", label="RR (secondary)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              fontsize=6.6, ncol=4, frameon=False)
    fig.tight_layout()
    figstyle.save(fig, "fig_matrix_frontier")


def main():
    figstyle.apply()
    if not CSV.exists():
        raise SystemExit(f"缺少 {CSV}，先跑 temp/matrix_sweep.py --all")
    data = load()
    draw_panels(data, 1, "SLO attainment", "SLO attainment vs offered load",
                "fig_matrix_slo", (0.18, 1.03))
    draw_panels(data, 2, "GoodPut (tokens/s)", "GoodPut vs offered load",
                "fig_matrix_gput", (0, 46000))
    draw_frontier(data)

    # 关键数字文本摘要
    print("\nQPS   " + "  ".join(f"{l1:>10s}" for l1, _ in PANELS))
    for q in (2.0, 5.0, 7.0, 13.0, 19.0, 25.0, 30.0):
        cells = []
        for l1, _ in PANELS:
            best = None
            for (a, _b), pts in data.items():
                if a != l1:
                    continue
                for p in pts:
                    if abs(p[0] - q) < 1e-6 and (best is None or p[2] > best):
                        best = p[2]
            cells.append(f"{best / 1000:10.1f}" if best else f"{'-':>10s}")
        print(f"{q:5.1f} " + "  ".join(cells))


if __name__ == "__main__":
    main()
