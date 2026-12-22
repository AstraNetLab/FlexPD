"""图1：4 个代表拓扑的训练收敛。

(a) 2x2 分面：每个拓扑一条 reward-episode 曲线，纵轴是原始奖励值，
    水平虚线是**均匀随机策略**的实测水平（不看特征瞎选）。
(b) 跨拓扑归一化：每个 episode 减去该拓扑的随机基线，四条曲线叠在一起。
    如果归一化做得好，四条应当重合 —— 这本身就是"学到可迁移规律"的证据。
"""
from __future__ import annotations

import glob
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

PATTERN = sys.argv[1] if len(sys.argv) > 1 else "simulator_v5/artifacts/logs/s19_scale_s*/logs/run_seed*.jsonl"
STEM = sys.argv[2] if len(sys.argv) > 2 else "fig1_t4"

# (cross_mbps, qps) -> 展示名与排序
WINFO = {
    (750, 16): ("T0  2x2 pools (4 candidates)", "smallest deployment"),
    (750, 19): ("T1  3x2 pools (6 candidates)", "non-square: fewer decode pools"),
    (750, 22): ("T2  3x3 pools (9 candidates)", "standard deployment"),
    (750, 11): ("T3  3x3, 1 instance each (9 candidates)", "half capacity, same candidates"),
}
ORDER = list(WINFO.keys())


def key_of(d):
    try:
        return (int(round(float(d.get("w_cross")))), int(round(float(d.get("w_qps")))))
    except (TypeError, ValueError):
        return None


def load_ep_rewards(fp):
    rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["ep"]].append(r)
    out = []
    for ep in sorted(by_ep):
        seg = by_ep[ep]
        num = den = 0.0
        for x in seg:
            if x.get("r_done") is None or (x.get("n_done") or 0) <= 0:
                continue
            num += float(x["r_done"]) * float(x["n_done"])
            den += float(x["n_done"])
        if den <= 0:
            continue
        out.append((ep, key_of(seg[0]), num / den))
    return out


def load_random(probe_fp):
    """随机基线：从 probe jsonl 的 ep=-2 行取（与训练同为 300 请求口径）。"""
    out = {}
    try:
        for line in open(probe_fp, encoding="utf-8"):
            d = json.loads(line)
            if d.get("ep") != -2:
                continue
            for w in d.get("per_world", []):
                k = (int(round(float(w["cross"]))), int(round(float(w["qps"]))))
                out[k] = float(w["r"])
    except OSError:
        pass
    return out


def main():
    figstyle.apply()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    files = sorted(glob.glob(PATTERN))
    if not files:
        raise SystemExit(f"没找到日志：{PATTERN}")

    per_seed = [load_ep_rewards(f) for f in files]
    rnd_all = [load_random(str(Path(f).parent.parent / "logs" /
                             Path(f).name.replace("run_seed", "probe_seed"))) for f in files]

    # 每个拓扑的随机基线（跨 seed 平均）
    base = {}
    for k in ORDER:
        v = [r[k] for r in rnd_all if k in r]
        base[k] = float(np.mean(v)) if v else 0.0

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0), sharex=True)
    axes = axes.ravel()
    stats = {}
    for i, k in enumerate(ORDER):
        ax = axes[i]
        curves = []
        for s, recs in enumerate(per_seed):
            pts = [(ep, r) for ep, wk, r in recs if wk == k]
            if not pts:
                continue
            ep = np.array([p[0] for p in pts])
            v = np.array([p[1] for p in pts])
            curves.append((ep, v))
            ax.plot(ep, v, color=figstyle.PALETTE["light"], lw=0.7, zorder=1)
        if not curves:
            ax.set_visible(False)
            continue
        n = min(len(c[1]) for c in curves)
        grid_all = curves[0][0][:n]
        M = np.array([c[1][:n] for c in curves])
        raw = M.mean(axis=0)
        # 每个拓扑每 4 轮才出现一次，原始点列锯齿明显，做 5 点滑动平均
        K = 5 if n >= 5 else 1
        if K > 1:
            grid = grid_all[K // 2: K // 2 + n - K + 1]
            M = np.array([np.convolve(row, np.ones(K) / K, mode="valid") for row in M])
        else:
            grid = grid_all
        m = M.mean(axis=0)
        sd = M.std(axis=0, ddof=1) if len(M) > 1 else np.zeros(len(m))
        ci = 1.96 * sd / np.sqrt(max(len(M), 1))
        ax.plot(grid, m, color=figstyle.PALETTE["red"], lw=1.8, zorder=4)
        ax.fill_between(grid, m - ci, m + ci, color=figstyle.PALETTE["red"],
                        alpha=0.22, lw=0, zorder=3)
        ax.axhline(base[k], color="#555555", lw=1.1, ls=(0, (5, 3)), zorder=2,
                   label=f"random policy ({base[k]:.2f})")
        ax.set_title(f"{WINFO[k][0]}", loc="left", fontsize=8)
        ax.text(0.985, 0.05, WINFO[k][1], transform=ax.transAxes, ha="right",
                va="bottom", fontsize=5.8, color="#666666")
        ax.legend(loc="upper left", fontsize=5.6, framealpha=0.9)
        ax.margins(x=0.01, y=0.12)
        stats[k] = (base[k], float(np.mean(raw[-5:])), float(np.mean(raw[:5])))
        if i >= 2:
            ax.set_xlabel("episode")
        if i % 2 == 0:
            ax.set_ylabel("reward")

    fig.suptitle("Training convergence on four representative topologies", fontsize=9, x=0.005, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.text(0.005, -0.045,
             f"On-policy REINFORCE, no counterfactual rollouts, {len(files)} seeds, 300 requests per episode. "
             f"Learning rate 2e-5, epsilon-greedy 0.5 -> 0.05. Dashed line = measured uniform-random policy.",
             fontsize=6.2, color="#555555")
    figstyle.save(fig, STEM + "_facets")

    # ---- (b) 归一化曲线 ----
    fig2, ax = plt.subplots(figsize=(6.8, 3.6))
    for i, k in enumerate(ORDER):
        curves = []
        for recs in per_seed:
            pts = [(ep, r - base[k]) for ep, wk, r in recs if wk == k]
            if not pts:
                continue
            curves.append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts])))
        if not curves:
            continue
        n = min(len(c[1]) for c in curves)
        grid = curves[0][0][:n]
        m = np.mean([c[1][:n] for c in curves], axis=0)
        k6 = 6
        if n > k6:
            sm = np.convolve(m, np.ones(k6) / k6, mode="valid")
            xs = grid[k6 // 2: k6 // 2 + len(sm)]
        else:
            sm, xs = m, grid
        ax.plot(xs, sm, lw=1.6, color=figstyle.PALETTE[["blue", "red", "green", "purple"][i]],
                label=WINFO[k][0])
    ax.axhline(0, color="#888888", lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("episode")
    ax.set_ylabel("reward gain over random policy")
    ax.set_title("All four topologies, normalized by their random-policy baseline", loc="left", fontsize=8)
    ax.legend(loc="lower right", fontsize=6.4, framealpha=0.92)
    ax.margins(x=0.01, y=0.10)
    fig2.tight_layout()
    figstyle.save(fig2, STEM + "_norm")

    print(f"{'topology':32s} {'random':>8s} {'start':>8s} {'final':>8s} {'gain':>8s}")
    for k in ORDER:
        if k in stats:
            b, fin, st = stats[k]
            print(f"{WINFO[k][0]:32s} {b:>8.3f} {st:>8.3f} {fin:>8.3f} {fin - b:>+8.3f}")


if __name__ == "__main__":
    main()
