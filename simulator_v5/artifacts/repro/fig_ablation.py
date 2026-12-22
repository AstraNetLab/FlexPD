"""特征消融图：跨拓扑归一化收敛曲线 + 最终提升柱状图。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import PALETTE, apply, save  # noqa: E402

apply()

# 每个训练世界的随机策略基线（均匀随机，300 请求，来自训练脚本输出）
BASE = {
    "2Px2D s2w2": -0.121,
    "3Px2D s2w2": -0.192,
    "3Px3D s2w2": -0.109,
    "3Px3D s1w1": 0.000,
}
GROUPS = [
    ("A0 full (11d)", "A0", PALETTE["blue"]),
    ("A2 w/o capacity (8d)", "A2", PALETTE["red"]),
    ("A4 w/o network (9d)", "A4", PALETTE["purple"]),
    ("A3 w/o health (8d)", "A3", PALETTE["green"]),
    ("A1 w/o match (8d)", "A1", PALETTE["light"]),
]


def load(g):
    pat = ("simulator_v5/artifacts/logs/s19_scale_s777/logs/run_seed*.jsonl" if g == "A0"
           else f"simulator_v5/artifacts/logs/abl_{g}_s777/logs/run_seed*.jsonl")
    fs = sorted(Path().glob(pat))
    if not fs:
        return None
    rows = [json.loads(l) for f in fs for l in f.open() if l.strip()]
    per = {}
    for r in rows:
        w, e = r.get("world") or "", int(r["ep"])
        nd = int(r.get("n_done") or 0)
        rd = float(r.get("r_done") or 0.0)
        if not nd or w not in BASE:
            continue
        d = per.setdefault(e, {})
        t = d.setdefault(w, [0.0, 0])
        t[0] += rd * nd
        t[1] += nd
    eps = sorted(per)
    curve = []
    for e in eps:
        vals = [v[0] / v[1] - BASE[w] for w, v in per[e].items() if v[1]]
        curve.append(np.mean(vals) if vals else np.nan)
    curve = np.array(curve)
    # 6 点滑窗（4 个世界一个完整循环，取 4）
    k = 4
    if len(curve) >= k:
        sm = np.convolve(curve, np.ones(k) / k, mode="valid")
        xs = np.arange(len(sm)) + k / 2
    else:
        sm, xs = curve, np.array(eps, dtype=float)
    return np.array(eps, dtype=float), curve, xs, sm


fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0),
                              gridspec_kw={"width_ratios": [1.75, 1]})
final = []
for name, g, c in GROUPS:
    out = load(g)
    if out is None:
        continue
    eps, raw, xs, sm = out
    ax.plot(eps, raw, color=c, alpha=0.18, lw=0.7, zorder=1)
    ax.plot(xs, sm, color=c, lw=2.0, label=name, zorder=2)
    final.append((name, float(np.mean(raw[-60:])), c))

ax.axhline(0, color="0.6", ls="--", lw=0.8, zorder=0)
ax.set_xlabel("Episode")
ax.set_ylabel("Normalized gain over random")
ax.set_xlim(0, 300)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("(a) Convergence under feature ablation", fontsize=10)

names = [f[0] for f in final][::-1]
vals = [f[1] for f in final][::-1]
cols = [f[2] for f in final][::-1]
bars = ax2.barh(names, vals, color=cols, height=0.6)
base = [v for n, v, _ in final if n.startswith("A0")][0]
for b, v in zip(bars, vals):
    ax2.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", fontsize=8.5)
ax2.axvline(base, color="0.4", ls="--", lw=0.8)
ax2.set_xlim(0, max(vals) * 1.22)
ax2.set_xlabel("Gain (last 60 episodes)")
ax2.set_title("(b) Final performance", fontsize=10)
ax2.tick_params(axis="y", labelsize=8.5)

fig.tight_layout()
save(fig, "fig3_ablation")
print("saved fig3_ablation")
