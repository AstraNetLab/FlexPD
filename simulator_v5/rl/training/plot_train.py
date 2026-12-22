"""S1 论文图（F1~F9）。

数据源（全部来自训练日志，无需重跑仿真）：
  logs/step_diag_seed{seed}.csv   每步一行：奖励/regret/熵/链路/队列
  logs/step_seed{seed}.csv        每步每候选一行：逐候选 r_raw / adv
  logs/train_seed{seed}.csv       每 episode 一行
  logs/eval_seed{seed}.csv        每次评估一行（固定评估集）
  result/eval_scalability.csv     可选：run_verify.py E1 的产出（F8）

约定：dpi=150、figsize=(6,4)、11pt、png+pdf 双份；数据缺失时跳过该图而不报错。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIGSIZE = (6.0, 4.0)
DPI = 150
FS = 11


def _read(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _num(rows: Sequence[dict], key: str) -> np.ndarray:
    out = []
    for r in rows:
        v = r.get(key)
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return np.array(out, dtype=float)


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(out_dir / f"{name}{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {name}.png/.pdf")


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    """指数滑动平均（忽略 nan）。"""
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    alpha = 2.0 / (span + 1.0)
    prev = float("nan")
    for i, v in enumerate(x):
        if not np.isfinite(v):
            out[i] = prev
            continue
        prev = v if not np.isfinite(prev) else alpha * v + (1 - alpha) * prev
        out[i] = prev
    return out


def _fill_nan(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).any():
        return y
    idx = np.arange(len(y))
    good = np.isfinite(y)
    return np.interp(idx, idx[good], y[good])


def _valid_regret(diag: List[dict]):
    """取出可用于 hindsight regret 的步：剔除 warmup(nan) 与「全候选被截断」步。

    全截断步里所有候选都是同一套悲观估计，max 与被选值相等 → regret 恒为 0，
    这是截断伪影，不是"选对了"，必须排除，否则 4 候选 episode 的 regret 被系统性压低。
    """
    ep = _num(diag, "episode")
    st = _num(diag, "step")
    gs = _num(diag, "global_step")
    rt = _num(diag, "regret_true")
    ta = _num(diag, "truncated_all") if diag and "truncated_all" in diag[0] else np.zeros_like(ep)
    keep = np.isfinite(rt) & (ta == 0)
    return ep[keep], st[keep], gs[keep], rt[keep], float((~keep).sum())


# ---------------------------------------------------------------------------
# F1 累积 regret
# ---------------------------------------------------------------------------

def fig1_cumulative_regret(diag: List[dict], out_dir: Path, **_) -> None:
    ep, st, gs, regret, n_drop = _valid_regret(diag)
    if regret.size < 2:
        print("  [skip] F1 数据不足")
        return
    regret = np.clip(regret, 0.0, None)          # 保证单调不减
    cum = np.cumsum(regret)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(gs, cum, lw=2, color="#1f77b4", label="cumulative regret")
    ax.set_xlabel("global step", fontsize=FS)
    ax.set_ylabel("cumulative regret", fontsize=FS)
    ax.set_title(f"F1  Cumulative hindsight regret (dropped {int(n_drop)} truncated steps)",
                 fontsize=FS - 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 1)
    _save(fig, out_dir, "fig1_cumulative_regret")


# ---------------------------------------------------------------------------
# F2 分段 regret
# ---------------------------------------------------------------------------

def fig2_segmented_regret(diag: List[dict], out_dir: Path, **_) -> None:
    ep, st, gs, regret, n_drop = _valid_regret(diag)
    if regret.size < 2:
        print("  [skip] F2 数据不足")
        return
    uniq = np.unique(ep)
    means = np.array([regret[ep == e].mean() for e in uniq])
    n_zero = int((regret == 0).sum())
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(uniq, means, "o", ms=4, alpha=0.5, color="#888888", label="per-episode mean")
    ax.plot(uniq, _ema(means, 3), lw=2, color="#d62728", label="EMA(3)")
    ax.set_xlabel("episode", fontsize=FS)
    ax.set_ylabel("mean regret", fontsize=FS)
    ax.set_title(f"F2  Segmented regret ({n_zero}/{regret.size} exact-zero)",
                 fontsize=FS - 2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 1)
    _save(fig, out_dir, "fig2_segmented_regret")


def fig2b_regret_by_bucket(diag: List[dict], out_dir: Path, **_) -> None:
    """F2b：按 n_valid 分桶的 regret。

    4/6/9 候选的 hindsight 最优难度不同，混在一条曲线里会把"题目变简单"误读成"策略变好"。
    """
    ep = _num(diag, "episode")
    rt = _num(diag, "regret_true")
    nv = _num(diag, "n_valid_cand")
    ta = _num(diag, "truncated_all") if diag and "truncated_all" in diag[0] else np.zeros_like(ep)
    keep = np.isfinite(rt) & (ta == 0)
    if keep.sum() < 2:
        print("  [skip] F2b 数据不足")
        return
    ep, rt, nv = ep[keep], rt[keep], nv[keep]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = {4: "#d62728", 6: "#ff7f0e", 9: "#1f77b4"}
    for k in sorted(set(nv.astype(int).tolist())):
        m = nv == k
        eps = np.unique(ep[m])
        means = np.array([rt[m][ep[m] == e].mean() for e in eps])
        ax.plot(eps, means, "o-", ms=4, lw=1.4, alpha=0.8,
                color=colors.get(k, "#555555"), label=f"n_valid={k}")
    ax.set_xlabel("episode", fontsize=FS)
    ax.set_ylabel("mean regret", fontsize=FS)
    ax.set_title("F2b  Regret by candidate-count bucket", fontsize=FS - 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig2b_regret_by_bucket")


# ---------------------------------------------------------------------------
# F3a / F3b 熵
# ---------------------------------------------------------------------------

def fig3a_entropy_across_ep(train: List[dict], out_dir: Path, **_) -> Optional[float]:
    ent = _num(train, "mean_entropy")
    ep = _num(train, "episode")
    if len(ent) < 2:
        print("  [skip] F3a 数据不足")
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(ep, ent, "o", ms=4, alpha=0.45, color="#888888", label="per-episode mean")
    ax.plot(ep, _ema(ent, 3), lw=2, color="#2ca02c", label="EMA(3)")
    ax.axhspan(1.2, 1.8, color="#2ca02c", alpha=0.10, label="target [1.2, 1.8]")
    ax.axhline(1.0, color="#d62728", ls="--", lw=1, label="floor 1.0")
    ax.set_xlabel("episode", fontsize=FS)
    ax.set_ylabel("policy entropy", fontsize=FS)
    ax.set_title("F3a  Entropy across episodes", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig3a_entropy_across_ep")
    return float(np.mean(ent[-3:]))


def fig3b_entropy_within_ep(diag: List[dict], out_dir: Path, picks=(0, 5, 10, 15), **_) -> Optional[float]:
    ep = _num(diag, "episode")
    st = _num(diag, "step")
    ent = _num(diag, "entropy")
    if len(ent) < 10:
        print("  [skip] F3b 数据不足")
        return None
    uniq = np.unique(ep)
    picks = [p for p in picks if p in set(uniq.tolist())] or list(uniq[-4:])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ep_min = float("nan")
    for p in picks:
        m = ep == p
        ax.plot(st[m], ent[m], lw=1.3, label=f"ep{p:02d}")
        if p == picks[-1]:
            ep_min = float(np.nanmin(ent[m]))
    ax.axhline(1.0, color="#d62728", ls="--", lw=1)
    ax.set_xlabel("step within episode", fontsize=FS)
    ax.set_ylabel("policy entropy", fontsize=FS)
    ax.set_title("F3b  Entropy within episode", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig3b_entropy_within_ep")
    return ep_min


def fig3a_norm_entropy(train: List[dict], out_dir: Path, **_) -> Optional[float]:
    """F3a-norm：归一化熵 H/ln(n_valid)，消除候选数差异带来的跳变假象。"""
    ent = _num(train, "mean_norm_entropy")
    ep = _num(train, "episode")
    if len(ent) < 2 or not np.isfinite(ent).any():
        print("  [skip] F3a-norm 数据不足（缺 mean_norm_entropy 列）")
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(ep, ent, "o", ms=4, alpha=0.45, color="#888888", label="per-episode mean")
    ax.plot(ep, _ema(ent, 3), lw=2, color="#2ca02c", label="EMA(3)")
    ax.axhspan(0.55, 0.85, color="#2ca02c", alpha=0.10, label="target [0.55, 0.85]")
    ax.axhline(0.50, color="#d62728", ls="--", lw=1, label="floor 0.50")
    ax.set_xlabel("episode", fontsize=FS)
    ax.set_ylabel("entropy / ln(n_valid)", fontsize=FS)
    ax.set_title("F3a  Normalized entropy across episodes", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig3a_norm_entropy")
    return float(np.nanmean(ent[-3:]))


def fig3b_norm_entropy(diag: List[dict], out_dir: Path, picks=(0, 5, 10, 15), **_) -> Optional[float]:
    """F3b-norm：ep 内归一化熵，判据取最后一个 episode 的 P10。"""
    ep = _num(diag, "episode")
    st = _num(diag, "step")
    ent = _num(diag, "norm_entropy")
    if len(ent) < 10 or not np.isfinite(ent).any():
        print("  [skip] F3b-norm 数据不足（缺 norm_entropy 列）")
        return None
    uniq = np.unique(ep)
    picks = [p for p in picks if p in set(uniq.tolist())] or list(uniq[-4:])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    p10_last = float("nan")
    for p in picks:
        m = ep == p
        ax.plot(st[m], ent[m], lw=1.3, label=f"ep{p:02d}")
        if p == picks[-1]:
            p10_last = float(np.nanpercentile(ent[m], 10))
    ax.axhline(0.50, color="#d62728", ls="--", lw=1, label="floor P10=0.50")
    ax.set_xlabel("step within episode", fontsize=FS)
    ax.set_ylabel("entropy / ln(n_valid)", fontsize=FS)
    ax.set_title("F3b  Normalized entropy within episode", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig3b_norm_entropy")
    return p10_last


# ---------------------------------------------------------------------------
# F4 固定评估集 goodput / SLO
# ---------------------------------------------------------------------------

def fig4_probe_goodput(eval_rows: List[dict], out_dir: Path, **_) -> Dict[str, float]:
    if len(eval_rows) < 2:
        print("  [skip] F4 数据不足")
        return {}
    ep = _num(eval_rows, "episode")
    gp = _num(eval_rows, "goodput")
    slo = _num(eval_rows, "slo_rate")
    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax1.plot(ep, gp, "o-", color="#1f77b4", lw=2, ms=4, label="goodput")
    ax1.set_xlabel("episode", fontsize=FS)
    ax1.set_ylabel("goodput (req/s)", fontsize=FS, color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ep, slo, "s--", color="#ff7f0e", lw=1.6, ms=4, label="SLO rate")
    ax2.set_ylabel("SLO double-pass rate", fontsize=FS, color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax1.set_title("F4  Fixed-eval goodput & SLO", fontsize=FS)
    _save(fig, out_dir, "fig4_probe_goodput")
    out = {}
    for key_ep in (5, 10, 15):
        m = ep == key_ep
        if m.any():
            out[f"ep{key_ep}"] = float(gp[m].mean())
    return out


# ---------------------------------------------------------------------------
# F5 奖励-熵 联合
# ---------------------------------------------------------------------------

def fig5_reward_entropy_joint(diag: List[dict], out_dir: Path, **_) -> None:
    ep = _num(diag, "episode")
    r = _num(diag, "r_raw")
    ent = _num(diag, "entropy")
    ta = _num(diag, "truncated_all") if diag and "truncated_all" in diag[0] else np.zeros_like(ep)
    # 截断步的 r_raw 是悲观估计，会把 reward 曲线压低成假凹陷，故只统计非截断步
    ok = np.isfinite(r) & (ta == 0)
    if ok.sum() < 5:
        print("  [skip] F5 数据不足")
        return
    ep, r, ent = ep[ok], r[ok], ent[ok]
    uniq = np.unique(ep)
    r_mean = np.array([np.nanmean(r[ep == e]) for e in uniq])
    e_mean = np.array([np.nanmean(ent[ep == e]) for e in uniq])
    fig, ax1 = plt.subplots(figsize=FIGSIZE)
    ax1.plot(uniq, _ema(r_mean, 20), lw=2, color="#1f77b4", label="r_raw EMA(20)")
    ax1.set_xlabel("episode", fontsize=FS)
    ax1.set_ylabel("mean r_raw", fontsize=FS, color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(uniq, _ema(e_mean, 3), lw=2, color="#2ca02c", label="entropy EMA(3)")
    ax2.set_ylabel("policy entropy", fontsize=FS, color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.set_title("F5  Reward vs entropy (health check)", fontsize=FS)
    _save(fig, out_dir, "fig5_reward_entropy_joint")


# ---------------------------------------------------------------------------
# F6 advantage 分布
# ---------------------------------------------------------------------------

def _kde(x: np.ndarray, grid: np.ndarray, bw: Optional[float] = None) -> np.ndarray:
    """极简高斯核密度（不依赖 scipy）。"""
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.zeros_like(grid)
    bw = bw or max(1.06 * x.std() * x.size ** (-0.2), 1e-6)
    z = (grid[:, None] - x[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (x.size * bw * math.sqrt(2 * math.pi))


def fig6_adv_hist(step_rows: List[dict], out_dir: Path, **_) -> Optional[float]:
    adv = _num(step_rows, "adv")
    adv = adv[np.isfinite(adv)]
    if adv.size < 10:
        print("  [skip] F6 数据不足")
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(adv, bins=60, density=True, color="#9ecae1", alpha=0.7, label="advantage")
    grid = np.linspace(float(adv.min()), float(adv.max()), 400)
    ax.plot(grid, _kde(adv, grid), lw=2, color="#08519c", label="KDE")
    med = float(np.median(np.abs(adv)))
    p_small = float((np.abs(adv) <= 0.05).mean())
    ax.axvline(0.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("advantage", fontsize=FS)
    ax.set_ylabel("density", fontsize=FS)
    ax.set_title(
        f"F6  Advantage  median|adv|={med:.3f}  P(|adv|<=0.05)={p_small:.3f}",
        fontsize=FS - 1,
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 1)
    _save(fig, out_dir, "fig6_adv_hist")
    return med


# ---------------------------------------------------------------------------
# F7 链路占比 + 机内队列深度
# ---------------------------------------------------------------------------

def fig7_link_distribution(diag: List[dict], out_dir: Path, **_) -> None:
    ep = _num(diag, "episode")
    link = [r.get("action_link", "") for r in diag]
    q = _num(diag, "queue_depth_local")
    if len(diag) < 20:
        print("  [skip] F7 数据不足")
        return
    uniq = np.unique(ep)
    if not uniq.size:
        print("  [skip] F7 无 episode")
        return
    loc = np.array([np.mean([l == "local" for l, e in zip(link, ep) if e == u]) for u in uniq])
    cross = 1.0 - loc
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.4), sharex=True)
    ax1.stackplot(uniq, loc, cross, labels=["local", "cross"],
                  colors=["#2ca02c", "#ff7f0e"], alpha=0.75)
    ax1.set_ylabel("action share", fontsize=FS)
    ax1.set_ylim(0, 1)
    ax1.set_title("F7  Link choice & intra-machine queue", fontsize=FS)
    ax1.legend(loc="lower right", fontsize=FS - 2)
    ax1.grid(alpha=0.3)
    q_ep = np.array([np.nanmean(q[ep == u]) for u in uniq])
    ax2.plot(uniq, _ema(q_ep, 3), lw=2, color="#9467bd", label="queue_depth_local EMA(3)")
    ax2.set_xlabel("episode", fontsize=FS)
    ax2.set_ylabel("normalized decode load", fontsize=FS)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=FS - 2)
    _save(fig, out_dir, "fig7_link_distribution")


# ---------------------------------------------------------------------------
# F8 候选数可扩展性（需 run_verify.py E1 产出；缺失则跳过）
# ---------------------------------------------------------------------------

def fig8_scalability(out_dir: Path, scal_csv: Optional[Path] = None, **_) -> None:
    path = scal_csv or (out_dir.parent / "eval_scalability.csv")
    rows = _read(path)
    if not rows:
        print(f"  [skip] F8 缺少 {path.name}（先跑 run_verify.py --exp E1）")
        return
    n = _num(rows, "n_cand")
    gp = _num(rows, "goodput")
    pol = [r.get("policy", "") for r in rows]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for name, color in (("ours", "#1f77b4"), ("rr", "#ff7f0e"), ("random", "#2ca02c")):
        m = np.array([p == name for p in pol])
        if m.any():
            order = np.argsort(n[m])
            ax.plot(n[m][order], gp[m][order], "o-", lw=2, ms=4, color=color, label=name)
    ax.set_xlabel("number of candidates", fontsize=FS)
    ax.set_ylabel("goodput (req/s)", fontsize=FS)
    ax.set_title("F8  Scalability vs candidate count", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 1)
    _save(fig, out_dir, "fig8_scalability")


# ---------------------------------------------------------------------------
# F9 采样数 K 对 advantage 方差的影响（离线重放）
# ---------------------------------------------------------------------------

def _step_rewards(step_rows: List[dict], diag: List[dict]):
    """把逐候选 r_raw 重组成每步的奖励向量 + 被选动作下标（按值匹配）。"""
    chosen = {}
    for r in diag:
        try:
            chosen[(int(r["episode"]), int(r["step"]))] = float(r["r_raw"])
        except (TypeError, ValueError):
            continue
    buckets: Dict[tuple, List[float]] = {}
    for r in step_rows:
        try:
            key = (int(r["episode"]), int(r["step"]))
            val = float(r["r_raw"])
        except (TypeError, ValueError):
            continue
        if np.isfinite(val):
            buckets.setdefault(key, []).append(val)
    steps = []
    for key, vals in buckets.items():
        c = chosen.get(key, float("nan"))
        if not np.isfinite(c) or len(vals) < 2:
            continue
        R = np.array(vals, dtype=float)
        idx = int(np.argmin(np.abs(R - c)))
        if abs(R[idx] - c) > 1e-5:
            continue
        steps.append((R, idx))
    return steps


def fig9_adv_variance(step_rows: List[dict], diag: List[dict], out_dir: Path,
                      draws: int = 20, **_) -> None:
    steps = _step_rewards(step_rows, diag)
    if len(steps) < 20:
        print("  [skip] F9 数据不足")
        return
    rng = np.random.default_rng(0)
    ks = [2, 3, 4, 6, 8, 16, "full"]
    res = {"naive": [], "loo": []}
    for k in ks:
        adv_n, adv_l = [], []
        for R, a in steps:
            others = [i for i in range(len(R)) if i != a]
            if k == "full" or k >= len(R):
                subset = np.arange(len(R))
            else:
                pick = rng.choice(others, size=min(k - 1, len(others)), replace=False)
                subset = np.append(pick, a)
            vals = R[subset]
            adv_n.append(R[a] - vals.mean())                       # 含 a（有偏）
            excl = vals[np.array(subset) != a]
            adv_l.append(R[a] - excl.mean() if excl.size else 0.0)  # 排除 a
        res["naive"].append(float(np.std(adv_n)))
        res["loo"].append(float(np.std(adv_l)))
    x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(x, res["naive"], "o-", lw=2, color="#d62728", label="naive (incl. a)")
    ax.plot(x, res["loo"], "s-", lw=2, color="#1f77b4", label="loo (excl. a)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("cf_sample_k", fontsize=FS)
    ax.set_ylabel("std of advantage", fontsize=FS)
    ax.set_title("F9  Advantage variance vs sample size", fontsize=FS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=FS - 1)
    _save(fig, out_dir, "fig9_adv_variance")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def plot_all(log_dir: Path, out_subdir: str = "figs", seeds: Optional[List[int]] = None,
             scal_csv: Optional[Path] = None) -> Dict[str, object]:
    """对给定日志目录出全部图，返回可用于门禁判定的关键指标。"""
    log_dir = Path(log_dir)
    logs = log_dir / "logs" if (log_dir / "logs").exists() else log_dir
    out_dir = log_dir / out_subdir
    seeds = seeds or [777]
    seed = seeds[0]

    diag = _read(logs / f"step_diag_seed{seed}.csv")
    step_rows = _read(logs / f"step_seed{seed}.csv")
    train = _read(logs / f"train_seed{seed}.csv")
    evals = _read(logs / f"eval_seed{seed}.csv")

    print(f"[plot_train] log_dir={logs}  seed={seed}  "
          f"diag={len(diag)} step={len(step_rows)} train={len(train)} eval={len(evals)}")

    metrics: Dict[str, object] = {}
    print("F1..F7 ...")
    fig1_cumulative_regret(diag, out_dir)
    fig2_segmented_regret(diag, out_dir)
    fig2b_regret_by_bucket(diag, out_dir)
    metrics["entropy_last3"] = fig3a_entropy_across_ep(train, out_dir)
    metrics["entropy_ep_last_min"] = fig3b_entropy_within_ep(diag, out_dir)
    metrics["norm_entropy_last3"] = fig3a_norm_entropy(train, out_dir)
    metrics["norm_entropy_ep_last_p10"] = fig3b_norm_entropy(diag, out_dir)
    metrics["goodput"] = fig4_probe_goodput(evals, out_dir)
    fig5_reward_entropy_joint(diag, out_dir)
    metrics["adv_median_abs"] = fig6_adv_hist(step_rows, out_dir)
    fig7_link_distribution(diag, out_dir)
    print("F8..F9 ...")
    fig8_scalability(out_dir, scal_csv=scal_csv)
    fig9_adv_variance(step_rows, diag, out_dir)
    print(f"[plot_train] 图已输出到 {out_dir}")
    return metrics


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="S1 论文图（F1~F9）")
    ap.add_argument("--log-dir", default="simulator_v5/result/s1_main",
                    help="训练输出目录（含 logs/ 与 checkpoint）")
    ap.add_argument("--out-subdir", default="figs")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--scal-csv", default=None, help="F8 的 E1 产出 CSV")
    a = ap.parse_args()
    plot_all(Path(a.log_dir), a.out_subdir, [a.seed],
             Path(a.scal_csv) if a.scal_csv else None)


if __name__ == "__main__":
    _main()
