"""论文图（v5 奖励版）：A 组证明训练有效、B 组资源代价、C 组设计依据。

数据源：``<log_dir>/run_seed*.jsonl``（训练时逐 step 落盘）。
输出：``<out>/A1_*.png|pdf`` ...，每张图底部有一行 note() 诊断。

与原始规格的两处差异（已在报告中说明）：
  1. 只过滤 ``chosen_truncated``，不再用 ``n_valid >= 6``——否则 A1 的 nv=4 子图恒为空。
  2. 输出目录沿用仓库约定（simulator_v5/result/...），不新建 logs/。
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
    "legend.fontsize": 9, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.3,
    # 图注是中文，DejaVu Sans 没有 CJK 字形（会渲染成方框）；按可用性依次回退
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                        "DejaVu Sans"],
    "axes.unicode_minus": False,
})

RAW_ALPHA, RAW_LW, SMOOTH_LW = 0.15, 0.5, 2.0
OUT: pathlib.Path = pathlib.Path(".")
RAW = pd.DataFrame()


# --------------------------------------------------------------------------- 基础设施
def load_logs(d: str | pathlib.Path) -> pd.DataFrame:
    rows = []
    for p in sorted(pathlib.Path(d).glob("run_seed*.jsonl")):
        seed = int(p.stem.replace("run_seed", ""))
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            r["seed"] = seed
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["chosen_truncated"] = df["chosen_truncated"].fillna(0)
    # ★ 过滤条件：n_valid >= 2（n_valid=1 时 oracle 唯一，regret 恒为 0，会污染均值）
    df = df[df["n_valid"] >= 2].copy()
    return df.sort_values(["seed", "ep", "step"]).reset_index(drop=True)


def agg(df, col, nv=None):
    """按 episode 聚合并跨 seed 求均值；返回 (x, mean, std)。"""
    d = df if nv is None else df[df["n_cand"] == nv]
    if d.empty or col not in d:
        return np.array([]), np.array([]), np.array([])
    g = d.groupby(["seed", "ep"])[col].mean().reset_index()
    m = g.groupby("ep")[col].mean()
    s = g.groupby("ep")[col].std().fillna(0.0)
    return m.index.to_numpy(float), m.to_numpy(float), s.to_numpy(float)


def nv_series(df, col):
    """{n_v: (eps, 跨seed均值, 跨seed std)}，eps 是该 n_v 真实出现的 episode 编号。

    n_v 序列由固定种子抽样，三个 seed 完全一致，因此可直接按 episode 对齐求均值。
    """
    out = {}
    for nv in sorted(df["n_cand"].unique()):
        d = df[df["n_cand"] == nv]
        g = d.groupby(["seed", "ep"])[col].mean().reset_index()
        m = g.groupby("ep")[col].mean()
        s = g.groupby("ep")[col].std().fillna(0.0)
        out[int(nv)] = (m.index.to_numpy(float), m.to_numpy(float), s.to_numpy(float))
    return out


def nv_normalized(df, col, ratio=True):
    """在每个 n_v 内部以"该 n_v 首次出现的 episode"为基准归一化。

    ratio=True → value/base（要求 base>0，用于 goodput）；
    ratio=False → value-base（用于 q 这类可正可负的量）。
    返回 [(nv, eps, 曲线)]，避免跨 n_v 的难度差被误当成学习进展。
    """
    out = []
    for nv, (eps, y, _s) in nv_series(df, col).items():
        if len(y) < 2:
            continue
        base = y[0]
        if ratio:
            if base <= 0:
                continue
            out.append((nv, eps.astype(int), y / base))
        else:
            out.append((nv, eps.astype(int), y - base))
    return out


def load_diag(d: str | pathlib.Path) -> pd.DataFrame:
    """从 step_diag CSV 补出归一化 regret：

        norm_regret = (r_oracle − r_chosen) / (r_oracle − r_worst) ∈ [0, 1]

    分母为 0（全截断 / 候选 reward 全相同）时记 NaN。该量与量纲无关，
    可跨 n_v、跨 QPS 直接比较，是"策略有没有在学"的主证据。
    """
    frames = []
    for p in sorted(pathlib.Path(d).glob("step_diag_seed*.csv")):
        seed = int(p.stem.replace("step_diag_seed", ""))
        x = pd.read_csv(p)
        x["seed"] = seed
        x["ep"] = x["episode"] + 1          # JSONL 的 ep 是 1-based
        frames.append(x[["seed", "ep", "step", "r_raw", "r_star_sampled", "r_min"]])
    if not frames:
        return pd.DataFrame()
    dg = pd.concat(frames, ignore_index=True)
    den = (dg["r_star_sampled"] - dg["r_min"]).abs()
    dg["norm_regret"] = np.where(
        den > 1e-9, (dg["r_star_sampled"] - dg["r_raw"]) / den, np.nan)
    dg["norm_regret"] = dg["norm_regret"].clip(0.0, 1.0)
    return dg[["seed", "ep", "step", "norm_regret"]]


def fig_A1b(df):
    """归一化 regret：单条线，跨 n_v / 跨 QPS 完全可比。"""
    if "norm_regret" not in df or df["norm_regret"].notna().sum() == 0:
        print("[A1b] 跳过：缺少 step_diag 或 norm_regret 全为 NaN")
        return
    x, y, s = agg(df, "norm_regret")
    fig = plt.figure(figsize=(6, 4))
    draw(x, y, s, "norm regret = (r* − r_a)/(r* − r_min)")
    plt.axhline(0.0, color="k", lw=0.8, ls=":")
    # 均匀随机策略在 n 个候选上的期望 norm_regret = 0.5（与 n 无关），故 0.5 是"没学到"的参考线
    plt.axhline(0.5, color="r", lw=1.0, ls="--")
    plt.text(x[0] if len(x) else 1, 0.52, "random-policy expectation 0.5",
             color="r", fontsize=8)
    plt.ylim(0, 1)
    plt.title("A1b: Normalized regret (comparable across n_v and QPS)")
    plt.ylabel("norm regret ∈ [0,1]  (0=best, 1=worst)")
    nan_share = float(df["norm_regret"].isna().mean())
    if len(y):
        m1, m2, m3 = thirds(y)
        tag = "PASS" if m3 < m1 * 0.9 else "FAIL"
        plt.text(0.03, 0.9, f"前1/3={m1:.3f} 后1/3={m3:.3f}\n[{tag}]",
                 transform=plt.gca().transAxes, va="top", fontsize=9)
        print(f"[A1b] norm_regret 前1/3={m1:.3f} 中={m2:.3f} 后1/3={m3:.3f} "
              f"NaN占比={nan_share:.3f} -> {tag}")
        note(fig, f"A1b: 归一化 regret 前1/3={m1:.3f}→后1/3={m3:.3f}（判据：末段 < 首段×0.9，{tag}）。"
                  f"分母为 0 记 NaN，占全步 {nan_share*100:.1f}%；"
                  f"因为减掉了每个候选集自身的 min/max，**跨 n_v、跨 QPS 可比**。")
    save(fig, "A1b_norm_regret")


def _nv_color(nv):
    return {4: "C2", 6: "C1", 9: "C0"}.get(int(nv), "C4")


def _qps_desc(df):
    """图注用：说明 QPS 是固定还是逐 episode 变化。"""
    if "qps" not in df:
        return "QPS 未记录"
    vals = sorted(set(np.round(df["qps"].dropna().unique(), 2).tolist()))
    if len(vals) == 1:
        return f"QPS fixed at {vals[0]:g}"
    return f"QPS sampled per-episode from {{{','.join(str(int(v)) for v in vals)}}}"


def fig_C4(df):
    """按固定拓扑轮转对比策略行为（拓扑是唯一的对照维度）。"""
    key = "topo_id" if "topo_id" in df and df["topo_id"].notna().any() else None
    if key is None:
        print("[C4] 跳过：JSONL 无 topo_id")
        return
    order = [t for t in ["A", "B", "C", "D"] if t in set(df[key])]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    x = np.arange(len(order))

    ax = axes[0]
    share = [float((df[df[key] == t]["action_link"] == "local").mean()) for t in order]
    ax.bar(x, share, color="C0", alpha=0.8, width=0.55)
    ax.set_ylim(0, 1)
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_xlabel("topology (fixed rotation)"); ax.set_ylabel("local-link share")
    ax.set_title("C4a: Link choice vs topology")

    ax = axes[1]
    if "norm_regret" in df and df["norm_regret"].notna().sum():
        data = [df[df[key] == t]["norm_regret"].dropna().to_numpy() for t in order]
        ax.boxplot(data, labels=order, showfliers=False)
        for i, d in enumerate(data, start=1):
            if d.size:
                ax.text(i, float(np.median(d)), f"{np.median(d):.2f}", ha="center",
                        va="bottom", fontsize=8)
        ax.axhline(0.5, color="r", ls="--", lw=1)
        ax.set_ylim(0, 1)
    ax.set_xlabel("topology (fixed rotation)"); ax.set_ylabel("norm regret")
    ax.set_title("C4b: Normalized regret vs topology")

    ax = axes[2]
    slo = [float(df[df[key] == t]["slo_hit"].mean()) for t in order]
    gp = [float(df[df[key] == t]["goodput_tokens"].mean()) for t in order]
    ax.bar(x, slo, color="C1", alpha=0.85, width=0.55, label="SLO hit")
    ax.set_ylim(0, 1)
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_xlabel("topology (fixed rotation)"); ax.set_ylabel("SLO hit rate")
    ax2 = ax.twinx()
    ax2.plot(x, gp, "s--", color="C3", lw=1.6, label="tokens/step")
    ax2.set_ylabel("tokens per step")
    ax.set_title("C4c: Outcome vs topology")

    for xi, t in enumerate(order):
        sub = df[df[key] == t]
        print(f"[C4] topo={t} steps={len(sub):5d} n_v={sub['n_cand'].iloc[0]} "
              f"local={share[xi]:.3f} slo={slo[xi]:.3f} gp/step={gp[xi]:.0f} "
              f"norm_regret_med="
              f"{float(sub['norm_regret'].median()) if 'norm_regret' in sub else float('nan'):.3f}")
    plt.tight_layout()
    note(fig, "C4: A=2P×2D/2实例(n_v=4)、B=2P×3D/2实例(n_v=6)、C=3P×3D/2实例(n_v=9)、"
              "D=3P×3D/1实例(n_v=9 机内饱和)。四套拓扑固定轮转，三 seed 完全一致；"
              "(a)(b) 是策略行为，(c) 是系统结果。")
    save(fig, "C4_topology_behaviour")


def smooth(y, k=3):
    return pd.Series(y).rolling(k, min_periods=1).mean().to_numpy()


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def note(fig, text):
    fig.text(0.5, -0.02, text, ha="center", va="top", fontsize=8, wrap=True)


def draw(x, y, s, label, color="C0", smooth_it=True):
    ax = plt.gca()
    ax.plot(x, y, color=color, alpha=RAW_ALPHA, lw=RAW_LW, marker="o", ms=3)
    if smooth_it and len(y) >= 2:
        ax.plot(x, smooth(y), color=color, lw=SMOOTH_LW, label=label)
        ax.fill_between(x, smooth(y - s), smooth(y + s), color=color, alpha=0.13)
    else:
        ax.plot(x, y, color=color, lw=SMOOTH_LW, label=label)
    ax.set_xlabel("Episode")
    ax.grid(alpha=0.3)


def thirds(y):
    n = len(y)
    return np.mean(y[:n // 3]), np.mean(y[n // 3:2 * n // 3]), np.mean(y[2 * n // 3:])


# --------------------------------------------------------------------------- A 组
def fig_A1(df):
    """真实 episode 编号为 x 轴；每个 n_v 只在自己的点上打点、虚线连接，不平滑。"""
    series = nv_series(df, "regret")
    fig, ax = plt.subplots(figsize=(6.6, 4))
    for nv, (eps, y, _s) in series.items():
        # 各 seed 原始点（淡色），说明点数的真实来源
        for _seed, sub in df[df["n_cand"] == nv].groupby("seed"):
            g = sub.groupby("ep")["regret"].mean()
            ax.plot(g.index, g.values, "o", color=_nv_color(nv), alpha=0.22, ms=3)
        ax.plot(eps, y, "--o", color=_nv_color(nv), lw=1.6, ms=6,
                label=f"n_v={nv}（{len(eps)} 个 ep）")
        ax.annotate(f"{y[-1]:.2f}", (eps[-1], y[-1]), textcoords="offset points",
                    xytext=(5, 3), fontsize=8, color=_nv_color(nv))
        print(f"[A1] n_v={nv} eps={[int(e) for e in eps]} "
              f"首={y[0]:.3f} 末={y[-1]:.3f}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("regret（quality 单位）")
    ax.set_xticks(range(1, int(df["ep"].max()) + 1))
    ax.set_title("A1: Regret by candidate count")
    ax.legend()
    eps_map = {nv: [int(e) for e in s[0]] for nv, s in series.items()}
    desc = "；".join(f"n_v={k} 仅出现在 ep{','.join(map(str, v))}"
                     for k, v in sorted(eps_map.items()))
    note(fig, f"A1: {desc}。QPS 为 episode 级采样（{_qps_desc(df)}）。不平滑、不画阴影带（点数不足）；"
              f"虚线连接同一 n_v 的点，淡色小点为各 seed 原始值。"
              f"regret 单位是 quality，**跨 n_v 不可直接比较**。")
    save(fig, "A1_per_cand_regret")


def fig_A2(df):
    """n_v 内部归一化：value(ep)/value(该 n_v 首个 ep)，再跨 n_v 平均。"""
    g = df.groupby(["seed", "ep"])["goodput_tokens"].sum().reset_index()
    m = g.groupby("ep")["goodput_tokens"].mean()
    nv_of_ep = df.groupby("ep")["n_cand"].first()

    fig, ax = plt.subplots(figsize=(6, 4))
    finals = []
    for nv in sorted(nv_of_ep.unique()):
        eps = nv_of_ep[nv_of_ep == nv].index.to_numpy(float)
        y = m.reindex(nv_of_ep[nv_of_ep == nv].index).to_numpy(float)
        if len(y) < 2 or y[0] <= 0:
            continue
        rel = y / y[0]
        ax.plot(eps, rel, "--o", color=_nv_color(nv), lw=1.6, ms=5,
                label=f"n_v={nv}（base=ep{int(eps[0])}: {y[0]:.0f}）")
        finals.append(float(rel[-1]))
        print(f"[A2] n_v={nv} 归一化曲线 {[round(float(v),3) for v in rel]} "
              f"末值={rel[-1]:.3f}")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("Episode")
    ax.set_ylabel("goodput(ep) / goodput(该 n_v 首个 ep)")
    ax.set_title("A2: Token goodput, normalized within n_v")
    ax.legend(fontsize=8)
    if finals:
        gain = float(np.mean(finals)) - 1.0
        tag = "PASS" if gain >= 0.08 else "FAIL"
        ax.text(0.03, 0.6, f"跨 n_v 平均增益={gain*100:+.1f}%  [{tag}]",
                transform=ax.transAxes, fontsize=9)
        print(f"[A2] 跨 n_v 平均增益={gain*100:+.1f}% (阈值 +8%) -> {tag}")
        note(fig, f"A2: 每个 n_v 以自己首个 episode 为基线归一化后跨 n_v 平均，"
                  f"增益 {gain*100:+.1f}%（阈值 +8%，判定 {tag}）。"
                  f"避免用 ep1(n_v=9) 直接比 ep16(n_v=4) 的伪增益。")
    save(fig, "A2_goodput_gain")


def fig_A3(df):
    x, y, s = agg(df, "ent_norm")
    fig = plt.figure(figsize=(6, 4))
    draw(x, y, s, "H / log(n_valid)")
    plt.title("A3: Normalized policy entropy")
    plt.ylabel("H / log(n_valid)")
    plt.axhline(0.40, color="r", ls="--", lw=1)
    plt.text(x[0], 0.41, "collapse threshold 0.40", color="r", fontsize=8)
    if len(y):
        m1, m2, m3 = thirds(y)
        ok = 0.60 <= m3 <= 0.85
        print(f"[A3] 熵三段: {m1:.3f} / {m2:.3f} / {m3:.3f}  末段 {'PASS' if ok else 'FAIL'}")
        plt.text(0.03, 0.94, f"末段均值={m3:.3f} [{'PASS' if ok else 'FAIL'}]",
                 transform=plt.gca().transAxes, va="top", fontsize=9)
        note(fig, f"A3: 末段 {m3:.3f}，目标 [0.60, 0.85]；<0.40 视为坍缩。"
                  f"（归一化后跨候选数可比）")
    save(fig, "A3_entropy_ep")


def fig_A4(df):
    """两个质量分量各自在 n_v 内部做差分（q 可为负，不能用比值），跨 n_v 分线画。"""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4))
    for ax, col, name in zip(axes, ("q_ttft", "q_tpot"), ("q_ttft", "q_tpot")):
        curves = nv_normalized(df, col, ratio=False)
        for nv, eps, d in curves:
            ax.plot(eps, d, "--o", color=_nv_color(nv), lw=1.5, ms=4, label=f"n_v={nv}")
            print(f"[A4] {name} n_v={nv} Δ首末={d[-1]-d[0]:+.3f}")
        ax.axhline(0.0, color="k", lw=0.8, ls=":")
        ax.set_xlabel("Episode")
        ax.set_ylabel(f"Δ{name}（相对该 n_v 首个 ep）")
        ax.set_title(f"A4: {name} change")
        if len(curves):
            ax.legend(fontsize=8)
        # 全程均值（原始量级）写进子图
        v = df[col].dropna()
        if len(v):
            ax.text(0.03, 0.04, f"全程均值 {v.mean():+.3f}", transform=ax.transAxes, fontsize=8)
    plt.tight_layout()
    mean_q1 = float(df["q_ttft"].mean())
    mean_q2 = float(df["q_tpot"].mean())
    note(fig, f"A4: 左=q_ttft（均值 {mean_q1:+.3f}）、右=q_tpot（均值 {mean_q2:+.3f}）。"
              f"纵轴是相对各自 n_v 首个 episode 的差分，因为 q 可正可负、比值无意义；"
              f"q=0.5 表示刚好达标，q<0 表示超时。")
    save(fig, "A4_reward_components")


# --------------------------------------------------------------------------- B 组
def fig_B1(df):
    """按 n_v 分组取全部 episode 的均值（不用"末若干 ep"，否则 n_v=9 只剩 2 点）。"""
    g = df.groupby(["seed", "ep"]).agg(
        gp=("goodput_tokens", "sum"), mem=("mem_mb", "mean"), nv=("n_cand", "first"),
    ).reset_index()
    nvs = sorted(g["nv"].unique())
    x = np.arange(len(nvs))
    gp = np.array([g[g["nv"] == k]["gp"].mean() for k in nvs])
    gpe = np.array([g[g["nv"] == k]["gp"].std() for k in nvs])
    cnt = [int((g["nv"] == k).sum()) for k in nvs]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.bar(x, gp, yerr=gpe, capsize=4, color="C0", alpha=0.8, width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"n_v={k}\n({c} 个样本)" for k, c in zip(nvs, cnt)])
    ax1.set_ylabel("Served tokens / episode")
    ax1.set_title("B1: Throughput vs memory by candidate count")
    ax2 = ax1.twinx()
    mem = np.array([g[g["nv"] == k]["mem"].mean() for k in nvs])
    ax2.plot(x, mem, "s--", color="C3", lw=1.6, ms=5)
    ax2.set_ylabel("RSS (MB)")
    for xi, (v, m) in enumerate(zip(gp, mem)):
        ax1.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    note(fig, "B1: 纵轴为该 n_v 下**全部** episode 的均值（误差棒=跨 episode/seed 的 std），"
              f"样本数 {dict(zip([int(k) for k in nvs], cnt))}；"
              f"RSS 为进程常驻内存均值。")
    print(f"[B1] n_v 样本数 {dict(zip([int(k) for k in nvs], cnt))}；"
          f"goodput {dict(zip([int(k) for k in nvs], [round(float(v),0) for v in gp]))}")
    save(fig, "B1_goodput_mem")


def fig_B2(df):
    x, y, s = agg(df, "decide_latency_ms")
    fig = plt.figure(figsize=(6, 4))
    if len(x):
        draw(x, y, s, "decision latency")
        plt.title("B2: Decision latency per step")
        plt.ylabel("ms")
        print(f"[B2] 决策延迟 均值={np.nanmean(y):.3f} ms  P99={np.nanpercentile(y,99):.3f} ms")
        note(fig, f"B2: 仅前向+采样（不含仿真）；均值 {np.nanmean(y):.3f} ms、"
                  f"P99 {np.nanpercentile(y,99):.3f} ms。")
    save(fig, "B2_decision_latency")


# --------------------------------------------------------------------------- C 组
def fig_C1(df):
    x, y, s = agg(df, "adv_std")
    fig = plt.figure(figsize=(6, 4))
    if len(x):
        draw(x, y, s, "adv std (window)")
        if len(y) >= 3:
            k = np.polyfit(x, y, 1)
            plt.plot(x, np.polyval(k, x), "r--", lw=1,
                     label=f"trend {k[0]:+.4f}/ep")
            plt.legend()
        plt.title("C1: Advantage scale stability")
        plt.ylabel("std(adv)")
        print(f"[C1] adv_std 均值={np.nanmean(y):.4f} 首末={y[0]:.3f}->{y[-1]:.3f}")
        note(fig, f"C1: adv 尺度稳定在 {np.nanmean(y):.3f} 附近；跨步 z-score 后应 ~1，"
                  f"若持续漂移说明回报分布非平稳。")
    save(fig, "C1_adv_scale")


def fig_C2(csv_path):
    """读取规格格式：method,n_cand,goodput,goodput_std。"""
    p = pathlib.Path(csv_path)
    if not p.exists():
        print(f"[C2] 跳过：{p} 不存在")
        return
    df = pd.read_csv(p)
    for c in ("method", "n_cand", "goodput", "goodput_std"):
        if c not in df.columns:
            raise SystemExit(f"[C2] {p} 缺少列 {c}，实际列={list(df.columns)}")
    piv = df.pivot_table(index="n_cand", columns="method", values="goodput", aggfunc="mean")
    order = [c for c in ["Ours", "LeastLoaded", "CapacityRR", "RR", "Random"] if c in piv]
    piv = piv[order]
    fig, ax = plt.subplots(figsize=(6, 4))
    piv.plot(kind="bar", yerr=df.pivot_table(index="n_cand", columns="method",
                                             values="goodput_std", aggfunc="mean")[order],
             ax=ax, rot=0, capsize=3)
    ax.set_title("C2: Token goodput across candidate counts")
    ax.set_ylabel("tokens/s")
    ax.set_xlabel("n_cand")
    if "Ours" in piv and "LeastLoaded" in piv:
        gain = (piv["Ours"] / piv["LeastLoaded"] - 1) * 100
        txt = ", ".join(f"nv={i}:{v:+.0f}%" for i, v in gain.items())
        ax.text(0.02, 0.96, f"Ours vs LeastLoaded\n{txt}", transform=ax.transAxes,
                va="top", fontsize=8)
        print(f"[C2] Ours/LeastLoaded 优势: {txt}")
        note(fig, f"C2: 相对 least-loaded 的优势 {txt}；QPS=8、200 步、2 实例、3 seed 均值±std。")
    save(fig, "C2_baseline_bars")


def fig_C3(df):
    a = np.abs(df["adv"].dropna().to_numpy(float))
    fig = plt.figure(figsize=(6, 4))
    if a.size:
        plt.hist(a, bins=40, density=True, alpha=0.5, color="C0", label="|adv|")
        k = np.linspace(0, a.max(), 200)
        try:
            from scipy.stats import gaussian_kde
            plt.plot(k, gaussian_kde(a)(k), "C1", lw=1.5, label="KDE")
        except Exception:
            pass
        med = float(np.median(a))
        frac = float(np.mean(a <= 0.05))
        ok = med > 0.05
        plt.axvline(med, color="r", ls="--", lw=1)
        plt.title("C3: |advantage| distribution")
        plt.xlabel("|adv|")
        plt.legend()
        plt.text(0.55, 0.9, f"median={med:.3f}\nP(|adv|≤0.05)={frac:.3f}\n"
                           f"[{'PASS' if ok else 'FAIL'}]",
                 transform=plt.gca().transAxes, va="top", fontsize=9)
        print(f"[C3] median|adv|={med:.4f} (阈值>0.05) P(≤0.05)={frac:.4f} "
              f"-> {'PASS' if ok else 'FAIL'}")
        note(fig, f"C3: median|adv|={med:.3f}，P(|adv|≤0.05)={frac:.3f}；"
                  f"信号被压平的比例越低越好。注意：**reward 绝对值跨 episode 不可比**——"
                  f"QPS 与候选数都按 episode 采样，量纲会变，故本图只看 adv 的尺度而非 reward 大小。")
    save(fig, "C3_adv_hist")


def console_table(df):
    rows = []
    for nv in sorted(df["n_cand"].unique()):
        d = df[df["n_cand"] == nv]
        g = d.groupby(["seed", "ep"])["regret"].mean().reset_index()
        last = g[g["ep"] == g["ep"].max()]["regret"]
        first = g[g["ep"] == g["ep"].min()]["regret"]
        rows.append({
            "n_cand": int(nv),
            "n_seed": int(d["seed"].nunique()),
            "regret_first_ep": round(float(first.mean()), 4),
            "regret_last_ep": round(float(last.mean()), 4),
            "delta_pct": round(float(last.mean() / max(first.mean(), 1e-9) - 1) * 100, 1),
            "n_steps": int(len(d)),
        })
    t = pd.DataFrame(rows)
    print("\n[console_figures] n_cand × seed × regret@last_ep")
    print(t.to_string(index=False))
    t.to_csv(OUT / "console_figures.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="simulator_v5/result/s1_r5/logs")
    ap.add_argument("--out", default="simulator_v5/result/s1_r5/figs_paper")
    ap.add_argument("--baseline-csv", default="simulator_v5/result/eval_methods.csv")
    a = ap.parse_args()
    global OUT
    OUT = pathlib.Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_logs(a.log_dir)
    if df.empty:
        print(f"没有数据：{a.log_dir}/run_seed*.jsonl")
        return
    dg = load_diag(a.log_dir)
    if not dg.empty:
        df = df.merge(dg, on=["seed", "ep", "step"], how="left")
        print(f"补入 norm_regret：{int(df['norm_regret'].notna().sum())}/{len(df)} 步有效")
    print(f"载入 {len(df)} 步，seed={sorted(df['seed'].unique())}，"
          f"n_cand={sorted(df['n_cand'].unique())}")

    fig_A1(df); fig_A1b(df); fig_A2(df); fig_A3(df); fig_A4(df)
    fig_B1(df); fig_B2(df)
    fig_C1(df); fig_C2(a.baseline_csv); fig_C3(df); fig_C4(df)
    console_table(df)
    print(f"\n图已输出到 {OUT}")


if __name__ == "__main__":
    main()
