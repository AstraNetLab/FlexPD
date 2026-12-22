"""Bandit 训练曲线绘制。

读取 checkpoint_dir/logs/ 下所有 seed 的 train_seed*.csv 与 probe_seed*.csv，
跨 seed 聚合（均值±标准差），产出论文用图：

  fig1_regret.png        平均 regret vs episode（EMA 20，主图）
  fig2_regret_split.png  TTFT-regret 与 TPOT-regret（诊断图）
  fig3_hit_rate.png      oracle hit rate vs episode（滚动窗口 100）
  fig4_probe_slo.png     探针 SLO 双达标率 vs episode（各档 QPS）
  fig_probe_pcie.png     探针 PCIe 本地配对比例
  fig_step_*.png         逐 step 诊断（n_valid / r_raw / advantage 分布）
  L3 训练自查（不进论文）：
  fig_debug_loss.png          loss（只看有没有炸）
  fig_debug_reward_rel.png    策略奖励 / RR 奖励（效果验证主图）
  fig_debug_reward_by_qps.png 分 QPS 平均奖励
  fig_debug_grad_norm.png     梯度范数

设计原则（来自需求方）：
- 不画裸 reward vs episode：候选集与 QPS 每轮都在变，天然抖动，无法解读。
- regret / hit rate 才是训练是否学成的证据；探针绝对值才是横向对比 baseline 的依据。
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import numpy as np


def _ema(values: np.ndarray, window: int) -> np.ndarray:
    """指数滑动平均（alpha=2/(window+1)），与常见可视化口径一致。"""
    if window <= 1 or len(values) == 0:
        return values.astype(float)
    alpha = 2.0 / (window + 1.0)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _read_train(path: Path) -> Dict[str, np.ndarray]:
    cols = [
        "episode", "qps", "n_pairs", "n_steps", "n_updates",
        "mean_regret", "mean_regret_ttft", "mean_regret_tpot",
        "hit_rate_roll100", "mean_loss", "mean_adv", "timeout_rate",
        "mean_reward", "mean_reward_rr", "reward_rel", "grad_norm",
        "feat_ttft_std", "feat_tpot_std", "ep_sec",
    ]
    data = {c: [] for c in cols}
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for c in cols:
                v = row.get(c, "")
                try:
                    data[c].append(float(v) if v not in ("", "nan") else np.nan)
                except ValueError:
                    data[c].append(np.nan)
    return {c: np.asarray(data[c], dtype=float) for c in cols}


def _read_probe(path: Path) -> List[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (float(v) if k != "requests" else int(v))
                         for k, v in row.items()})
    return rows


def _aggregate(series_per_seed: List[np.ndarray], ema_window: int = 0):
    """把不同 seed 的等长序列聚合成 (mean, std)；长度不齐按最短对齐。"""
    if not series_per_seed:
        return None, None
    min_len = min(len(s) for s in series_per_seed)
    stacked = np.stack([s[:min_len] for s in series_per_seed], axis=0)
    if ema_window > 1:
        stacked = np.stack([_ema(s, ema_window) for s in stacked], axis=0)
    mean = np.nanmean(stacked, axis=0)
    std = np.nanstd(stacked, axis=0)
    return mean, std


def plot_all(ckpt_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_dir = Path(ckpt_dir) / "logs"
    if not log_dir.exists():
        raise FileNotFoundError(f"找不到日志目录: {log_dir}")
    train_files = sorted(log_dir.glob("train_seed*.csv"))
    probe_files = sorted(log_dir.glob("probe_seed*.csv"))
    if not train_files:
        raise FileNotFoundError(f"{log_dir} 下没有 train_seed*.csv")
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def draw(ax, x, y, color, label, std=None):
        """画一条序列；点很少时加 marker，单点时固定 x 轴范围。

        超短训练（1~3 episode）下折线只有一个点，``plot`` 不画线、``fill_between``
        也画不出面积，图会全白，所以这里必须显式处理。
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).any():
            return
        single = len(x) <= 3
        ax.plot(x, y, color=color, label=label,
                marker="o" if single else None, markersize=4 if single else None,
                linewidth=1.6)
        if std is not None and len(x) >= 2:
            ax.fill_between(x, y - std, y + std, alpha=0.2, color=color)
        if len(x) == 1:
            ax.set_xlim(x[0] - 0.5, x[0] + 0.5)

    train_data = [_read_train(p) for p in train_files]
    n_seeds = len(train_data)

    def get_col(name):
        return [d[name] for d in train_data]

    def has_data(name):
        """旧日志可能没有新列（全 NaN），此时跳过对应图而不是让 matplotlib 报错。"""
        return any(np.isfinite(arr).any() for arr in get_col(name))

    episodes = train_data[0]["episode"]

    # ---- Fig 1: mean regret ----
    fig, ax = plt.subplots(figsize=(8, 5))
    mean, std = _aggregate(get_col("mean_regret"), ema_window=20)
    draw(ax, episodes, mean, "tab:blue", "regret (EMA20)", std)
    ax.set_xlabel("episode")
    ax.set_ylabel("mean regret (raw reward, unclipped)")
    ax.set_title(f"Fig1  Training regret  ({n_seeds} seeds, mean±std)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_regret.png", dpi=130)
    plt.close(fig)

    # ---- Fig 2: TTFT / TPOT regret split ----
    fig, ax = plt.subplots(figsize=(8, 5))
    m_ttft, s_ttft = _aggregate(get_col("mean_regret_ttft"), ema_window=20)
    m_tpot, s_tpot = _aggregate(get_col("mean_regret_tpot"), ema_window=20)
    draw(ax, episodes, m_ttft, "tab:orange", "regret_ttft", s_ttft)
    draw(ax, episodes, m_tpot, "tab:green", "regret_tpot", s_tpot)
    ax.set_xlabel("episode")
    ax.set_ylabel("mean regret (unclipped)")
    ax.set_title(f"Fig2  Regret decomposition  ({n_seeds} seeds, EMA20)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_regret_split.png", dpi=130)
    plt.close(fig)

    # ---- Fig 3: hit rate (rolling 100) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    mean, std = _aggregate(get_col("hit_rate_roll100"), ema_window=0)
    draw(ax, episodes, mean, "tab:purple", "oracle hit rate (roll100)", std)
    ax.set_xlabel("episode")
    ax.set_ylabel("hit rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Fig3  Oracle hit rate  ({n_seeds} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_hit_rate.png", dpi=130)
    plt.close(fig)

    # ---- Fig 4: probe SLO double-pass (3 QPS) ----
    if probe_files:
        all_probe = [_read_probe(p) for p in probe_files]
        qps_set = sorted({r["qps"] for rows in all_probe for r in rows})
        fig, ax = plt.subplots(figsize=(8, 5))
        cmap = plt.get_cmap("tab10")
        for qi, qps in enumerate(qps_set):
            eps_list, vals = [], []
            for rows in all_probe:
                ep = np.array([r["episode"] for r in rows if r["qps"] == qps])
                v = np.array([r["double_pass"] for r in rows if r["qps"] == qps])
                eps_list.append(ep)
                vals.append(v)
            min_len = min(len(v) for v in vals)
            ep_common = eps_list[0][:min_len]
            stacked = np.stack([v[:min_len] for v in vals], axis=0)
            m = np.nanmean(stacked, axis=0)
            s = np.nanstd(stacked, axis=0)
            draw(ax, ep_common, m, cmap(qi), f"QPS {qps:g}", s)
        ax.set_xlabel("episode")
        ax.set_ylabel("SLO double-pass rate (TTFT & TPOT)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Fig4  Probe SLO attainment (greedy, frozen, {n_seeds} seeds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_probe_slo.png", dpi=130)
        plt.close(fig)

        # 探针 PCIe 比例（用户私心项）
        fig, ax = plt.subplots(figsize=(8, 5))
        for qi, qps in enumerate(qps_set):
            eps_list, vals = [], []
            for rows in all_probe:
                ep = np.array([r["episode"] for r in rows if r["qps"] == qps])
                v = np.array([r["pcie_ratio"] for r in rows if r["qps"] == qps])
                eps_list.append(ep)
                vals.append(v)
            min_len = min(len(v) for v in vals)
            ep_common = eps_list[0][:min_len]
            stacked = np.stack([v[:min_len] for v in vals], axis=0)
            m = np.nanmean(stacked, axis=0)
            s = np.nanstd(stacked, axis=0)
            draw(ax, ep_common, m, cmap(qi), f"QPS {qps:g}", s)
        ax.set_xlabel("episode")
        ax.set_ylabel("PCIe local-pair selection ratio")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Probe PCIe local-pair ratio (greedy, {n_seeds} seeds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_probe_pcie.png", dpi=130)
        plt.close(fig)

    # ---- L3 训练自查（不进论文，必须画）----
    # fig_debug_loss：只看有没有炸，不当收敛证据（REINFORCE 的 loss 无下界）
    if has_data("mean_loss"):
        fig, ax = plt.subplots(figsize=(8, 5))
        mean, std = _aggregate(get_col("mean_loss"), ema_window=20)
        draw(ax, episodes, mean, "tab:red", "loss (EMA20)", std)
        ax.set_xlabel("episode")
        ax.set_ylabel("loss")
        ax.set_title(f"Debug: training loss (diagnostic only, not for paper)  ({n_seeds} seeds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_debug_loss.png", dpi=130)
        plt.close(fig)

    # fig_debug_reward_rel：策略奖励 / RR 奖励（最干净的效果验证图，跨 QPS 可比）
    if has_data("reward_rel"):
        fig, ax = plt.subplots(figsize=(8, 5))
        mean, std = _aggregate(get_col("reward_rel"), ema_window=20)
        draw(ax, episodes, mean, "tab:blue", "policy reward / RR reward (EMA20)", std)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="RR baseline")
        ax.set_xlabel("episode")
        ax.set_ylabel("relative reward")
        ax.set_title(f"Debug: policy vs RR reward ratio  ({n_seeds} seeds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_debug_reward_rel.png", dpi=130)
        plt.close(fig)

    # fig_debug_reward_by_qps：分 QPS 的平均原始奖励（奖励是否真在涨）
    if has_data("mean_reward"):
        all_rows = [d for d in train_data]
        qps_values = sorted({float(v) for d in all_rows for v in d["qps"] if np.isfinite(v)})
        fig, ax = plt.subplots(figsize=(8, 5))
        cmap = plt.get_cmap("tab10")
        for qi, qps in enumerate(qps_values):
            vals = []
            for d in all_rows:
                mask_q = np.isclose(d["qps"], qps)
                col = d["mean_reward"][mask_q]
                col = col[np.isfinite(col)]
                if col.size:
                    vals.append(float(np.mean(col)))
            if vals:
                bar = ax.bar(qi, float(np.mean(vals)), width=0.55,
                             color=cmap(qi % 10), alpha=0.85)
                ax.bar_label(bar, fmt="%.3f", padding=2)
        ax.set_xticks(range(len(qps_values)))
        ax.set_xticklabels([f"{q:g}" for q in qps_values])
        ax.set_xlim(-0.6, max(0, len(qps_values) - 0.4))
        ax.set_xlabel("QPS")
        ax.set_ylabel("mean r_raw (episode average)")
        ax.set_title(f"Debug: reward by QPS  ({n_seeds} seeds)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_debug_reward_by_qps.png", dpi=130)
        plt.close(fig)

    # fig_debug_grad_norm：排查梯度爆炸/消失
    if has_data("grad_norm"):
        fig, ax = plt.subplots(figsize=(8, 5))
        mean, std = _aggregate(get_col("grad_norm"), ema_window=10)
        draw(ax, episodes, mean, "tab:olive", "grad norm (EMA10)", std)
        ax.set_yscale("log")
        ax.set_xlabel("episode")
        ax.set_ylabel("grad norm (log)")
        ax.set_title(f"Debug: gradient norm  ({n_seeds} seeds)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "fig_debug_grad_norm.png", dpi=130)
        plt.close(fig)

    print(f"[bandit_plots] 已生成 {n_seeds} 个 seed 的聚合曲线 -> {out_dir.resolve()}")

    # ---- 逐 step 诊断图（n_valid / r_raw / advantage 分布）----
    try:
        plot_step_diagnostics(Path(ckpt_dir))
    except FileNotFoundError as exc:
        print(f"[bandit_plots] 跳过 step 诊断图: {exc}")


def plot_step_diagnostics(ckpt_dir: Path) -> dict:
    """读 step_seed*.csv，产出三张逐 step 诊断图，并打印分位数摘要。

    返回摘要 dict（n_valid 分布、r_raw/adv 分位数、timeout 比例），供报告引用。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_dir = Path(ckpt_dir) / "logs"
    step_files = sorted(log_dir.glob("step_seed*.csv"))
    if not step_files:
        raise FileNotFoundError(f"{log_dir} 下没有 step_seed*.csv")

    n_valid_per_step = []
    r_raw_all, adv_all = [], []
    timeout_total, valid_total = 0, 0
    for path in step_files:
        seen_steps = set()
        with path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["episode"], row["step"])
                if key not in seen_steps:
                    seen_steps.add(key)
                    n_valid_per_step.append(float(row["n_valid"]))
                r_raw_all.append(float(row["r_raw"]))
                adv_all.append(float(row["adv"]))
                timeout_total += int(float(row["timeout"]))
                valid_total += 1

    r_raw_arr = np.asarray(r_raw_all, dtype=float)
    adv_arr = np.asarray(adv_all, dtype=float)
    nv_arr = np.asarray(n_valid_per_step, dtype=float)
    out_dir = Path(ckpt_dir)

    def _hist(values, title, xlabel, fname, bins=60):
        values = np.asarray(values, dtype=float)
        fig, ax = plt.subplots(figsize=(8, 5))
        span = float(np.max(values) - np.min(values)) if values.size else 0.0
        if values.size and span <= 1e-9:
            # 所有值相同：画一条竖线并固定范围，否则会出现一根柱铺满全屏
            ax.axvline(float(values[0]), color="tab:blue", linewidth=2,
                       label=f"all values = {float(values[0]):.4g}")
            ax.set_xlim(float(values[0]) - 0.5, float(values[0]) + 0.5)
            ax.legend()
        else:
            ax.hist(values, bins=bins, color="tab:blue", alpha=0.85)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)

    # 图 A：每步有效候选数分布（支撑"变长候选"论证）
    fig, ax = plt.subplots(figsize=(8, 5))
    vals, counts = np.unique(nv_arr, return_counts=True)
    pos = np.arange(len(vals))
    bars = ax.bar(pos, counts, width=0.5, color="tab:green", alpha=0.85)
    # 用类别轴而不是数值轴：只有一个候选数时不会出现一根柱铺满全屏
    ax.set_xticks(pos)
    ax.set_xticklabels([str(int(v)) for v in vals])
    ax.set_xlim(-0.6, len(vals) - 0.4)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_xlabel("n_valid (valid candidates per step)")
    ax.set_ylabel("step count")
    ax.set_title("Per-step candidate count distribution")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_step_nvalid.png", dpi=130)
    plt.close(fig)

    # 图 B：r_raw 原值分布（校准 clip 上限）
    _hist(r_raw_arr, "Counterfactual r_raw (unclipped)", "r_raw", "fig_step_rraw_hist.png")

    # 图 C：advantage 原值分布（检查 RR 轨迹是否有区分度）
    _hist(adv_arr, "Advantage (r_train - baseline)", "advantage", "fig_step_adv_hist.png")

    summary = {
        "n_valid_min": float(np.min(nv_arr)),
        "n_valid_max": float(np.max(nv_arr)),
        "n_valid_median": float(np.median(nv_arr)),
        "r_raw_p01": float(np.percentile(r_raw_arr, 1)),
        "r_raw_p10": float(np.percentile(r_raw_arr, 10)),
        "r_raw_p50": float(np.percentile(r_raw_arr, 50)),
        "r_raw_p90": float(np.percentile(r_raw_arr, 90)),
        "r_raw_p99": float(np.percentile(r_raw_arr, 99)),
        "r_raw_max": float(np.max(r_raw_arr)),
        "adv_p10": float(np.percentile(adv_arr, 10)),
        "adv_p50": float(np.percentile(adv_arr, 50)),
        "adv_p90": float(np.percentile(adv_arr, 90)),
        "adv_abs_p50": float(np.percentile(np.abs(adv_arr), 50)),
        "adv_abs_p90": float(np.percentile(np.abs(adv_arr), 90)),
        "adv_abs_p99": float(np.percentile(np.abs(adv_arr), 99)),
        "adv_abs_mean": float(np.mean(np.abs(adv_arr))),
        "frac_abs_adv_le_005": float(np.mean(np.abs(adv_arr) <= 0.05)),
        "timeout_rate": timeout_total / max(1, valid_total),
        "candidates_logged": int(valid_total),
        "steps_logged": int(len(nv_arr)),
    }
    print("[bandit_plots] step 诊断摘要:")
    for k, v in summary.items():
        print(f"    {k:>24s} = {v:.4f}" if isinstance(v, float) else f"    {k:>24s} = {v}")
    print(f"[bandit_plots] 三张诊断图 -> {out_dir.resolve()}")
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-dir", required=True)
    a = p.parse_args()
    plot_all(Path(a.checkpoint_dir))
