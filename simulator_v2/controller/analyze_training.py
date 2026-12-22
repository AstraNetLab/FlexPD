"""训练日志分析与曲线绘制。

用法（在仓库根目录 E:\\FILES\\SDN\\MyProject 或 linux 的 /workspace/llm-stack 下）：

    python simulator/controller/analyze_training.py
    python simulator/controller/analyze_training.py --csv train_log.csv --out training_curves.png
    python -m simulator.controller.analyze_training

做两件事：
1. 打印收敛分析：平台期、最优 episode、eval_reward 与 all_slo 的一致性、耗时；
2. 画 training_curves.png：每条曲线同时给出原始值（细线/散点）和平滑值（EMA 粗线 + 滑窗均值虚线）。

不依赖 torch；没有 matplotlib 时只打印分析、不画图。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# 旧配置（qps=200, limit=1000, TTFT 3000ms / TPOT 20ms）下的基线。
# TTFT SLO 现已统一由 controller/slo_config.py 配置（当前 6s），
# 换 SLO 后需用 compare_learned.py 在同一配置下重新生成并覆盖这里的常量。
BASELINES = {
    "pso_slo": 0.608,
    "least_load": 0.441,
    "round_robin": 0.413,
}

ALIASES = ("#2c7fb8", "#27ae60", "#c0392b", "#8e44ad")


def _to_float(value: Optional[str]) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def resolve_log_path(explicit: Optional[Path]) -> Path:
    """显式指定 > 当前目录 > 仓库根目录 > simulator/ 目录。"""
    if explicit:
        return Path(explicit)
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "train_log.csv",
        here.parents[2] / "train_log.csv",
        here.parents[1] / "train_log.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def load_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if not raw.get("episode"):
                continue
            rows.append({
                "episode": int(raw["episode"]),
                "step": int(_to_float(raw.get("step")) or 0),
                "epsilon": _to_float(raw.get("epsilon")),
                "loss": _to_float(raw.get("loss")),
                "mean_reward": _to_float(raw.get("mean_reward")),
                "eval_reward": _to_float(raw.get("eval_reward")),
                "eval_reward_low": _to_float(raw.get("eval_reward_low")),
                "eval_all_slo": _to_float(raw.get("eval_all_slo")),
                "eval_all_slo_low": _to_float(raw.get("eval_all_slo_low")),
                "eval_goodput": _to_float(raw.get("eval_goodput")),
                "episode_sec": _to_float(raw.get("episode_sec")),
            })
    if not rows:
        raise SystemExit(f"日志为空或格式不符: {csv_path}")
    return rows


def episode_series(rows: List[Dict[str, float]]) -> Dict[str, List[float]]:
    """每个 episode 只保留最后一行（step 行在前、episode 汇总行在后）。"""
    by_episode: Dict[int, Dict[str, float]] = {}
    for row in rows:
        by_episode[row["episode"]] = row
    ordered = [by_episode[ep] for ep in sorted(by_episode)]
    return {
        "episodes": [r["episode"] for r in ordered],
        "loss": [r["loss"] for r in ordered],
        "mean_reward": [r["mean_reward"] for r in ordered],
        "eval_reward": [r["eval_reward"] for r in ordered],
        "eval_all_slo": [r["eval_all_slo"] for r in ordered],
        "eval_all_slo_low": [r["eval_all_slo_low"] for r in ordered],
        "eval_reward_low": [r["eval_reward_low"] for r in ordered],
        "episode_sec": [r["episode_sec"] for r in ordered],
    }


def ema(values: List[float], alpha: float) -> List[float]:
    out: List[float] = []
    state = None
    for value in values:
        if np.isnan(value):
            out.append(np.nan)
            continue
        state = value if state is None else alpha * value + (1.0 - alpha) * state
        out.append(state)
    return out


def rolling_mean(values: List[float], window: int) -> List[float]:
    out: List[float] = []
    for i in range(len(values)):
        chunk = [v for v in values[max(0, i - window + 1): i + 1] if not np.isnan(v)]
        out.append(float(np.mean(chunk)) if chunk else np.nan)
    return out


def _finite(xs: List[float], ys: List[float]):
    px, py = [], []
    for a, b in zip(xs, ys):
        if not (np.isnan(a) or np.isnan(b)):
            px.append(a)
            py.append(b)
    return px, py


def _corr(xs: List[float], ys: List[float]) -> Optional[float]:
    px, py = _finite(xs, ys)
    if len(px) < 2:
        return None
    ax, ay = np.array(px), np.array(py)
    if ax.std() == 0 or ay.std() == 0:
        return None
    return float(np.corrcoef(ax, ay)[0, 1])


def _mean_head(values: List[float], frac: float = 0.1) -> float:
    xs = [v for v in values if not np.isnan(v)]
    if not xs:
        return float("nan")
    k = max(1, int(len(xs) * frac))
    return float(np.mean(xs[:k]))


def _mean_tail(values: List[float], frac: float = 0.1) -> float:
    xs = [v for v in values if not np.isnan(v)]
    if not xs:
        return float("nan")
    k = max(1, int(len(xs) * frac))
    return float(np.mean(xs[-k:]))


def analyze(series: Dict[str, List[float]], alpha: float) -> Dict[str, object]:
    eps = series["episodes"]
    slo = series["eval_all_slo"]
    eval_r = series["eval_reward"]

    eval_pairs = [(e, s, r) for e, s, r in zip(eps, slo, eval_r) if not np.isnan(s)]
    eval_episodes = [p[0] for p in eval_pairs]
    slo_vals = [p[1] for p in eval_pairs]
    reward_vals = [p[2] for p in eval_pairs]

    low_pairs = [
        (e, v, r)
        for e, v, r in zip(eps, series["eval_all_slo_low"], series["eval_reward_low"])
        if not np.isnan(v)
    ]

    result: Dict[str, object] = {
        "n_episodes": len(eps),
        "n_eval": len(eval_pairs),
        "eval_episodes": eval_episodes,
        "slo": slo_vals,
        "reward": reward_vals,
        "low_episodes": [p[0] for p in low_pairs],
        "low": [p[1] for p in low_pairs],
        "low_reward": [p[2] for p in low_pairs],
        "corr": _corr(reward_vals, slo_vals),
        "train_reward_first": _mean_head(series["mean_reward"], 0.1),
        "train_reward_last": _mean_tail(series["mean_reward"], 0.1),
    }

    if slo_vals:
        best_idx = int(np.argmax(slo_vals))
        result["best_slo"] = slo_vals[best_idx]
        result["best_slo_ep"] = eval_episodes[best_idx]
        result["last_slo"] = slo_vals[-1]
        smooth = [v for v in ema(slo_vals, alpha) if not np.isnan(v)]
        result["smooth_slo"] = smooth
        tail = smooth[-max(3, len(smooth) // 3):] if smooth else []
        result["plateau_span"] = float(max(tail) - min(tail)) if tail else float("nan")
        result["plateau_delta"] = float(tail[-1] - tail[0]) if len(tail) >= 2 else float("nan")
        result["plateau_from_ep"] = eval_episodes[-len(tail)] if tail else None
        result["ema_last"] = float(smooth[-1]) if smooth else float("nan")

        if reward_vals and not all(np.isnan(v) for v in reward_vals):
            r_best = int(np.nanargmax(reward_vals))
            result["best_reward"] = reward_vals[r_best]
            result["best_reward_ep"] = eval_episodes[r_best]

    losses = [v for v in series["loss"] if not np.isnan(v)]
    if losses:
        result["loss_min"] = float(np.min(losses))
        result["loss_last"] = float(np.mean(losses[-max(1, len(losses) // 10):]))
    secs = [v for v in series["episode_sec"] if not np.isnan(v)]
    if secs:
        result["sec_mean"] = float(np.mean(secs))
        result["sec_total"] = float(np.sum(secs))
    return result


def report(info: Dict[str, object], log_path: Path) -> None:
    print(f"log     : {log_path.resolve()}")
    print(f"episodes: {info['n_episodes']}（有评估的点 {info['n_eval']} 个）")
    if "sec_mean" in info:
        print(f"耗时    : 平均 {info['sec_mean']:.1f}s/episode，总计 {info['sec_total'] / 60:.1f} 分钟")
    if "loss_min" in info:
        print(f"loss    : 最小 {info['loss_min']:.4f}，末段均值 {info['loss_last']:.4f}（低不等于学好，仅作拟合程度参考）")
    print(f"训练奖励: 前 10% 均值 {info['train_reward_first']:+.3f} → 末 10% 均值 {info['train_reward_last']:+.3f}"
          "（训练 qps 每轮不同，跨 episode 不可比，只看有无毛刺）")

    if info["n_eval"]:
        print(f"\n贪心评估奖励 eval_reward: 末值 {info['reward'][-1]:+.3f}，最优 {info.get('best_reward', float('nan')):+.3f}"
              f"（ep {info.get('best_reward_ep')}）")
        if info.get("low_reward") and not np.isnan(info["low_reward"][-1]):
            print(f"贪心评估奖励 @低负载    : 末值 {info['low_reward'][-1]:+.3f}，"
                  f"最优 {max(info['low_reward']):+.3f}")
        print(f"贪心评估达标 all_slo   : 末值 {info['last_slo']:.4f}，最优 {info['best_slo']:.4f}"
              f"（ep {info['best_slo_ep']}）")

        if info.get("low"):
            low_vals = info["low"]
            gap = low_vals[-1] - info["last_slo"]
            print(f"泛化    : qps=100 的 all_slo 末值 {low_vals[-1]:.4f}，最优 {max(low_vals):.4f}，"
                  f"与主工作点差 {gap:+.4f}")

        corr = info["corr"]
        if corr is None:
            print("相关性  : 样本不足，无法判断奖励与 all_slo 是否同向")
        else:
            verdict = "同向" if corr >= 0.5 else ("弱相关" if corr >= 0.2 else "不同向")
            print(f"相关性  : corr(eval_reward, all_slo) = {corr:+.2f} → {verdict}")

        span = info["plateau_span"]
        delta = info.get("plateau_delta", float("nan"))
        if not np.isnan(span):
            if span <= 0.05:
                if not np.isnan(delta) and delta < -0.03:
                    print(f"平台期  : 从 ep {info['plateau_from_ep']} 起已进入平台，但 EMA 下降 {delta:+.3f}"
                          "（典型信号：奖励与 all_slo 脱节或过拟合）")
                elif not np.isnan(delta) and delta > 0.03:
                    print(f"平台期  : 从 ep {info['plateau_from_ep']} 起波动 {span:.3f}，仍在小幅上升 {delta:+.3f}")
                else:
                    print(f"平台期  : 从 ep {info['plateau_from_ep']} 起 all_slo 的 EMA 波动仅 {span:.3f}，已稳定收敛")
            elif span <= 0.10:
                print(f"平台期  : 从 ep {info['plateau_from_ep']} 起 EMA 波动 {span:.3f}，接近收敛")
            else:
                print(f"平台期  : 从 ep {info['plateau_from_ep']} 起 EMA 波动 {span:.3f}，仍在明显波动")

        cur = info.get("ema_last", info["last_slo"])
        print(f"\n与基线对比（同一 qps=200 / limit=1000 / SLO 3000-20ms 设置）：")
        print(f"  learned   末段 EMA all_slo={cur:.3f}，历史最优 {info['best_slo']:.4f}（ep {info['best_slo_ep']}）")
        for name, value in sorted(BASELINES.items(), key=lambda kv: -kv[1]):
            gap = cur - value
            print(f"  {name:<14} all_slo={value:.3f}   learned(EMA) 差值 {gap:+.4f}")
        if cur >= BASELINES["pso_slo"]:
            print("  → 已超过 pso_slo 基线")
        else:
            print("  → 仍未超过 pso_slo 基线（按末段 EMA 判定，不按历史最优点）")


def plot(series: Dict[str, List[float]], info: Dict[str, object], out_path: Path,
         alpha: float, window: int) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise RuntimeError("绘图需要 matplotlib，请先执行: pip install matplotlib")

    eps = series["episodes"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), dpi=140)

    def draw(ax, xs, ys, color, label, marker=None, markersize=4):
        ax.plot(xs, ys, linestyle="none" if marker else "-", marker=marker,
                markersize=markersize, color=color, alpha=0.35, label=f"{label} raw")
        ax.plot(xs, ema(ys, alpha), color=color, linewidth=2.0, label=f"{label} EMA({alpha:g})")
        ax.plot(xs, rolling_mean(ys, window), color=color, linewidth=1.2,
                linestyle="--", alpha=0.85, label=f"{label} mean({window})")

    ax = axes[0][0]
    draw(ax, eps, series["mean_reward"], ALIASES[0], "train reward")
    ax.set_title("Training reward (behavior policy, with epsilon)")
    ax.set_xlabel("episode")
    ax.set_ylabel("reward [-2, 1]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0][1]
    eval_eps = info["eval_episodes"]
    if eval_eps:
        draw(ax, eval_eps, info["reward"], ALIASES[3], "eval reward @main", marker="o", markersize=4)
        if info.get("low_reward"):
            draw(ax, info["low_episodes"], info["low_reward"], ALIASES[0],
                 "eval reward @low", marker="s", markersize=4)
        ax.set_title("Greedy evaluation reward")
        ax.set_xlabel("episode")
        ax.set_ylabel("reward [-2, 1]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "no evaluation points", ha="center", va="center")
        ax.set_axis_off()

    ax = axes[1][0]
    if eval_eps:
        draw(ax, eval_eps, info["slo"], ALIASES[1], "all_slo@main", marker="o", markersize=4)
        if info.get("low_episodes"):
            draw(ax, info["low_episodes"], info["low"], ALIASES[0], "all_slo@low",
                 marker="s", markersize=4)
        for name, value in BASELINES.items():
            ax.axhline(value, linestyle=":", linewidth=1.0, alpha=0.7)
            ax.text(eval_eps[0], value, f"{name} ", va="bottom", ha="left", fontsize=7, alpha=0.8)
        ax.scatter([info["best_slo_ep"]], [info["best_slo"]], marker="*", s=140,
                   color="#f39c12", zorder=5, label=f"best {info['best_slo']:.3f}")
        ax.set_title("Greedy evaluation all_slo vs baselines")
        ax.set_xlabel("episode")
        ax.set_ylabel("all_slo")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "no evaluation points", ha="center", va="center")
        ax.set_axis_off()

    ax = axes[1][1]
    draw(ax, eps, series["loss"], ALIASES[2], "loss")
    finite_loss = [v for v in series["loss"] if not np.isnan(v)]
    if finite_loss:
        # 首个 episode 的 loss 常因 buffer 未满而异常大，用 95 分位裁剪 y 轴便于观察收敛细节
        ax.set_ylim(0.0, max(np.percentile(finite_loss, 95) * 1.3, 1e-3))
    ax.set_title("Bandit regression loss (on normalized reward)")
    ax.set_xlabel("episode")
    ax.set_ylabel("smooth L1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Pairwise Scorer training curves", fontsize=13)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="训练日志分析与曲线绘制")
    parser.add_argument("--csv", type=Path, default=None, help="训练日志路径，默认自动查找 train_log.csv")
    parser.add_argument("--out", type=Path, default=Path("training_curves.png"))
    parser.add_argument("--ema", type=float, default=0.15, help="EMA 平滑系数，越小越平滑")
    parser.add_argument("--window", type=int, default=10, help="滑窗平均的窗口（以评估点计）")
    args = parser.parse_args()

    log_path = resolve_log_path(args.csv)
    if not log_path.exists():
        raise SystemExit(f"找不到训练日志: {log_path}\n请用 --csv 指定路径")

    series = episode_series(load_rows(log_path))
    info = analyze(series, args.ema)
    report(info, log_path)

    try:
        saved = plot(series, info, args.out, args.ema, args.window)
        print(f"\n曲线已保存 -> {saved.resolve()}")
    except RuntimeError as exc:
        print(f"\n{exc}（分析结果不受影响）")


if __name__ == "__main__":
    main()
