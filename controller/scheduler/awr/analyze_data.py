"""数据集分析脚本。

分析当前采集数据集的：
  1. 奖励构成：reward 各分量（r_ttft/r_tpot/r_token）的分布、SLO 达标率
  2. 等效吞吐：token / E2E 时间的分布，用来定 throughput 上界
  3. 模型输入构成：global_state 12 维、terms 7 维的分布
  4. terms 区分度：同一状态下不同候选之间的差异，反映该维度对决策的贡献
  5. 分组统计：按采集器、按 QPS 分别看奖励分布

输出：
  - 控制台详细统计
  - 图片保存到 logs/awr/analysis/

用法（项目根目录下运行，无需命令行参数）：
    py -3.12 -m controller.scheduler.awr.analyze_data
    python3 -m controller.scheduler.awr.analyze_data
"""
import glob
import logging
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 添加项目根到 path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================================
# =========================== 配置区（改这里）================================
# ============================================================================

DATA_PATH = "/workspace/llm-stack/FlexPD/entrypoints/data/merge/collected.pkl"
"""要分析的数据集路径。支持三种形式：
    1. 基础路径：自动展开同目录下 collected_0000.pkl...
    2. 目录：加载所有 *.pkl
    3. 具体文件：只分析这一个文件
"""

OUTPUT_DIR = "logs/awr/analysis"
"""输出目录。图片保存到这里。"""

SAMPLE_LIMIT = 100000
"""分析样本数上限。0 表示不限制。"""

ENABLE_PLOTS = True
"""是否绘制分析图。需要 matplotlib。"""

# ----------------------------------------------------------------------------
# 当前奖励设计（用于分析 reward 各分量）
# ----------------------------------------------------------------------------
CURRENT_TTFT_SLO = 6.0
"""当前使用的 TTFT SLO 阈值（秒）。"""

CURRENT_TPOT_SLO_MS = 20.0
"""当前使用的 TPOT SLO 阈值（毫秒）。"""

# ----------------------------------------------------------------------------
# 新奖励公式的参数（用于估算 throughput 上界）
# ----------------------------------------------------------------------------
TTFT_SCALE = 4.0
"""TTFT 软衰减尺度（秒）。r_ttft = exp(-ttft / TTFT_SCALE)。"""

TTFT_PENALTY_THRESHOLD = 6.0
"""TTFT 惩罚起始点。超过此值开始扣分。"""

TTFT_PENALTY_COEF = 0.3
"""TTFT 惩罚系数。"""

TPOT_SCALE_MS = 15.0
"""TPOT 软衰减尺度（毫秒）。r_tpot = exp(-tpot / TPOT_SCALE_MS)。"""

TPOT_PENALTY_THRESHOLD = 20.0
"""TPOT 惩罚起始点。"""

TPOT_PENALTY_COEF = 0.2
"""TPOT 惩罚系数。"""

# ----------------------------------------------------------------------------
# 备选 SLO 阈值（用于分析不同严格程度下的达标率）
# ----------------------------------------------------------------------------
SLO_ANALYSIS_THRESHOLDS = [
    (6.0, 20.0),
    (5.0, 15.0),
    (4.0, 12.0),
    (3.0, 10.0),
    (2.0, 5.0),
]
"""多组 SLO 阈值，用于分析不同严格程度下的达标率。"""

# ============================================================================
# ========================= 配置区结束 ========================================
# ============================================================================


# ============================================================================
# 日志与数据加载
# ============================================================================

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()],
    )


def _resolve_data_files(path: str) -> List[str]:
    """把 DATA_PATH 解析成一个或多个分片文件路径。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.pkl"))
        return sorted(files)
    dir_name = os.path.dirname(path) or "."
    base_name = os.path.basename(path)
    stem, ext = os.path.splitext(base_name)
    ext = ext or ".pkl"
    return sorted(glob.glob(os.path.join(dir_name, stem + "_*" + ext)))


def load_records(path: str) -> List[Dict]:
    """加载数据，可选采样。"""
    files = _resolve_data_files(path)
    if not files:
        raise FileNotFoundError(
            "No data file found for DATA_PATH {!r}".format(path)
        )

    records = []
    for fp in files:
        logging.info("Loading shard: %s", fp)
        with open(fp, "rb") as f:
            shard = pickle.load(f)
        records.extend(shard)
    logging.info("Loaded %d shards, %d records in total", len(files), len(records))

    if SAMPLE_LIMIT > 0 and len(records) > SAMPLE_LIMIT:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(records), SAMPLE_LIMIT, replace=False)
        records = [records[i] for i in idx]
        logging.info("Sampled %d records for analysis", len(records))

    return records


# ============================================================================
# 奖励与吞吐计算（新公式）
# ============================================================================

def _compute_r_ttft(ttft: float) -> float:
    """TTFT 软衰减 + 超标惩罚。"""
    r = math.exp(-ttft / TTFT_SCALE)
    if ttft > TTFT_PENALTY_THRESHOLD:
        r -= TTFT_PENALTY_COEF * (ttft / TTFT_PENALTY_THRESHOLD - 1.0)
    return max(r, 0.0)


def _compute_r_tpot(tpot: float) -> float:
    """TPOT 软衰减 + 超标惩罚。"""
    r = math.exp(-tpot / TPOT_SCALE_MS)
    if tpot > TPOT_PENALTY_THRESHOLD:
        r -= TPOT_PENALTY_COEF * (tpot / TPOT_PENALTY_THRESHOLD - 1.0)
    return max(r, 0.0)


def _compute_throughput(
    ttft: float,
    tpot: float,
    in_tok: int,
    out_tok: int,
    ttft_slo: float = CURRENT_TTFT_SLO,
    tpot_slo: float = CURRENT_TPOT_SLO_MS,
) -> float:
    """计算单请求的等效吞吐（tokens/s）。

    - 若 SLO 不达标，直接返回 0.0
    - E2E 时间 = TTFT + TPOT(ms) * output_tokens / 1000
    """
    if ttft > ttft_slo or tpot > tpot_slo:
        return 0.0
    tokens = float(in_tok + out_tok)
    e2e_s = ttft + tpot * float(out_tok) / 1000.0
    return tokens / max(e2e_s, 1e-3)


def _extract_reward_components(rec: Dict):
    """从一条记录计算各分量（新公式）。

    Returns:
        dict 包含：
          - r_ttft, r_tpot, throughput
          - ttft, tpot, in_tok, out_tok
          - slo_pass（是否同时满足 TTFT 和 TPOT SLO）
    """
    ttft = rec.get("ttft")
    tpot = rec.get("tpot")
    in_tok = rec.get("input_tokens", 0) or 0
    out_tok = rec.get("output_tokens", 0) or 0

    if ttft is None or tpot is None:
        return {
            "r_ttft": 0.0, "r_tpot": 0.0, "throughput": 0.0,
            "ttft": None, "tpot": None, "in_tok": in_tok, "out_tok": out_tok,
            "slo_pass": False,
        }

    r_ttft = _compute_r_ttft(ttft)
    r_tpot = _compute_r_tpot(tpot)
    tp = _compute_throughput(ttft, tpot, in_tok, out_tok)
    slo_pass = (ttft <= CURRENT_TTFT_SLO) and (tpot <= CURRENT_TPOT_SLO_MS)

    return {
        "r_ttft": r_ttft,
        "r_tpot": r_tpot,
        "throughput": tp,
        "ttft": ttft,
        "tpot": tpot,
        "in_tok": in_tok,
        "out_tok": out_tok,
        "slo_pass": slo_pass,
    }


# ============================================================================
# 奖励构成分析
# ============================================================================

def analyze_rewards(records: List[Dict]):
    """分析奖励构成（新公式）。"""
    logging.info("")
    logging.info("=" * 70)
    logging.info("Reward Analysis (NEW formula)")
    logging.info("=" * 70)

    r_ttfts, r_tpots, throughputs = [], [], []
    ttfts, tpots = [], []
    in_toks, out_toks = [], []
    fail_count = 0
    slo_pass_count = 0

    for rec in records:
        c = _extract_reward_components(rec)
        if c["ttft"] is None:
            fail_count += 1
            continue
        r_ttfts.append(c["r_ttft"])
        r_tpots.append(c["r_tpot"])
        throughputs.append(c["throughput"])
        ttfts.append(c["ttft"])
        tpots.append(c["tpot"])
        in_toks.append(c["in_tok"])
        out_toks.append(c["out_tok"])
        if c["slo_pass"]:
            slo_pass_count += 1

    n = len(r_ttfts)
    logging.info("Total records: %d (failed: %d, valid: %d)",
                 len(records), fail_count, n)
    if n == 0:
        logging.warning("No valid records")
        return

    r_ttfts = np.array(r_ttfts)
    r_tpots = np.array(r_tpots)
    throughputs = np.array(throughputs)
    ttfts = np.array(ttfts)
    tpots = np.array(tpots)
    in_toks = np.array(in_toks)
    out_toks = np.array(out_toks)

    # ---- 分量统计 ----
    logging.info("")
    logging.info("-- Reward components (NEW formula) --")
    logging.info("  r_ttft     : mean=%.4f std=%.4f min=%.4f max=%.4f",
                 r_ttfts.mean(), r_ttfts.std(), r_ttfts.min(), r_ttfts.max())
    logging.info("  r_tpot     : mean=%.4f std=%.4f min=%.4f max=%.4f",
                 r_tpots.mean(), r_tpots.std(), r_tpots.min(), r_tpots.max())
    logging.info("  throughput : mean=%.4f std=%.4f min=%.4f max=%.4f",
                 throughputs.mean(), throughputs.std(),
                 throughputs.min(), throughputs.max())
    logging.info("  SLO pass rate (both): %.1f%%", slo_pass_count / n * 100)

    # ---- throughput 分布（关键：用来定上界）----
    logging.info("")
    logging.info("-- Throughput distribution (KEY for setting upper bound) --")
    logging.info("  Only counts samples where both SLO pass.")
    nonzero_tp = throughputs[throughputs > 0]
    if len(nonzero_tp) > 0:
        logging.info("  Nonzero samples: %d (%.1f%%)",
                     len(nonzero_tp), len(nonzero_tp) / n * 100)
        for p in [10, 25, 50, 75, 90, 95, 99]:
            logging.info("  P%-2d = %10.2f tokens/s", p,
                         float(np.percentile(nonzero_tp, p)))
        logging.info("  Max  = %10.2f tokens/s", float(nonzero_tp.max()))
        logging.info("")
        logging.info("  >>> Suggested THROUGHPUT_UPPER_BOUND:")
        logging.info("      P90 = %.2f  (推荐，90%% 样本落在这个值以内)",
                     float(np.percentile(nonzero_tp, 90)))
        logging.info("      P95 = %.2f  (更宽松，只有 5%% 样本被截断)",
                     float(np.percentile(nonzero_tp, 95)))
        logging.info("      P75 = %.2f  (更严格，25%% 样本被截断到 1.0)",
                     float(np.percentile(nonzero_tp, 75)))
    else:
        logging.warning("  All throughput are zero! Check SLO thresholds.")

    # ---- 原始 ttft/tpot ----
    logging.info("")
    logging.info("-- Raw ttft / tpot --")
    logging.info("  ttft(s) : mean=%.4f p50=%.4f p90=%.4f p99=%.4f",
                 ttfts.mean(), np.percentile(ttfts, 50),
                 np.percentile(ttfts, 90), np.percentile(ttfts, 99))
    logging.info("  tpot(ms): mean=%.4f p50=%.4f p90=%.4f p99=%.4f",
                 tpots.mean(), np.percentile(tpots, 50),
                 np.percentile(tpots, 90), np.percentile(tpots, 99))

    # ---- token 数 ----
    logging.info("")
    logging.info("-- Token count --")
    logging.info("  input  : mean=%.1f p50=%.1f p90=%.1f p99=%.1f",
                 in_toks.mean(), np.percentile(in_toks, 50),
                 np.percentile(in_toks, 90), np.percentile(in_toks, 99))
    logging.info("  output : mean=%.1f p50=%.1f p90=%.1f p99=%.1f",
                 out_toks.mean(), np.percentile(out_toks, 50),
                 np.percentile(out_toks, 90), np.percentile(out_toks, 99))
    logging.info("  total  : mean=%.1f p50=%.1f p90=%.1f p99=%.1f",
                 (in_toks + out_toks).mean(),
                 np.percentile(in_toks + out_toks, 50),
                 np.percentile(in_toks + out_toks, 90),
                 np.percentile(in_toks + out_toks, 99))

    # ---- 不同 SLO 严格程度下的达标率 ----
    logging.info("")
    logging.info("-- SLO threshold sweep --")
    logging.info("  %-10s %-14s %-12s %-12s %-12s",
                 "TTFT_SLO", "TPOT_SLO(ms)", "ttft_pass%", "tpot_pass%", "both%")
    for (t_slo, p_slo) in SLO_ANALYSIS_THRESHOLDS:
        r_ttft = (ttfts <= t_slo).mean() * 100
        r_tpot = (tpots <= p_slo).mean() * 100
        r_both = ((ttfts <= t_slo) & (tpots <= p_slo)).mean() * 100
        logging.info("  %-10.1f %-14.1f %-12.1f %-12.1f %-12.1f",
                     t_slo, p_slo, r_ttft, r_tpot, r_both)

    # ---- 用当前 SLO 时的等效吞吐分布（无论 SLO 是否达标的全体）----
    logging.info("")
    logging.info("-- Throughput for all samples (SLO filtered) --")
    logging.info("  Samples with throughput > 0: %d / %d (%.1f%%)",
                 int((throughputs > 0).sum()), n,
                 (throughputs > 0).mean() * 100)


def analyze_by_group(records: List[Dict]):
    """按采集器、QPS 分组统计。"""
    logging.info("")
    logging.info("=" * 70)
    logging.info("Group Analysis")
    logging.info("=" * 70)

    by_collector = defaultdict(list)
    by_qps = defaultdict(list)

    for rec in records:
        c = _extract_reward_components(rec)
        if c["ttft"] is None:
            continue
        tp = c["throughput"]
        collector = rec.get("collector_name", "unknown")
        by_collector[collector].append(tp)

        qps = None
        cm = rec.get("client_meta")
        if isinstance(cm, dict):
            qps = cm.get("current_qps")
        if qps is not None:
            by_qps[qps].append(tp)

    logging.info("")
    logging.info("-- Throughput by collector (only SLO-passing samples) --")
    logging.info("  %-25s %8s %10s %10s %10s",
                 "collector", "n>0", "mean", "p50", "p90")
    for name in sorted(by_collector.keys()):
        arr = np.array([x for x in by_collector[name] if x > 0])
        if len(arr) == 0:
            logging.info("  %-25s %8d %10s %10s %10s",
                         name, 0, "-", "-", "-")
            continue
        logging.info("  %-25s %8d %10.2f %10.2f %10.2f",
                     name, len(arr), arr.mean(),
                     np.percentile(arr, 50), np.percentile(arr, 90))

    logging.info("")
    logging.info("-- Throughput by QPS (only SLO-passing samples) --")
    logging.info("  %-8s %8s %10s %10s %10s",
                 "qps", "n>0", "mean", "p50", "p90")
    for qps in sorted(by_qps.keys()):
        arr = np.array([x for x in by_qps[qps] if x > 0])
        if len(arr) == 0:
            logging.info("  %-8.1f %8d %10s %10s %10s",
                         qps, 0, "-", "-", "-")
            continue
        logging.info("  %-8.1f %8d %10.2f %10.2f %10.2f",
                     qps, len(arr), arr.mean(),
                     np.percentile(arr, 50), np.percentile(arr, 90))


# ============================================================================
# 模型输入分析（与之前相同）
# ============================================================================

def analyze_global_state(records: List[Dict]):
    """分析 global_state 12 维的分布。"""
    logging.info("")
    logging.info("=" * 70)
    logging.info("Global State Analysis (12 dims)")
    logging.info("=" * 70)

    names = [
        "input_rank", "output_rank", "region_rank",
        "p_load_mean", "p_load_max", "p_nic_mean",
        "d_load_mean", "d_load_max", "d_nic_mean",
        "alpha_p_mean", "alpha_d_mean", "alpha_n_mean",
    ]

    stats = [[] for _ in range(12)]
    for rec in records:
        gs = rec.get("features", {}).get("global_state")
        if gs is None:
            continue
        gs = np.asarray(gs).flatten()
        if len(gs) < 12:
            continue
        for i in range(12):
            stats[i].append(float(gs[i]))

    logging.info("")
    logging.info("  %-15s %8s %8s %8s %8s %8s %8s",
                 "dim", "mean", "std", "p10", "p50", "p90", "nonzero%")
    for i in range(12):
        arr = np.array(stats[i])
        if len(arr) == 0:
            continue
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        nz = (np.abs(arr) > 1e-9).mean() * 100
        logging.info("  %-15s %8.4f %8.4f %8.4f %8.4f %8.4f %7.1f%%",
                     names[i], arr.mean(), arr.std(), p10, p50, p90, nz)


def analyze_terms(records: List[Dict]):
    """分析 terms 7 维的分布、区分度、被选中动作的取值。"""
    logging.info("")
    logging.info("=" * 70)
    logging.info("Terms Analysis (7 dims per candidate)")
    logging.info("=" * 70)

    names = [
        "alpha_p*p_match", "alpha_d*d_match", "alpha_n*n_match",
        "p_balance", "d_balance", "n_lat", "n_bw",
    ]

    per_dim_values = [[] for _ in range(7)]
    per_dim_disc = [[] for _ in range(7)]
    selected_terms = [[] for _ in range(7)]

    for rec in records:
        feat = rec.get("features", {})
        terms = feat.get("terms")
        mask = feat.get("mask")
        shape = feat.get("shape")
        action = rec.get("action", {})
        if terms is None or mask is None or shape is None:
            continue

        terms = np.asarray(terms)
        mask = np.asarray(mask).astype(bool)
        if terms.ndim != 2 or terms.shape[1] != 7:
            continue

        M, N = shape
        valid_terms = terms[mask]
        if len(valid_terms) == 0:
            continue

        for i in range(7):
            per_dim_values[i].extend(valid_terms[:, i].tolist())
            if len(valid_terms) > 1:
                disc = float(valid_terms[:, i].max() - valid_terms[:, i].min())
                per_dim_disc[i].append(disc)

        i_idx = action.get("i")
        j_idx = action.get("j")
        if i_idx is not None and j_idx is not None:
            k = i_idx * N + j_idx
            if 0 <= k < len(terms):
                for i in range(7):
                    selected_terms[i].append(float(terms[k, i]))

    logging.info("")
    logging.info("-- Per-dim value distribution (all valid candidates) --")
    logging.info("  %-18s %8s %8s %8s %8s %8s %14s",
                 "dim", "mean", "std", "p10", "p50", "p90", "min-max")
    for i in range(7):
        arr = np.array(per_dim_values[i])
        if len(arr) == 0:
            continue
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        logging.info("  %-18s %8.4f %8.4f %8.4f %8.4f %8.4f  %.3f-%.3f",
                     names[i], arr.mean(), arr.std(),
                     p10, p50, p90, arr.min(), arr.max())

    logging.info("")
    logging.info("-- Intra-state discrimination (max-min across candidates) --")
    logging.info("   Higher value = stronger signal for candidate selection.")
    logging.info("  %-18s %8s %8s %8s %8s",
                 "dim", "mean", "p10", "p50", "p90")
    for i in range(7):
        arr = np.array(per_dim_disc[i])
        if len(arr) == 0:
            continue
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        logging.info("  %-18s %8.4f %8.4f %8.4f %8.4f",
                     names[i], arr.mean(), p10, p50, p90)

    logging.info("")
    logging.info("-- Selected action's term value distribution --")
    logging.info("  %-18s %8s %8s %8s %8s",
                 "dim", "mean", "p10", "p50", "p90")
    for i in range(7):
        arr = np.array(selected_terms[i])
        if len(arr) == 0:
            continue
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        logging.info("  %-18s %8.4f %8.4f %8.4f %8.4f",
                     names[i], arr.mean(), p10, p50, p90)


# ============================================================================
# 绘图
# ============================================================================

def draw_plots(records: List[Dict], output_dir: str):
    """绘制分析图。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning(
            "matplotlib not installed, skipping plots. "
            "Install: pip install matplotlib"
        )
        return

    os.makedirs(output_dir, exist_ok=True)

    # ---- 收集数据 ----
    throughputs = []
    r_ttfts, r_tpots = [], []
    ttfts, tpots = [], []
    collectors, qps_list = [], []

    for rec in records:
        c = _extract_reward_components(rec)
        if c["ttft"] is None:
            continue
        throughputs.append(c["throughput"])
        r_ttfts.append(c["r_ttft"])
        r_tpots.append(c["r_tpot"])
        ttfts.append(c["ttft"])
        tpots.append(c["tpot"])
        collectors.append(rec.get("collector_name", "unknown"))
        cm = rec.get("client_meta")
        qps_list.append(cm.get("current_qps") if isinstance(cm, dict) else None)

    throughputs = np.array(throughputs)
    ttfts = np.array(ttfts)
    tpots = np.array(tpots)
    r_ttfts = np.array(r_ttfts)
    r_tpots = np.array(r_tpots)

    if len(throughputs) == 0:
        logging.warning("No data for plots")
        return

    # ---- 图 1: throughput 直方图 ----
    nonzero_tp = throughputs[throughputs > 0]
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(nonzero_tp) > 0:
        ax.hist(nonzero_tp, bins=50, color='steelblue', edgecolor='black')
        for p, c in [(50, 'red'), (90, 'orange'), (95, 'green')]:
            v = np.percentile(nonzero_tp, p)
            ax.axvline(v, color=c, linestyle='--',
                       label='P{}={:.1f}'.format(p, v))
    ax.set_xlabel("Throughput (tokens/s)")
    ax.set_ylabel("Count")
    ax.set_title("Per-request Throughput (SLO-passing only)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "throughput_hist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 2: ttft vs tpot 散点图 ----
    n = len(ttfts)
    sample_n = min(n, 5000)
    idx = np.random.RandomState(42).choice(n, sample_n, replace=False)
    colors = np.where(
        (ttfts[idx] <= CURRENT_TTFT_SLO) & (tpots[idx] <= CURRENT_TPOT_SLO_MS),
        'green', 'red'
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(ttfts[idx], tpots[idx], c=colors, alpha=0.3, s=5)
    ax.axvline(CURRENT_TTFT_SLO, color='blue', linestyle='--',
               label='TTFT SLO={}s'.format(CURRENT_TTFT_SLO))
    ax.axhline(CURRENT_TPOT_SLO_MS, color='orange', linestyle='--',
               label='TPOT SLO={}ms'.format(CURRENT_TPOT_SLO_MS))
    ax.set_xlabel("TTFT (s)")
    ax.set_ylabel("TPOT (ms)")
    ax.set_title("TTFT vs TPOT (green=both pass SLO)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "ttft_tpot_scatter.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 3: r_ttft / r_tpot / throughput 三个分量 ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].hist(r_ttfts, bins=50, color='blue', edgecolor='black')
    axes[0].set_title("r_ttft (mean={:.3f})".format(r_ttfts.mean()))
    axes[0].set_xlabel("Value")
    axes[1].hist(r_tpots, bins=50, color='orange', edgecolor='black')
    axes[1].set_title("r_tpot (mean={:.3f})".format(r_tpots.mean()))
    axes[1].set_xlabel("Value")
    if len(nonzero_tp) > 0:
        axes[2].hist(nonzero_tp, bins=50, color='green', edgecolor='black')
    axes[2].set_title("Throughput (mean={:.1f})".format(
        nonzero_tp.mean() if len(nonzero_tp) > 0 else 0))
    axes[2].set_xlabel("tokens/s")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "reward_components.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 4: 按采集器的 throughput 箱线图 ----
    by_collector = defaultdict(list)
    for c, t in zip(collectors, throughputs):
        if t > 0:
            by_collector[c].append(t)
    if by_collector:
        names = sorted(by_collector.keys())
        data = [by_collector[n] for n in names]
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.boxplot(data)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel("Throughput (tokens/s)")
        ax.set_title("Throughput by Collector (SLO-passing only)")
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(output_dir, "throughput_by_collector.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---- 图 5: 按 QPS 的 throughput 箱线图 ----
    by_qps = defaultdict(list)
    for q, t in zip(qps_list, throughputs):
        if q is not None and t > 0:
            by_qps[q].append(t)
    if by_qps:
        qs = sorted(by_qps.keys())
        data = [by_qps[q] for q in qs]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.boxplot(data)
        ax.set_xticklabels([str(q) for q in qs])
        ax.set_xlabel("QPS")
        ax.set_ylabel("Throughput (tokens/s)")
        ax.set_title("Throughput by QPS")
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(output_dir, "throughput_by_qps.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---- 图 6: terms 区分度 ----
    per_dim_disc = [[] for _ in range(7)]
    for rec in records:
        feat = rec.get("features", {})
        terms = feat.get("terms")
        mask = feat.get("mask")
        if terms is None or mask is None:
            continue
        terms = np.asarray(terms)
        mask = np.asarray(mask).astype(bool)
        if terms.ndim != 2 or terms.shape[1] != 7:
            continue
        valid = terms[mask]
        if len(valid) <= 1:
            continue
        for i in range(7):
            per_dim_disc[i].append(float(valid[:, i].max() - valid[:, i].min()))

    term_names = [
        "alpha_p*p_match", "alpha_d*d_match", "alpha_n*n_match",
        "p_balance", "d_balance", "n_lat", "n_bw",
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    data = [np.array(per_dim_disc[i]) for i in range(7)]
    ax.boxplot(data)
    ax.set_xticklabels(term_names, rotation=20, ha="right")
    ax.set_ylabel("max - min (per state)")
    ax.set_title("Terms Discrimination per State")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, "terms_discrimination.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 7: global_state 12 维分布 ----
    gs_data = [[] for _ in range(12)]
    for rec in records:
        gs = rec.get("features", {}).get("global_state")
        if gs is None:
            continue
        gs = np.asarray(gs).flatten()
        if len(gs) < 12:
            continue
        for i in range(12):
            gs_data[i].append(float(gs[i]))

    gs_names = [
        "input_rank", "output_rank", "region_rank",
        "p_load_mean", "p_load_max", "p_nic_mean",
        "d_load_mean", "d_load_max", "d_nic_mean",
        "alpha_p_mean", "alpha_d_mean", "alpha_n_mean",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for i in range(12):
        ax = axes[i // 4][i % 4]
        arr = np.array(gs_data[i])
        if len(arr) > 0:
            ax.hist(arr, bins=40, color='steelblue', edgecolor='black')
            ax.set_title(gs_names[i])
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "global_state_dists.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("")
    logging.info("Plots saved to %s", output_dir)


# ============================================================================
# 设计建议
# ============================================================================

def print_suggestions(records: List[Dict]):
    """基于分析结果打印奖励设计建议。"""
    logging.info("")
    logging.info("=" * 70)
    logging.info("Reward Design Suggestions")
    logging.info("=" * 70)

    throughputs = []
    ttfts, tpots = [], []
    for rec in records:
        c = _extract_reward_components(rec)
        if c["ttft"] is None:
            continue
        throughputs.append(c["throughput"])
        ttfts.append(c["ttft"])
        tpots.append(c["tpot"])

    if not throughputs:
        logging.info("  No valid data, skipping suggestions.")
        return

    throughputs = np.array(throughputs)
    ttfts = np.array(ttfts)
    tpots = np.array(tpots)
    nonzero_tp = throughputs[throughputs > 0]

    # 建议 1: throughput 上界
    logging.info("")
    logging.info("[1] Throughput upper bound (for r_token normalization)")
    if len(nonzero_tp) == 0:
        logging.info("    ISSUE: all throughput are zero.")
        logging.info("    Suggest: check SLO thresholds or TTFT/TPOT data.")
    else:
        p75 = np.percentile(nonzero_tp, 75)
        p90 = np.percentile(nonzero_tp, 90)
        p95 = np.percentile(nonzero_tp, 95)
        logging.info("    Nonzero samples: %d / %d", len(nonzero_tp), len(throughputs))
        logging.info("    P75=%.2f P90=%.2f P95=%.2f",
                     p75, p90, p95)
        logging.info("    >>> Suggested THROUGHPUT_UPPER_BOUND = %.1f (P90)", p90)
        logging.info("        (或者用 %.1f = P95 更宽松)", p95)

    # 建议 2: SLO 通过率
    both_pass = ((ttfts <= CURRENT_TTFT_SLO) &
                 (tpots <= CURRENT_TPOT_SLO_MS)).mean()
    logging.info("")
    logging.info("[2] SLO pass rates")
    logging.info("    ttft_pass=%.1f%% tpot_pass=%.1f%% both=%.1f%%",
                 (ttfts <= CURRENT_TTFT_SLO).mean() * 100,
                 (tpots <= CURRENT_TPOT_SLO_MS).mean() * 100,
                 both_pass * 100)
    if both_pass < 0.1:
        logging.info("    ISSUE: both SLO pass rate < 10%%, very strict.")
    elif both_pass > 0.7:
        logging.info("    NOTE: both SLO pass rate > 70%%, maybe too easy.")
        logging.info("    Suggest: tighten SLO to make the task more challenging.")
    else:
        logging.info("    OK: SLO levels are in a reasonable range")

    # 建议 3: terms 区分度
    logging.info("")
    logging.info("[3] Terms discrimination")
    logging.info("    See 'Intra-state discrimination' section above.")
    logging.info("    Dimensions with mean max-min < 0.05 contribute little.")


# ============================================================================
# 主函数
# ============================================================================

def main():
    setup_logging()

    logging.info("=" * 70)
    logging.info("AWR Data Analysis (NEW reward formula)")
    logging.info("=" * 70)
    logging.info("DATA_PATH = %s", DATA_PATH)
    logging.info("OUTPUT_DIR = %s", OUTPUT_DIR)
    logging.info("Current SLO: TTFT<=%.1fs TPOT<=%.1fms",
                 CURRENT_TTFT_SLO, CURRENT_TPOT_SLO_MS)
    logging.info("New reward params:")
    logging.info("  TTFT_SCALE=%.1f TTFT_PENALTY_THRESHOLD=%.1f TTFT_PENALTY_COEF=%.2f",
                 TTFT_SCALE, TTFT_PENALTY_THRESHOLD, TTFT_PENALTY_COEF)
    logging.info("  TPOT_SCALE_MS=%.1f TPOT_PENALTY_THRESHOLD=%.1f TPOT_PENALTY_COEF=%.2f",
                 TPOT_SCALE_MS, TPOT_PENALTY_THRESHOLD, TPOT_PENALTY_COEF)
    logging.info("=" * 70)

    records = load_records(DATA_PATH)
    if not records:
        logging.error("No records loaded, exiting")
        return

    # ---- 分析 ----
    analyze_rewards(records)
    analyze_by_group(records)
    analyze_global_state(records)
    analyze_terms(records)

    # ---- 绘图 ----
    if ENABLE_PLOTS:
        try:
            draw_plots(records, OUTPUT_DIR)
        except Exception as e:
            logging.exception("Plot failed: %s", e)
    else:
        logging.info("Plots disabled (ENABLE_PLOTS=False)")

    # ---- 建议 ----
    print_suggestions(records)

    logging.info("")
    logging.info("=" * 70)
    logging.info("Analysis done.")
    logging.info("=" * 70)


if __name__ == "__main__":
    main()