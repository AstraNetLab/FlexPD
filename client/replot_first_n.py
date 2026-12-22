#!/usr/bin/env python3
"""重新分析 benchmark 的原始请求数据：每轮只取前 N 个请求，重算指标并重绘图表。

背景
----
老版 benchmark（client/client_without_gateway.py，现 client/benchmark.py）在
每轮测试中固定发送 PROMPT_NUM 个请求，raw_requests_*.jsonl 按 (qps, run) 分轮
顺序落盘：每个轮次内部就是请求发送顺序 0..PROMPT_NUM-1。
因此"每轮取前 N 条"等价于"每轮只发前 N 个请求"的结果，可以直接离线重算，
不需要重新压测。

数据来源
--------
temp/FlexPD/client/ddqn/ 下有三批数据（按时间戳区分）：
  1) 20261114_062816
  2) 20261114_152319
  3) 20261114_165247  <- 本脚本默认分析这一批（6 个 QPS × 3 轮 × 10000 请求）

指标与绘图口径
--------------
calculate_metrics / generate_plots 与 client/benchmark.py（v3）保持一致，
但本脚本不依赖 aiohttp / transformers，可在任意机器上离线运行。

已知限制
--------
raw_requests 没有保存 ttft_server_s 和 start_ts/end_ts，因此：
  - server 侧 TTFT（扣除 build/route）会显示 N/A；
  - round_duration 用 "请求序号/qps + e2e" 的最大值近似（与压测时
    max(end_ts)-min(start_ts) 的口径一致，误差在事件循环调度抖动级别）。

用法
----
直接修改下面的 CONFIG 后运行（不使用命令行参数）：
    python client/replot_first_n.py
"""

import csv
import json
from pathlib import Path

import numpy as np

# ==================== 配置（按需修改） ====================
CONFIG = {
    # 数据目录：老版 client/ddqn
    "DATA_DIR": "temp/FlexPD/client/ddqn",

    # 第三份数据的时间戳（run_config / raw_requests / direct_benchmark 共用）
    "RUN_STAMP": "20261114_165247",

    # 每轮只取前多少个请求
    "FIRST_N": 1500,

    # 输出目录与文件名标记
    "OUTPUT_DIR": "temp/FlexPD/client/ddqn/first1500",
    "OUTPUT_TAG": "first500_20261114_165247",

    # 图片 DPI（与原脚本一致为 150）
    "DPI": 150,

    # CDF 图只绘制这些 QPS（留空则自动取首/中/尾三个点）
    "CDF_QPS": [4.0, 5.0, 6.0],
}
# =========================================================

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==================== Metrics（与 benchmark.py v3 一致） ====================
def calculate_metrics(results, ttft_slo, tpot_slo_ms, e2e_slo, round_duration_s, qps, e2e_mode):
    """
    约定：
      - completed: status in ("success", "timeout_recovered")    —— 最终完成
      - normal:    status == "success"                            —— 无超时正常完成
      - success_rate    = normal / total                          —— 严格成功率
      - completion_rate = completed / total                       —— 最终完成率
      - SLO pass 以 completed 为分母，但 timeout_recovered 明确不通过
      - 延迟指标同时给出 normal 与 completed 两套口径
    """
    completed = [r for r in results if r.get("status") in ("success", "timeout_recovered")]
    normal = [r for r in results if r.get("status") == "success"]

    def _vals(records, key):
        return [r[key] for r in records if r.get(key) is not None]

    def _safe_mean(v):
        return float(np.mean(v)) if v else None

    def _safe_p90(v):
        return float(np.percentile(v, 90)) if v else None

    # 延迟：两套口径
    ttfts_normal = _vals(normal, "ttft_s")
    ttfts_completed = _vals(completed, "ttft_s")
    # 服务端口径 TTFT：扣除标识构造与 controller 路由（raw 数据未保存该字段，恒为 N/A）
    ttfts_server_completed = _vals(completed, "ttft_server_s")
    tpots_normal = _vals(normal, "tpot_ms")
    tpots_completed = _vals(completed, "tpot_ms")
    e2es_normal = _vals(normal, "e2e_s")
    e2es_completed = _vals(completed, "e2e_s")

    # stage 百分比：按请求计算
    stage_ratios = {"build": [], "controller": [], "prefill": [], "other": []}
    if not e2e_mode:
        for r in normal:
            ttft = r.get("ttft_s")
            if ttft is None or ttft <= 0:
                continue
            b = r.get("stage_build_s")
            c = r.get("stage_controller_s")
            p = r.get("stage_prefill_s")
            o = r.get("stage_other_s")
            if b is not None:
                stage_ratios["build"].append(b / ttft)
            if c is not None:
                stage_ratios["controller"].append(c / ttft)
            if p is not None:
                stage_ratios["prefill"].append(p / ttft)
            if o is not None:
                stage_ratios["other"].append(o / ttft)

    metrics = {
        "total_requests": len(results),
        "normal_success_count": len(normal),
        "timeout_recovered_count": sum(1 for r in results if r.get("status") == "timeout_recovered"),
        "completed_count": len(completed),
        "failed": len(results) - len(completed),
        "round_duration_s": round_duration_s,
        "theoretical_round_s": len(results) / qps if qps > 0 else 0.0,
        "timeout_count": sum(1 for r in results if r["status"] == "timeout"),
        "task_exception_count": sum(1 for r in results if r["status"] == "task_exception"),
        "controller_error_count": sum(1 for r in results if r["status"] == "controller_error"),
        "prefill_error_count": sum(1 for r in results if r["status"] == "prefill_error"),
        "build_error_count": sum(1 for r in results if r["status"] == "build_error"),
        "no_route_count": sum(1 for r in results if r["status"] == "no_route"),
        "avg_stage_build_s": _safe_mean(_vals(normal, "stage_build_s")),
        "avg_stage_controller_s": _safe_mean(_vals(normal, "stage_controller_s")),
        "avg_stage_prefill_s": _safe_mean(_vals(normal, "stage_prefill_s")),
        "avg_stage_other_s": _safe_mean(_vals(normal, "stage_other_s")),
        "success_rate": len(normal) / len(results) if results else 0.0,
        "completion_rate": len(completed) / len(results) if results else 0.0,
        # ---- 延迟：normal 口径（服务端真实能力）----
        "avg_ttft_s_normal": _safe_mean(ttfts_normal),
        "p90_ttft_s_normal": _safe_p90(ttfts_normal),
        "avg_tpot_ms_normal": _safe_mean(tpots_normal),
        "p90_tpot_ms_normal": _safe_p90(tpots_normal),
        "avg_e2e_s_normal": _safe_mean(e2es_normal),
        "p90_e2e_s_normal": _safe_p90(e2es_normal),
        # ---- 延迟：completed 口径（用户体验，含 recovered）----
        "avg_ttft_s": _safe_mean(ttfts_completed),
        "p90_ttft_s": _safe_p90(ttfts_completed),
        # 与参考脚本同口径：POST → 首 token（不含 build/route）
        "avg_ttft_server_s": _safe_mean(ttfts_server_completed),
        "p90_ttft_server_s": _safe_p90(ttfts_server_completed),
        "avg_tpot_ms": _safe_mean(tpots_completed),
        "p90_tpot_ms": _safe_p90(tpots_completed),
        "avg_e2e_s": _safe_mean(e2es_completed),
        "p90_e2e_s": _safe_p90(e2es_completed),
        # ---- SLO 命中率（分母 completed）----
        "ttft_slo_rate": (sum(1 for t in ttfts_completed if t <= ttft_slo) / len(ttfts_completed))
            if ttfts_completed else 0.0,
        "tpot_slo_rate": (sum(1 for t in tpots_completed if t <= tpot_slo_ms) / len(tpots_completed))
            if tpots_completed else 0.0,
        "e2e_slo_rate": (sum(1 for t in e2es_completed if t <= e2e_slo) / len(e2es_completed))
            if e2es_completed else 0.0,
        # ---- stage 百分比 ----
        "pct_build": _safe_mean(stage_ratios["build"]) * 100 if stage_ratios["build"] else None,
        "pct_controller": _safe_mean(stage_ratios["controller"]) * 100 if stage_ratios["controller"] else None,
        "pct_prefill": _safe_mean(stage_ratios["prefill"]) * 100 if stage_ratios["prefill"] else None,
        "pct_other": _safe_mean(stage_ratios["other"]) * 100 if stage_ratios["other"] else None,
    }

    # ---- SLO pass & 吞吐：以 completed 为分母，timeout_recovered 强制不通过 ----
    # 吞吐拆成三份，均只统计 SLO 通过请求：req/s、输入 token/s、输出 token/s
    slo_input_tokens = 0
    slo_output_tokens = 0
    slo_pass_count = 0
    for r in completed:
        if r.get("status") == "timeout_recovered":
            pass_flag = False
        elif e2e_mode:
            e2e_val = r.get("e2e_s")
            pass_flag = (e2e_val is not None and e2e_val <= e2e_slo)
        else:
            ttft = r.get("ttft_s")
            tpot = r.get("tpot_ms")
            pass_flag = (ttft is not None and ttft <= ttft_slo and
                         tpot is not None and tpot <= tpot_slo_ms)
        if pass_flag:
            slo_pass_count += 1
            slo_input_tokens += r.get("input_tokens", 0)
            slo_output_tokens += r.get("output_tokens", 0)

    denom = round_duration_s if round_duration_s > 0 else 0.0

    def _tput(tokens):
        return tokens / denom if denom else 0.0

    metrics["slo_pass_count"] = slo_pass_count
    metrics["slo_pass_rate"] = slo_pass_count / len(results) if results else 0.0
    metrics["slo_pass_input_tokens"] = slo_input_tokens
    metrics["slo_pass_output_tokens"] = slo_output_tokens
    metrics["request_throughput_per_sec"] = _tput(slo_pass_count)
    metrics["input_throughput_tokens_per_sec"] = _tput(slo_input_tokens)
    metrics["output_throughput_tokens_per_sec"] = _tput(slo_output_tokens)

    return metrics


# ==================== Plots（与 benchmark.py v3 一致） ====================
def generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode, dpi=150):
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print("⚠️ matplotlib not installed, skipping plots")
        return

    if not summary_data:
        return

    valid_data = [r for r in summary_data if r.get("avg_ttft_s") is not None or r.get("avg_e2e_s") is not None]
    if valid_data:
        x_qps = [r["qps"] for r in valid_data]
        fig, ax = plt.subplots(figsize=(10, 6))
        if e2e_mode:
            y = [r["e2e_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y, marker='o', linewidth=2, markersize=8, color='purple', label='E2E SLO')
        else:
            y_ttft = [r["ttft_slo_rate"] * 100 for r in valid_data]
            y_tpot = [r["tpot_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y_ttft, marker='o', linewidth=2, markersize=8, color='blue', label='TTFT SLO')
            ax.plot(x_qps, y_tpot, marker='s', linewidth=2, markersize=8, color='orange', label='TPOT SLO')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("SLO Attainment (%)", fontsize=12)
        ax.set_title("SLO Attainment vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.legend()
        fig.savefig(output_dir / f"slo_rate_{timestamp}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("✅ SLO rate plot saved")

    valid_goodput = [r for r in summary_data if r.get("output_throughput_tokens_per_sec") is not None]
    if valid_goodput:
        x_qps = [r["qps"] for r in valid_goodput]
        y_out = [r["output_throughput_tokens_per_sec"] for r in valid_goodput]
        y_in = [r["input_throughput_tokens_per_sec"] for r in valid_goodput]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x_qps, y_out, marker='^', linewidth=2, markersize=8, color='red', label='Output tokens')
        ax.plot(x_qps, y_in, marker='v', linewidth=2, markersize=8, color='blue', label='Input tokens')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("Throughput (tokens/s)", fontsize=12)
        ax.set_title("SLO-passing Token Throughput vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(output_dir / f"goodput_tokens_{timestamp}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print("✅ Throughput plot saved")

    if not all_raw_results:
        return

    qps_groups = {}
    for item in all_raw_results:
        qps_groups.setdefault(item["qps"], []).append(item)
    sorted_qps = sorted(qps_groups.keys())
    if not sorted_qps:
        return

    # 优先使用 CONFIG["CDF_QPS"] 指定的 QPS，留空或都不存在时回退到首/中/尾
    configured_qps = CONFIG.get("CDF_QPS") or []
    selected_qps = [q for q in configured_qps if q in qps_groups]
    if not selected_qps:
        if len(sorted_qps) == 1:
            selected_qps = [sorted_qps[0]]
        elif len(sorted_qps) == 2:
            selected_qps = sorted_qps
        else:
            mid_idx = len(sorted_qps) // 2
            selected_qps = [sorted_qps[0], sorted_qps[mid_idx], sorted_qps[-1]]
    colors = ['blue', 'green', 'red']

    valid_status = ("success", "timeout_recovered")

    def _draw_cdf(ax, values, color, qps_val, mean_fmt):
        """绘制单条 CDF，并在均值位置画竖线、菱形点和数值标注。"""
        sorted_vals = np.sort(values)
        y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
        mean_val = float(np.mean(values))
        cdf_at_mean = np.searchsorted(sorted_vals, mean_val, side='right') / len(sorted_vals) * 100
        ax.plot(sorted_vals, y_cdf, marker='.', linestyle='-', linewidth=2,
                color=color, label=f'QPS={qps_val} (mean={mean_val:{mean_fmt}})')
        ax.axvline(mean_val, color=color, linestyle=':', linewidth=1.5, alpha=0.85)
        ax.plot([mean_val], [cdf_at_mean], marker='D', color=color, markersize=7, zorder=5)
        ax.annotate(f'{mean_val:{mean_fmt}}', xy=(mean_val, cdf_at_mean),
                    xytext=(6, -14), textcoords='offset points',
                    fontsize=9, color=color)

    if e2e_mode:
        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            e2e_vals = [r["e2e_s"] for r in qps_groups[q]
                        if r.get("status") in valid_status and r.get("e2e_s") is not None]
            if not e2e_vals:
                continue
            _draw_cdf(ax, e2e_vals, colors[idx % len(colors)], q, '.2f')
        ax.set_xlabel("E2E Latency (seconds)", fontsize=12)
        ax.set_ylabel("CDF (%)", fontsize=12)
        ax.set_title("E2E Latency CDF (Selected QPS)", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(left=0)
        fig.savefig(output_dir / f"cdf_e2e_{timestamp}.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        for name, key in (("ttft", "ttft_s"), ("tpot", "tpot_ms")):
            fig, ax = plt.subplots(figsize=(10, 6))
            for idx, q in enumerate(selected_qps):
                vals = [r[key] for r in qps_groups[q]
                        if r.get("status") in valid_status and r.get(key) is not None]
                if not vals:
                    continue
                _draw_cdf(ax, vals, colors[idx % len(colors)], q, '.2f')
            ax.set_xlabel(f"{key.upper()}", fontsize=12)
            ax.set_ylabel("CDF (%)", fontsize=12)
            ax.set_title(f"{name.upper()} CDF (Selected QPS)", fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_xlim(left=0)
            fig.savefig(output_dir / f"cdf_{name}_{timestamp}.png", dpi=dpi, bbox_inches="tight")
            plt.close(fig)
    print("✅ CDF plots saved")


# ==================== 数据读取与重算 ====================
def load_records(raw_path, first_n):
    """流式读取 JSONL，按 (qps, run) 分组，只保留每轮前 first_n 条。"""
    groups = {}
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["qps"], rec["run"])
            bucket = groups.setdefault(key, [])
            if len(bucket) < first_n:
                bucket.append(rec)
    return groups


def estimate_round_duration(records, qps):
    """用请求发送序号和 e2e 近似 max(end_ts)-min(start_ts)。

    raw_requests 未保存时间戳，但每轮内记录顺序就是发送顺序，
    第 i 个请求的发送时刻约为 i/qps，完成时刻约为 i/qps + e2e。
    """
    end = 0.0
    for i, r in enumerate(records):
        t = i / qps
        e2e = r.get("e2e_s")
        if e2e is not None:
            t += e2e
        end = max(end, t)
    return end


def build_all_results(groups, cfg_run):
    """对每轮数据重算指标，返回 (all_results, all_raw_results)。"""
    ttft_slo = cfg_run["TTFT_SLO"]
    tpot_slo_ms = cfg_run["TPOT_SLO_MS"]
    e2e_slo = cfg_run["E2E_SLO"]
    e2e_mode = bool(cfg_run.get("E2E_MODE", False))

    all_results = []
    all_raw = []
    for (qps, run_idx), records in sorted(groups.items()):
        duration = estimate_round_duration(records, qps)
        metrics = calculate_metrics(
            records, ttft_slo, tpot_slo_ms, e2e_slo, duration, qps, e2e_mode,
        )
        all_results.append({"qps": qps, "run": run_idx, "metrics": metrics})
        all_raw.extend(records)
        print(f"  QPS={qps} run={run_idx}: {len(records)} reqs, "
              f"dur≈{duration:.1f}s, SLO_pass={metrics['slo_pass_rate'] * 100:.1f}%")
    return all_results, all_raw


def build_summary(all_results):
    """按 QPS 聚合多轮平均，字段与 benchmark.py 的 summary 对齐。"""
    qps_summary = {}
    for item in all_results:
        qps_summary.setdefault(item["qps"], {"metrics": []})["metrics"].append(item["metrics"])

    def _avg(ms, key):
        vals = [m[key] for m in ms if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    summary_data = []
    for qps_val in sorted(qps_summary.keys()):
        m_list = qps_summary[qps_val]["metrics"]
        if not m_list:
            continue
        avg_metrics = {
            "qps": qps_val,
            "avg_ttft_s": _avg(m_list, "avg_ttft_s"),
            "p90_ttft_s": _avg(m_list, "p90_ttft_s"),
            "avg_ttft_server_s": _avg(m_list, "avg_ttft_server_s"),
            "p90_ttft_server_s": _avg(m_list, "p90_ttft_server_s"),
            "avg_tpot_ms": _avg(m_list, "avg_tpot_ms"),
            "p90_tpot_ms": _avg(m_list, "p90_tpot_ms"),
            "avg_e2e_s": _avg(m_list, "avg_e2e_s"),
            "p90_e2e_s": _avg(m_list, "p90_e2e_s"),
            "avg_ttft_s_normal": _avg(m_list, "avg_ttft_s_normal"),
            "p90_ttft_s_normal": _avg(m_list, "p90_ttft_s_normal"),
            "avg_tpot_ms_normal": _avg(m_list, "avg_tpot_ms_normal"),
            "p90_tpot_ms_normal": _avg(m_list, "p90_tpot_ms_normal"),
            "avg_e2e_s_normal": _avg(m_list, "avg_e2e_s_normal"),
            "p90_e2e_s_normal": _avg(m_list, "p90_e2e_s_normal"),
            "ttft_slo_rate": float(np.mean([m["ttft_slo_rate"] for m in m_list])),
            "tpot_slo_rate": float(np.mean([m["tpot_slo_rate"] for m in m_list])),
            "e2e_slo_rate": float(np.mean([m["e2e_slo_rate"] for m in m_list])),
            "slo_pass_rate": float(np.mean([m["slo_pass_rate"] for m in m_list])),
            "success_rate": float(np.mean([m["success_rate"] for m in m_list])),
            "completion_rate": float(np.mean([m["completion_rate"] for m in m_list])),
            "request_throughput_per_sec": float(np.mean([m["request_throughput_per_sec"] for m in m_list])),
            "input_throughput_tokens_per_sec": float(np.mean([m["input_throughput_tokens_per_sec"] for m in m_list])),
            "output_throughput_tokens_per_sec": float(np.mean([m["output_throughput_tokens_per_sec"] for m in m_list])),
            "round_duration_s": float(np.mean([m["round_duration_s"] for m in m_list])),
            "theoretical_round_s": float(np.mean([m["theoretical_round_s"] for m in m_list])),
            "num_runs": len(m_list),
            "avg_timeout_recovered": float(np.mean([m["timeout_recovered_count"] for m in m_list])),
            "avg_timeouts": float(np.mean([m["timeout_count"] for m in m_list])),
            "avg_task_exceptions": float(np.mean([m["task_exception_count"] for m in m_list])),
            "avg_controller_errors": float(np.mean([m["controller_error_count"] for m in m_list])),
            "avg_prefill_errors": float(np.mean([m["prefill_error_count"] for m in m_list])),
            "avg_build_errors": float(np.mean([m["build_error_count"] for m in m_list])),
            "avg_no_route": float(np.mean([m["no_route_count"] for m in m_list])),
            "avg_stage_build_s": _avg(m_list, "avg_stage_build_s"),
            "avg_stage_controller_s": _avg(m_list, "avg_stage_controller_s"),
            "avg_stage_prefill_s": _avg(m_list, "avg_stage_prefill_s"),
            "avg_stage_other_s": _avg(m_list, "avg_stage_other_s"),
            "pct_build": _avg(m_list, "pct_build"),
            "pct_controller": _avg(m_list, "pct_controller"),
            "pct_prefill": _avg(m_list, "pct_prefill"),
            "pct_other": _avg(m_list, "pct_other"),
        }
        summary_data.append(avg_metrics)

        print(f"\nQPS={qps_val} (based on {len(m_list)} runs):")
        print(f"  TTFT SLO attainment: {avg_metrics['ttft_slo_rate'] * 100:.1f}%")
        print(f"  TPOT SLO attainment: {avg_metrics['tpot_slo_rate'] * 100:.1f}%")
        if avg_metrics["avg_ttft_s"] is not None:
            print(f"  Avg TTFT (completed, incl. recovered): {avg_metrics['avg_ttft_s'] * 1000:.1f}ms")
        if avg_metrics["avg_tpot_ms"] is not None:
            print(f"  Avg TPOT (completed): {avg_metrics['avg_tpot_ms']:.2f}ms")
        print(f"  Combined SLO pass rate: {avg_metrics['slo_pass_rate'] * 100:.1f}%")
        print(f"  Success/Completion    : {avg_metrics['success_rate'] * 100:.1f}% / "
              f"{avg_metrics['completion_rate'] * 100:.1f}%")
        print(f"  Throughput (SLO pass) : {avg_metrics['request_throughput_per_sec']:.2f} req/s, "
              f"in {avg_metrics['input_throughput_tokens_per_sec']:.1f} tok/s, "
              f"out {avg_metrics['output_throughput_tokens_per_sec']:.1f} tok/s")
    return summary_data


def save_per_run_csv(all_results, out_path):
    fields = ["qps", "run"] + list(all_results[0]["metrics"].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for item in all_results:
            writer.writerow([item["qps"], item["run"]] +
                            [item["metrics"].get(k, "") for k in fields[2:]])


def save_summary_csv(summary_data, out_path):
    header = [
        "QPS",
        "Avg_TTFT_s", "P90_TTFT_s",
        "Avg_TTFT_server_s", "P90_TTFT_server_s",
        "Avg_TPOT_ms", "P90_TPOT_ms",
        "Avg_E2E_s", "P90_E2E_s",
        "Avg_TTFT_s_Normal", "P90_TTFT_s_Normal",
        "Avg_TPOT_ms_Normal", "P90_TPOT_ms_Normal",
        "Avg_E2E_s_Normal", "P90_E2E_s_Normal",
        "TTFT_SLO_Rate_%", "TPOT_SLO_Rate_%", "E2E_SLO_Rate_%",
        "SLO_Pass_Rate_%", "Success_Rate_%", "Completion_Rate_%",
        "Request_Tput_req_s", "Input_Tput_tok_s", "Output_Tput_tok_s",
        "Avg_Stage_Build_s", "Avg_Stage_Controller_s", "Avg_Stage_Prefill_s", "Avg_Stage_Other_s",
        "Pct_Build_%", "Pct_Controller_%", "Pct_Prefill_%", "Pct_Other_%",
        "Avg_Timeout_Recovered", "Avg_Timeouts", "Avg_Task_Exceptions",
        "Avg_Controller_Errors", "Avg_Prefill_Errors", "Avg_No_Route",
        "Avg_Round_Duration_s", "Theoretical_Round_s", "Num_Runs",
    ]

    def _fmt(v):
        return v if v is not None else ""

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in summary_data:
            writer.writerow([
                row["qps"],
                _fmt(row["avg_ttft_s"]), _fmt(row["p90_ttft_s"]),
                _fmt(row["avg_ttft_server_s"]), _fmt(row["p90_ttft_server_s"]),
                _fmt(row["avg_tpot_ms"]), _fmt(row["p90_tpot_ms"]),
                _fmt(row["avg_e2e_s"]), _fmt(row["p90_e2e_s"]),
                _fmt(row["avg_ttft_s_normal"]), _fmt(row["p90_ttft_s_normal"]),
                _fmt(row["avg_tpot_ms_normal"]), _fmt(row["p90_tpot_ms_normal"]),
                _fmt(row["avg_e2e_s_normal"]), _fmt(row["p90_e2e_s_normal"]),
                row["ttft_slo_rate"] * 100, row["tpot_slo_rate"] * 100, row["e2e_slo_rate"] * 100,
                row["slo_pass_rate"] * 100, row["success_rate"] * 100, row["completion_rate"] * 100,
                row["request_throughput_per_sec"],
                row["input_throughput_tokens_per_sec"],
                row["output_throughput_tokens_per_sec"],
                _fmt(row["avg_stage_build_s"]), _fmt(row["avg_stage_controller_s"]),
                _fmt(row["avg_stage_prefill_s"]), _fmt(row["avg_stage_other_s"]),
                _fmt(row["pct_build"]), _fmt(row["pct_controller"]),
                _fmt(row["pct_prefill"]), _fmt(row["pct_other"]),
                row["avg_timeout_recovered"], row["avg_timeouts"], row["avg_task_exceptions"],
                row["avg_controller_errors"], row["avg_prefill_errors"], row["avg_no_route"],
                row["round_duration_s"], row["theoretical_round_s"], row["num_runs"],
            ])


def main():
    data_dir = REPO_ROOT / CONFIG["DATA_DIR"]
    stamp = CONFIG["RUN_STAMP"]
    first_n = CONFIG["FIRST_N"]
    out_dir = REPO_ROOT / CONFIG["OUTPUT_DIR"]
    tag = CONFIG["OUTPUT_TAG"]

    raw_path = data_dir / f"raw_requests_{stamp}.jsonl"
    config_path = data_dir / f"run_config_{stamp}.json"

    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始数据: {raw_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"找不到运行配置: {config_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_run = run_config["config"]
    e2e_mode = bool(cfg_run.get("E2E_MODE", False))

    print("=" * 70)
    print(f"数据文件 : {raw_path.name}")
    print(f"数据集   : {run_config.get('trace_path')}")
    print(f"总请求数 : {run_config.get('prompt_num')} / 轮")
    print(f"QPS 列表 : {run_config.get('qps_list')}")
    print(f"每轮取样 : 前 {first_n} 个请求")
    print(f"输出目录 : {out_dir}")
    print("=" * 70)

    groups = load_records(raw_path, first_n)
    print(f"\n共 {len(groups)} 个 (QPS, run) 轮次\n")

    all_results, all_raw = build_all_results(groups, cfg_run)
    summary_data = build_summary(all_results)

    summary_csv = out_dir / f"direct_benchmark_{tag}.csv"
    per_run_csv = out_dir / f"per_run_metrics_{tag}.csv"
    save_summary_csv(summary_data, summary_csv)
    save_per_run_csv(all_results, per_run_csv)
    print(f"\n✅ Summary CSV saved: {summary_csv}")
    print(f"✅ Per-run CSV saved: {per_run_csv}")

    generate_plots(summary_data, all_raw, out_dir, tag, e2e_mode, CONFIG["DPI"])

    # 保存本次分析配置，便于回溯
    analysis_config = {
        "source_raw": str(raw_path),
        "source_run_config": str(config_path),
        "first_n": first_n,
        "qps_list": run_config.get("qps_list"),
        "num_groups": len(groups),
        "total_records_used": len(all_raw),
        "note": "raw_requests 未保存时间戳，round_duration 用 i/qps + e2e 的最大值近似",
    }
    (out_dir / f"analysis_config_{tag}.json").write_text(
        json.dumps(analysis_config, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"✅ Analysis config saved: {out_dir / f'analysis_config_{tag}.json'}")


if __name__ == "__main__":
    main()
