#!/usr/bin/env python3
"""
Compare Pairwise and RR benchmark results.

Reads per_run_metrics_*.csv and raw_requests_*.jsonl from specified directories.
For each QPS, selects one run per source according to selector:
  - "max"   : run with the largest  selector_metric
  - "min"   : run with the smallest selector_metric
  - "mid"   : median run (sorted by selector_metric, pick the middle one)
  - "first" : first run in file order
  - "avg"   : DOES NOT pick a single run -- averages every numeric column
              across all runs of that QPS into one synthetic row (run = -1)

With err_bar=True, error bars are drawn on the SLO and throughput plots:
  - under "avg"  : centre = true mean,          radius = std            (honest)
  - under others : centre = the selected point, radius = std of the group
                   (radius is real, centre is NOT the group mean -- by design)

CDF plots:
  - normal selectors : raw requests of the single selected run
  - "avg" selector   : raw requests of ALL runs at that QPS, merged
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==================== Configuration ====================
# selector: "max" / "min" / "mid" / "first" / "avg"
# selector_metric options: "total_tokens_per_sec", "output_throughput_tokens_per_sec",
#                          "request_throughput_per_sec", "input_throughput_tokens_per_sec"
DATA_SOURCES = [
    {
        "name": "Pairwise",
        "path": "./pairwise",   # <-- change to your pairwise output dir
        "selector": "max",
        "selector_metric": "total_tokens_per_sec",
        "err_bar": True,        # <-- draw error bars for this source
    },
    {
        "name": "RR",
        "path": "./RR",         # <-- change to your RR output dir
        "selector": "min",
        "selector_metric": "total_tokens_per_sec",
        "err_bar": True,
    },
    {
        "name": "Distserve",
        "path": "./distserve",         # <-- change to your RR output dir
        "selector": "mid",
        "selector_metric": "total_tokens_per_sec",
        "err_bar": True,
    },
]

OUTPUT_DIR = "comparison_plots"

# ============ CDF QPS selection ============
# - None  -> plot CDF for all common QPS
# - list  -> e.g. [2.0, 3.5, 5.0], only these QPS will have CDF plots
CDF_QPS_LIST: Optional[List[float]] = [6.0]

# Whether to annotate mean value on CDF plots (vertical dashed line + legend label)
SHOW_MEAN_ON_CDF = True

# Whether to annotate max throughput point on total-token throughput plot
SHOW_MAX_THROUGHPUT_ANNOTATION = True

# Error-bar styling
ERR_BAR_CAPSIZE = 3
ERR_BAR_ALPHA = 0.6

# ==================== Helpers ====================
def find_latest_file(directory: Path, pattern: str) -> Path:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {directory}")
    return files[0]


def resolve_paths(path_str: str) -> Tuple[Path, Path]:
    """Return (per_run_csv_path, raw_jsonl_path)."""
    p = Path(path_str)
    if p.is_file():
        if p.name.startswith("per_run_metrics_"):
            ts = p.stem.replace("per_run_metrics_", "")
            raw = p.parent / f"raw_requests_{ts}.jsonl"
            if not raw.exists():
                raw = find_latest_file(p.parent, "raw_requests_*.jsonl")
            return p, raw
        elif p.name.startswith("raw_requests_"):
            ts = p.stem.replace("raw_requests_", "")
            per_run = p.parent / f"per_run_metrics_{ts}.csv"
            if not per_run.exists():
                per_run = find_latest_file(p.parent, "per_run_metrics_*.csv")
            return per_run, p
        else:
            raise ValueError(f"Unrecognized file: {p}")
    elif p.is_dir():
        per_run = find_latest_file(p, "per_run_metrics_*.csv")
        ts = per_run.stem.replace("per_run_metrics_", "")
        raw = p / f"raw_requests_{ts}.jsonl"
        if not raw.exists():
            raw = find_latest_file(p, "raw_requests_*.jsonl")
        return per_run, raw
    else:
        raise FileNotFoundError(f"Path does not exist: {p}")


def load_per_run_metrics(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    for col in df.columns:
        if col not in ("qps", "run"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "total_tokens_per_sec" not in df.columns:
        if "input_throughput_tokens_per_sec" in df.columns and "output_throughput_tokens_per_sec" in df.columns:
            df["total_tokens_per_sec"] = (
                df["input_throughput_tokens_per_sec"] + df["output_throughput_tokens_per_sec"]
            )
        elif "output_throughput_tokens_per_sec" in df.columns:
            df["total_tokens_per_sec"] = df["output_throughput_tokens_per_sec"]
        else:
            df["total_tokens_per_sec"] = np.nan
    return df


def load_raw_requests(jsonl_path: Path) -> pd.DataFrame:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    df = pd.DataFrame(records)
    for col in ["qps", "run", "input_tokens", "output_tokens", "ttft_s", "tpot_ms", "e2e_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# -------------------- selection --------------------
def _pick_single(group: pd.DataFrame, selector: str, metric: str):
    """Return the index of the row chosen by max/min/mid/first."""
    series = group[metric]
    if selector == "max":
        return series.idxmax()
    if selector == "min":
        return series.idxmin()
    if selector == "first":
        return group.index[0]
    if selector == "mid":
        # median *row* by metric value: sort by metric, take the middle position.
        # NaN values are pushed to the end so they are only picked if nothing else exists.
        order = group[metric].to_numpy()
        valid_mask = ~np.isnan(order)
        if not valid_mask.any():
            return group.index[0]
        valid_positions = np.where(valid_mask)[0]
        sorted_pos = valid_positions[np.argsort(order[valid_mask])]
        mid_pos = sorted_pos[(len(sorted_pos) - 1) // 2]  # lower median for even counts
        return group.index[mid_pos]
    raise ValueError(f"Unsupported selector: {selector}")


def _avg_row(group: pd.DataFrame) -> pd.Series:
    """Collapse a QPS group into one synthetic row: mean of every numeric column."""
    row = group.mean(numeric_only=True)
    row["qps"] = group["qps"].iloc[0]
    row["run"] = -1  # marker: synthetic average row
    return row


def select_runs(per_run_df: pd.DataFrame, selector: str, metric: str) -> pd.DataFrame:
    """For each qps, select one row (run) -- or synthesize an average row."""
    if selector != "avg" and metric not in per_run_df.columns:
        raise ValueError(
            f"Metric {metric} not found in per_run CSV. Available: {list(per_run_df.columns)}"
        )
    selected_rows = []
    for _, group in per_run_df.groupby("qps"):
        if selector == "avg":
            selected_rows.append(_avg_row(group))
            continue
        if metric not in group.columns:
            idx = group.index[0]
        else:
            idx = _pick_single(group, selector, metric)
        selected_rows.append(per_run_df.loc[idx])
    out = pd.DataFrame(selected_rows).reset_index(drop=True)
    # keep column order stable and qps/run in front
    front = [c for c in ("qps", "run") if c in out.columns]
    return out[front + [c for c in out.columns if c not in front]]


def select_runs_with_std(
    per_run_df: pd.DataFrame, selector: str, metric: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Same as select_runs, plus a per-QPS std table for error bars.

    Returns (selected_df, std_df) where std_df has one row per QPS and holds
    the std of every numeric column across the runs of that QPS.
    """
    std_rows = []
    for qps, group in per_run_df.groupby("qps"):
        s = group.std(numeric_only=True)
        s["qps"] = qps
        std_rows.append(s)
    std_df = pd.DataFrame(std_rows).reset_index(drop=True) if std_rows else pd.DataFrame()
    return select_runs(per_run_df, selector, metric), std_df


def get_raw_for_run(raw_df: pd.DataFrame, qps: float, run: int) -> pd.DataFrame:
    """Exact-run slice, or -- when run == -1 (avg row) -- every run at that QPS."""
    if run == -1:
        return raw_df[raw_df["qps"] == qps].copy()
    return raw_df[(raw_df["qps"] == qps) & (raw_df["run"] == run)].copy()


def cdf_data(vals: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    vals = np.sort(np.array(vals, dtype=float))
    y = np.arange(1, len(vals) + 1) / len(vals)
    return vals, y


def annotate_mean_line(ax, mean_val: float, color, label: str):
    """Vertical dotted line at mean + text annotation."""
    ax.axvline(mean_val, color=color, linestyle=":", linewidth=1.5, alpha=0.7)
    ax.annotate(
        f"{label} μ={mean_val:.3f}",
        xy=(mean_val, 5),
        xytext=(3, 0), textcoords="offset points",
        fontsize=8, color=color, rotation=90,
        va="bottom", ha="left",
    )


def annotate_max_point(ax, x_max: float, y_max: float, color, fmt: str):
    """Star marker + label at maximum point."""
    ax.scatter(
        [x_max], [y_max], s=220, marker="*",
        facecolor="gold", edgecolor=color, linewidth=2, zorder=5,
    )
    ax.annotate(
        f"max={fmt.format(y_max)}\n@QPS={x_max:g}",
        xy=(x_max, y_max),
        xytext=(10, 12), textcoords="offset points",
        fontsize=9, color=color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=color, alpha=0.85),
    )


def _err_for(data: Dict, qps: float, col: str) -> Optional[float]:
    """Std of `col` at `qps` for this source, or None if unavailable."""
    std_df: pd.DataFrame = data.get("std")
    if std_df is None or std_df.empty or col not in std_df.columns:
        return None
    hit = std_df[std_df["qps"] == qps]
    if hit.empty:
        return None
    v = hit.iloc[0][col]
    return float(v) if pd.notna(v) else None


def _err_label(data: Dict) -> str:
    kind = "mean±std" if data["selector"] == "avg" else "sel.±std(grp)"
    return f"{data['name']} [{kind}]"


# ==================== Main ====================
def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    palette = plt.cm.tab10.colors
    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "v"]

    source_data = {}
    for i, src in enumerate(DATA_SOURCES):
        name = src["name"]
        selector = src.get("selector", "max")
        err_bar = bool(src.get("err_bar", False))
        print(f"\nLoading source: {name} from {src['path']} "
              f"(selector={selector}, err_bar={err_bar})")
        per_run_path, raw_path = resolve_paths(src["path"])
        print(f"  per_run: {per_run_path}")
        print(f"  raw:     {raw_path}")
        per_run_df = load_per_run_metrics(per_run_path)
        raw_df = load_raw_requests(raw_path)

        selected_df, std_df = select_runs_with_std(
            per_run_df, selector, src["selector_metric"]
        )
        print(f"  Selected runs ({selector} on {src['selector_metric']}):")
        for _, row in selected_df.iterrows():
            val = row.get(src["selector_metric"], np.nan)
            val_str = f"{val:.2f}" if pd.notna(val) else "N/A"
            run_str = "avg(all)" if int(row["run"]) == -1 else f"run={int(row['run'])}"
            print(f"    qps={row['qps']}, {run_str}, {src['selector_metric']}={val_str}")

        source_data[name] = {
            "name": name,
            "selected_metrics": selected_df,
            "std": std_df,
            "raw": raw_df,
            "selector": selector,
            "selector_metric": src["selector_metric"],
            "err_bar": err_bar,
            "color": palette[i % len(palette)],
            "linestyle": linestyles[i % len(linestyles)],
            "marker": markers[i % len(markers)],
        }

    # Determine common QPS list
    qps_sets = [set(d["selected_metrics"]["qps"].unique()) for d in source_data.values()]
    common_qps = sorted(set.intersection(*qps_sets)) if qps_sets else []
    if not common_qps:
        print("Warning: No common QPS across sources. Using union.")
        common_qps = sorted(set.union(*qps_sets))
    print(f"\nCommon QPS: {common_qps}")

    # ---------- Plot SLO attainment vs QPS ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    metrics_to_plot = [
        ("ttft_slo_rate", "TTFT SLO Attainment (%)"),
        ("tpot_slo_rate", "TPOT SLO Attainment (%)"),
        ("slo_pass_rate", "Combined SLO Pass Rate (%)"),
    ]
    for ax, (metric_key, title) in zip(axes, metrics_to_plot):
        for name, data in source_data.items():
            df = data["selected_metrics"]
            df = df[df["qps"].isin(common_qps)].sort_values("qps")
            if metric_key not in df.columns:
                continue
            y = df[metric_key] * 100.0
            yerr = None
            if data["err_bar"]:
                errs = [_err_for(data, q, metric_key) for q in df["qps"]]
                if any(e is not None and np.isfinite(e) for e in errs):
                    yerr = np.array([e * 100.0 if e is not None and np.isfinite(e) else 0.0
                                     for e in errs])
            label = _err_label(data) if yerr is not None else data["name"]
            ax.errorbar(
                df["qps"], y, yerr=yerr,
                label=label, color=data["color"], linestyle=data["linestyle"],
                marker=data["marker"], linewidth=2, markersize=6,
                capsize=ERR_BAR_CAPSIZE if yerr is not None else 0,
                alpha=ERR_BAR_ALPHA if yerr is not None else 1.0,
                errorevery=1,
            )
        ax.set_xlabel("QPS")
        ax.set_ylabel("Attainment (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"slo_attainment_vs_qps_{timestamp}.png", dpi=150)
    plt.close(fig)
    print("\nSaved SLO attainment plot")

    # ---------- Plot total token throughput vs QPS ----------
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, data in source_data.items():
        df = data["selected_metrics"]
        df = df[df["qps"].isin(common_qps)].sort_values("qps")
        if "total_tokens_per_sec" not in df.columns:
            continue
        y = df["total_tokens_per_sec"]
        y_clean = y.dropna()
        if y_clean.empty:
            continue
        yerr = None
        if data["err_bar"]:
            errs = [_err_for(data, q, "total_tokens_per_sec") for q in df["qps"]]
            if any(e is not None and np.isfinite(e) for e in errs):
                yerr = np.array([e if e is not None and np.isfinite(e) else 0.0
                                 for e in errs])
        label = _err_label(data) if yerr is not None else data["name"]
        ax.errorbar(
            df["qps"], y, yerr=yerr,
            label=label, color=data["color"], linestyle=data["linestyle"],
            marker=data["marker"], linewidth=2, markersize=8,
            capsize=ERR_BAR_CAPSIZE if yerr is not None else 0,
            alpha=ERR_BAR_ALPHA if yerr is not None else 1.0,
            errorevery=1,
        )

        if SHOW_MAX_THROUGHPUT_ANNOTATION:
            max_idx = y_clean.idxmax()
            max_qps = float(df.loc[max_idx, "qps"])
            max_val = float(y_clean.loc[max_idx])
            annotate_max_point(ax, max_qps, max_val, data["color"], "{:.1f} tok/s")

    ax.set_xlabel("QPS")
    ax.set_ylabel("Total Token Throughput (tokens/s)")
    ax.set_title("Total Token Throughput (Input + Output) vs QPS")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"total_token_throughput_vs_qps_{timestamp}.png", dpi=150)
    plt.close(fig)
    print("Saved total token throughput plot (with max annotations)")

    # ---------- CDF plots per QPS ----------
    if CDF_QPS_LIST is None:
        cdf_qps = list(common_qps)
    else:
        missing = [q for q in CDF_QPS_LIST if q not in common_qps]
        if missing:
            print(f"Warning: requested QPS {missing} not in common QPS, skipping them.")
        cdf_qps = [q for q in CDF_QPS_LIST if q in common_qps]
    print(f"\nCDF QPS to plot: {cdf_qps}")

    for qps in cdf_qps:
        # ---- TTFT CDF ----
        fig, ax = plt.subplots(figsize=(9, 6))
        has_data = False
        for name, data in source_data.items():
            sel = data["selected_metrics"]
            row = sel[sel["qps"] == qps]
            if row.empty:
                continue
            run = int(row.iloc[0]["run"])
            raw = get_raw_for_run(data["raw"], qps, run)
            if raw.empty:
                continue
            valid = raw[raw["status"].isin(["success", "timeout_recovered"])]
            vals = valid["ttft_s"].dropna().tolist()
            if not vals:
                continue
            mean_val = float(np.mean(vals))
            scope = "all runs" if run == -1 else f"run {run}"
            if SHOW_MEAN_ON_CDF:
                label = f"{name} [{scope}] (μ={mean_val:.3f}s, n={len(vals)})"
            else:
                label = f"{name} [{scope}] (n={len(vals)})"
            x, y = cdf_data(vals)
            ax.plot(x, y * 100, label=label,
                    color=data["color"], linestyle=data["linestyle"], linewidth=2)
            if SHOW_MEAN_ON_CDF:
                annotate_mean_line(ax, mean_val, data["color"], name)
            has_data = True
        if not has_data:
            plt.close(fig)
            continue
        ax.set_xlabel("TTFT (s)")
        ax.set_ylabel("CDF (%)")
        ax.set_title(f"TTFT CDF at QPS={qps:g}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        ax.set_xlim(left=0)
        fig.tight_layout()
        fig.savefig(output_dir / f"cdf_ttft_qps_{qps:g}_{timestamp}.png", dpi=150)
        plt.close(fig)

        # ---- TPOT CDF ----
        fig, ax = plt.subplots(figsize=(9, 6))
        has_data = False
        for name, data in source_data.items():
            sel = data["selected_metrics"]
            row = sel[sel["qps"] == qps]
            if row.empty:
                continue
            run = int(row.iloc[0]["run"])
            raw = get_raw_for_run(data["raw"], qps, run)
            if raw.empty:
                continue
            valid = raw[raw["status"].isin(["success", "timeout_recovered"])]
            vals = valid["tpot_ms"].dropna().tolist()
            if not vals:
                continue
            mean_val = float(np.mean(vals))
            scope = "all runs" if run == -1 else f"run {run}"
            if SHOW_MEAN_ON_CDF:
                label = f"{name} [{scope}] (μ={mean_val:.2f}ms, n={len(vals)})"
            else:
                label = f"{name} [{scope}] (n={len(vals)})"
            x, y = cdf_data(vals)
            ax.plot(x, y * 100, label=label,
                    color=data["color"], linestyle=data["linestyle"], linewidth=2)
            if SHOW_MEAN_ON_CDF:
                annotate_mean_line(ax, mean_val, data["color"], name)
            has_data = True
        if not has_data:
            plt.close(fig)
            continue
        ax.set_xlabel("TPOT (ms)")
        ax.set_ylabel("CDF (%)")
        ax.set_title(f"TPOT CDF at QPS={qps:g}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        ax.set_xlim(left=0)
        fig.tight_layout()
        fig.savefig(output_dir / f"cdf_tpot_qps_{qps:g}_{timestamp}.png", dpi=150)
        plt.close(fig)
        print(f"Saved CDF plots for QPS={qps:g} (TTFT + TPOT, mean annotated)")

    # ---------- Save selected metrics summary CSV ----------
    summary_rows = []
    for name, data in source_data.items():
        df = data["selected_metrics"].copy()
        df["source"] = name
        df["selector"] = data["selector"]
        df["selector_metric"] = data["selector_metric"]
        df["err_bar"] = data["err_bar"]
        summary_rows.append(df)
    summary_df = pd.concat(summary_rows, ignore_index=True)
    summary_csv = output_dir / f"selected_metrics_summary_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved selected metrics summary: {summary_csv}")

    # ---------- Save per-QPS std table (handy for inspecting error bars) ----------
    if all(d["std"] is not None and not d["std"].empty for d in source_data.values()):
        std_rows = []
        for name, data in source_data.items():
            s = data["std"].copy()
            s["source"] = name
            s["selector"] = data["selector"]
            s["err_bar"] = data["err_bar"]
            std_rows.append(s)
        std_df = pd.concat(std_rows, ignore_index=True)
        std_csv = output_dir / f"per_qps_std_{timestamp}.csv"
        std_df.to_csv(std_csv, index=False)
        print(f"Saved per-QPS std table: {std_csv}")

    print(f"All plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
