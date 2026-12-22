"""最终多 seed 稳定对比：三策略 direct / slo_balance / pso。"""
from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore")

from simulator_v3.experiment.pipeline import run_comparison, save_latest_result


SEEDS = [0, 42, 123, 2024, 9999]

SCENARIOS = [
    ("宽松SLO", dict(
        num_requests=200, qps=200,
        min_slo_ttft_ms=500.0, max_slo_ttft_ms=5000.0,
    )),
    ("中等SLO", dict(
        num_requests=150, qps=100,
        min_slo_ttft_ms=300.0, max_slo_ttft_ms=3000.0,
    )),
]


def main() -> None:
    all_results = {}
    all_runs = {name: [] for name in ("direct", "slo_balance", "pso")}

    for scenario_name, sc_params in SCENARIOS:
        print(f"\n{'='*80}")
        print(f"  场景: {scenario_name}  ({sc_params['num_requests']} reqs, QPS={sc_params['qps']}, SLO {sc_params['min_slo_ttft_ms']:.0f}-{sc_params['max_slo_ttft_ms']:.0f}ms)")
        print(f"{'='*80}")

        # 累积所有 seed 的指标
        agg = {
            "direct": {"goodput": [], "slo_rate": [], "avg_ttft": [], "met": []},
            "slo_balance": {"goodput": [], "slo_rate": [], "avg_ttft": [], "met": []},
            "pso": {"goodput": [], "slo_rate": [], "avg_ttft": [], "met": []},
        }

        for seed in SEEDS:
            t0 = time.time()
            result = run_comparison(
                seed=seed,
                num_requests=sc_params["num_requests"],
                arrival_mode="qps",
                qps=sc_params["qps"],
                min_slo_ttft_ms=sc_params["min_slo_ttft_ms"],
                max_slo_ttft_ms=sc_params["max_slo_ttft_ms"],
                strategy="all",
                pso_particles=30,
                pso_iterations=20,
            )
            elapsed = time.time() - t0

            for name in ("direct", "slo_balance", "pso"):
                s = result["comparison"]["overview"][name]
                agg[name]["goodput"].append(s["goodput_tokens"])
                agg[name]["slo_rate"].append(s["slo_attainment_rate"] * 100)
                agg[name]["avg_ttft"].append(s["avg_ttft_ms"])
                agg[name]["met"].append(s["met_slo_requests"])

            print(f"  seed={seed:>5}: {elapsed:.1f}s  " + "  ".join(
                f"{n}: gp={agg[n]['goodput'][-1]:>5} sr={agg[n]['slo_rate'][-1]:>5.1f}%"
                for n in ("direct", "slo_balance", "pso")
            ))

        # 打印均值
        print(f"\n  --- 均值 ± std ({len(SEEDS)} seeds) ---")
        header = (
            f"  {'策略':<12} {'goodput_tok':>16} {'met_slo':>12} "
            f"{'slo_rate%':>16} {'avg_ttft_ms':>16}"
        )
        print(header)
        print("  " + "-" * 76)

        for name in ("direct", "slo_balance", "pso"):
            import statistics
            gp = agg[name]["goodput"]
            met = agg[name]["met"]
            sr = agg[name]["slo_rate"]
            ttft = agg[name]["avg_ttft"]
            print(
                f"  {name:<12} "
                f"{statistics.mean(gp):>8.0f} ± {statistics.stdev(gp):>5.0f}  "
                f"{statistics.mean(met):>6.1f} ± {statistics.stdev(met):>3.1f}  "
                f"{statistics.mean(sr):>8.2f} ± {statistics.stdev(sr):>3.2f}  "
                f"{statistics.mean(ttft):>8.1f} ± {statistics.stdev(ttft):>3.1f}"
            )

        # 两两对比均值
        print(f"\n  --- 两两对比 (target - base, 均值) ---")
        import statistics
        for base, target in (("direct", "slo_balance"), ("direct", "pso"), ("slo_balance", "pso")):
            d_gp = [t - b for b, t in zip(agg[base]["goodput"], agg[target]["goodput"])]
            d_sr = [t - b for b, t in zip(agg[base]["slo_rate"], agg[target]["slo_rate"])]
            d_ttft = [t - b for b, t in zip(agg[base]["avg_ttft"], agg[target]["avg_ttft"])]
            d_met = [t - b for b, t in zip(agg[base]["met"], agg[target]["met"])]

            short = f"{target.replace('slo_balance', 'slb')} vs {base.replace('slo_balance', 'slb')}"
            print(
                f"  {short:<28} "
                f"d_gp={statistics.mean(d_gp):>+8.0f}  "
                f"d_met={statistics.mean(d_met):>+5.1f}  "
                f"d_sr={statistics.mean(d_sr):>+7.2f}%  "
                f"d_avg_ttft={statistics.mean(d_ttft):>+8.1f}ms"
            )

        all_results[scenario_name] = {
            "params": sc_params,
            "seeds": SEEDS,
            "aggregated": {
                name: {k: v for k, v in metrics.items()}
                for name, metrics in agg.items()
            },
        }

    # 保存
    out_path = Path(__file__).resolve().parents[1] / "result" / "final_multi_seed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整多 seed 结果已保存: {out_path}")


if __name__ == "__main__":
    from pathlib import Path
    import statistics
    main()
