"""distserve_flat 专项扫描：对齐 distserve.py 的扁平实例调度，QPS 1~10。

与 run_qps_scan 的区别：
- 只跑 distserve_flat 一个策略；
- 数据固定为 Azure 前 1000 条，每轮只打乱到达顺序（dataset_pool_limit=limit）；
- 每个 QPS 默认跑 5 轮，输出均值与标准差，降低单轮振荡的影响。

用法（仓库根目录）：
    python -m simulator_v4.experiment.run_distserve_flat_scan
    python -m simulator_v4.experiment.run_distserve_flat_scan --qps 1,5,10 --limit 200
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator_v4.experiment.run_qps_scan import (  # noqa: E402
    DATASET,
    DEFAULT_MODEL,
    RESULT_ROOT,
    SLO_E2E_MS,
    SLO_TTFT_MS,
    SLO_TPOT_MS,
    _percentile,
    _preload_stdlib_profile,
    build_args,
    compute_metrics,
)


def _tpot(values):
    return _percentile(values, 0.99)


def client_metrics(records, duration_s):
    """按实机口径重算：TTFT = prefill + KV + 首 token，TPOT = 后续 token 间隔均值。"""
    met = []
    client_ttft = []
    for r in records:
        n = int(r["response_tokens"])
        first_step = float(r["tpot_ms"])
        c_ttft = (float(r["kv_done_ms"]) - float(r["arrival_ms"])) + first_step
        rest = max(0.0, float(r["decode_done_ms"]) - float(r["kv_done_ms"]) - first_step)
        c_tpot = rest / (n - 1) if n > 1 else 0.0
        client_ttft.append(c_ttft)
        if c_ttft <= SLO_TTFT_MS and c_tpot <= SLO_TPOT_MS:
            met.append(r)
    tokens = sum(int(r["prompt_tokens"]) + int(r["response_tokens"]) for r in met)
    return {
        "goodput_client": tokens / max(duration_s, 1e-9),
        "slo_client": len(met) / max(1, len(records)),
        "ttft_client_p99_ms": _percentile(client_ttft, 0.99),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="distserve_flat QPS 1~10 扫描")
    parser.add_argument("--qps", type=str, default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--enable-nic-sharing", action="store_true",
                        help="启用机器级网卡共享（跨机 KV 共用每台机器的出口网卡）")
    parser.add_argument("--nic-bandwidth", type=float, default=1000.0, help="每台机器网卡速率 Mbps")
    parser.add_argument("--nic-efficiency", type=float, default=1.0, help="网卡有效带宽系数")
    parser.add_argument("--nic-queue", choices=["ps", "fifo", "stream"], default="ps",
                        help="网卡排队策略：ps=公平共享，fifo=每机先到先服务，stream=每实例独立流")
    parser.add_argument("--slo-tpot", type=float, default=20.0, help="TPOT SLO (ms)")
    parser.add_argument("--rounds", type=int, default=5, help="每个 QPS 重复轮数（每轮打乱到达顺序）")
    global SLO_TPOT_MS
    parser.add_argument("--dataset", type=Path, default=None, help="workload CSV，默认用 Azure trace")
    args = parser.parse_args()
    SLO_TPOT_MS = args.slo_tpot
    import simulator_v4.experiment.run_qps_scan as _scan_mod
    _scan_mod.SLO_TPOT_MS = args.slo_tpot

    _preload_stdlib_profile()
    from simulator_v4.controller.joint_controller_instance_simulation import simulate

    qps_list = [float(item) for item in args.qps.split(",") if item.strip()]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (RESULT_ROOT / f"distserve_flat_scan_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print("distserve_flat 扫描（对齐 distserve.py：token JSQ + gen_tps，单层调度）")
    dataset_path = Path(args.dataset) if args.dataset else DATASET
    print(f"  dataset : {dataset_path}")
    print(f"  limit   : 前 {args.limit} 条，每轮打乱到达顺序，共 {args.rounds} 轮")
    print(f"  qps     : {qps_list}")
    print(f"  slo     : ttft={SLO_TTFT_MS:.0f}ms tpot={SLO_TPOT_MS:.0f}ms "
          f"e2e={SLO_E2E_MS:.0f}ms（统计时忽略 E2E）")
    mode = "开启" if args.enable_nic_sharing else "关闭（每对池子独立链路）"
    print(f"  nic     : 机器级共享{mode}，{args.nic_bandwidth:.0f} Mbps/机，"
          f"有效系数 {args.nic_efficiency:.2f}，队列 {args.nic_queue}")
    print(f"  output  : {out_dir}")
    print("=" * 108)
    print(f"{'qps':>5} {'goodput':>9} {'slo':>7} {'gp_client':>10} {'slo_cli':>8} "
          f"{'ttft_cp99':>10} {'tpot_p99':>9} {'cross':>7} {'dur_s':>8}")

    rows = []
    summary = {}
    with (out_dir / "raw_runs.jsonl").open("w", encoding="utf-8") as raw:
        for qps in qps_list:
            runs = []
            for round_idx in range(args.rounds):
                sim_args = build_args(
                    qps, args.limit, round_idx + 1, "distserve_flat", DEFAULT_MODEL,
                )
                sim_args.dataset = dataset_path
                sim_args.enable_nic_sharing = bool(args.enable_nic_sharing)
                sim_args.nic_bandwidth_mbps = args.nic_bandwidth
                sim_args.nic_efficiency = args.nic_efficiency
                sim_args.nic_queue = args.nic_queue
                sim_args.slo_tpot_ms = args.slo_tpot
                result = simulate(sim_args)
                metrics = compute_metrics(result)
                records = result["request_records"]
                tpot_p99 = _tpot([float(r["tpot_ms"]) for r in records])
                cli = client_metrics(records, metrics["duration_s"])
                local_pairs = {("P1", "D1"), ("P2", "D2")}
                cross = sum(
                    1 for r in records if (r["prefill_pool"], r["decode_pool"]) not in local_pairs
                ) / max(1, len(records))
                run_row = {
                    "qps": qps,
                    "requests": metrics["requests"],
                    "duration_s": metrics["duration_s"],
                    "goodput_tokens_per_second": metrics["goodput_tokens_per_second"],
                    "slo_rate_no_e2e": metrics["slo_rate_no_e2e"],
                    "goodput_requests_per_second": metrics["goodput_requests_per_second"],
                    "ttft_avg_ms": metrics["ttft_avg_ms"],
                    "ttft_p99_ms": metrics["ttft_p99_ms"],
                    "tpot_p99_ms": tpot_p99,
                    "cross_pair_ratio": cross,
                    **cli,
                }
                runs.append(run_row)
                raw.write(json.dumps(
                    {"qps": qps, "round": round_idx, **run_row}, ensure_ascii=False,
                ) + "\n")

            row = {
                key: statistics.mean([run[key] for run in runs]) for key in runs[0]
            }
            row["qps"] = qps
            for key in (
                "goodput_client", "slo_client", "ttft_client_p99_ms",
                "tpot_p99_ms", "cross_pair_ratio", "duration_s",
            ):
                row[f"{key}_std"] = statistics.pstdev([run[key] for run in runs])
            rows.append(row)
            summary[str(qps)] = row
            print(
                f"{qps:>5.1f} {row['goodput_tokens_per_second']:>9.0f} "
                f"{row['slo_rate_no_e2e']:>7.3f} {row['goodput_client']:>10.0f} "
                f"{row['slo_client']:>8.3f} {row['ttft_client_p99_ms']:>10.1f} "
                f"{row['tpot_p99_ms']:>9.1f} {row['cross_pair_ratio']:>7.1%} "
                f"{row['duration_s']:>8.1f}"
            )

    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("=" * 108)
    print(f"结果已写入: {out_dir}")


if __name__ == "__main__":
    main()
