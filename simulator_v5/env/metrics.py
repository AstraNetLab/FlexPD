"""结果指标：逐请求汇总、goodput / SLO 达成率与策略对比指标。"""
from __future__ import annotations

from dataclasses import asdict
from statistics import mean
from typing import Dict, List

from ..utils.stats import coefficient_of_variation, percentile, stats
from .lifecycle import build_request_records
from .network import is_local_pair


def collect_result(env) -> Dict:
    """收集所有请求的记录并返回与原 simulate() 相同格式的 result dict。"""
    from ..controller.registry import instance_policies_for_controller_policy

    records = build_request_records(env)

    duration_ms = max((r.decode_done_ms for r in records), default=0.0) - min(
        (r.arrival_ms for r in records), default=0.0
    )
    duration_s = max(duration_ms / 1000.0, 1e-9)
    ttft_values = [r.ttft_ms for r in records]
    tpot_values = [r.tpot_ms for r in records]
    e2e_values = [r.e2e_ms for r in records]

    instance_util = {}
    for pool in env.prefill_pools.values():
        for inst in pool.instances:
            instance_util[inst.instance_id] = inst.busy_ms / max(duration_ms, 1e-9)
    for pool in env.decode_pools.values():
        for inst in pool.instances:
            instance_util[inst.instance_id] = inst.busy_ms / max(duration_ms, 1e-9)

    network_stats = {}
    for key, bytes_ in sorted(env.network_bytes.items()):
        p_name, d_name = key.split("->")
        bandwidth = env._link_bandwidth_mbps(p_name, d_name)
        avg_mbps = (bytes_ * 8.0) / (duration_s * 1_000_000.0)
        network_stats[key] = {
            "bytes": bytes_,
            "gib": bytes_ / (1024.0 ** 3),
            "busy_ms": env.network_busy_ms[key],
            "avg_mbps": avg_mbps,
            "utilization_percent": (avg_mbps / bandwidth) * 100.0 if bandwidth > 0 else 0.0,
        }

    result = {
        "requests": len(records),
        "simulation_mode": "online_event_driven",
        "event_counts": dict(env.event_counts),
        "policy": env.args.policy,
        "instance_policy": (
            dict(zip(("prefill", "decode"),
                     instance_policies_for_controller_policy(
                         env.args.policy,
                         getattr(env.args, "instance_prefill_policy", None),
                         getattr(env.args, "instance_decode_policy", None),
                     )))
        ),
        "arrival_mode": "fixed_qps" if env.args.qps else "dataset_timestamp",
        "qps": env.args.qps,
        "slo": {
            "ttft_ms": env.args.slo_ttft_ms,
            "tpot_ms": env.args.slo_tpot_ms,
            "e2e_ms": env.args.slo_e2e_ms,
            "per_request": getattr(env.args, "per_request_slo", None),
        },
        "pair_counts": dict(env.pair_counts),
        "prefill_instance_counts": dict(env.prefill_instance_counts),
        "decode_instance_counts": dict(env.decode_instance_counts),
        "instance_utilization": instance_util,
        "network": network_stats,
        "latency": {"ttft": stats(ttft_values), "tpot": stats(tpot_values), "e2e": stats(e2e_values)},
        "slo_attainment": {
            "ttft": sum(r.ttft_met for r in records) / max(1, len(records)),
            "tpot": sum(r.tpot_met for r in records) / max(1, len(records)),
            "e2e": sum(r.e2e_met for r in records) / max(1, len(records)),
            "all": sum(r.all_slo_met for r in records) / max(1, len(records)),
        },
        "goodput_requests_per_second": sum(r.all_slo_met for r in records) / duration_s,
        # 真正的 goodput：输入 prompt token + 输出 response token 都算，
        # 只统计三项 SLO 同时达标的请求
        "goodput_tokens_per_second": (
            sum(r.prompt_tokens + r.response_tokens for r in records if r.all_slo_met)
            / duration_s
        ),
        # decode-only goodput：只算输出 token，SLO 达标请求。
        # decode 是瓶颈环节，论文主口径用这一项；prompt 侧记在 total 里备用。
        "goodput_decode_tokens_per_second": (
            sum(r.response_tokens for r in records if r.all_slo_met)
            / duration_s
        ),
        "total_tokens_per_second": (
            sum(r.prompt_tokens + r.response_tokens for r in records) / duration_s
        ),
        "request_records": [asdict(record) for record in records],
        "distserve": (
            {
                "mode": (
                    "distserve_flat_aligned" if env.args.policy == "distserve_flat"
                    else "direct_jsq_vllm_batching" if env.args.policy == "distserve"
                    else "gateway_fcfs_batching"
                ),
                "prefill_max_num_batched_tokens": env.args.max_num_batched_tokens,
                "prefill_batch_tokens": env.args.distserve_prefill_batch_tokens,
            } if env.args.policy in ("distserve", "distserve_batched", "distserve_flat") else None
        ),
        "decode_steps": sum(
            len(inst.steps) for pool in env.decode_pools.values() for inst in pool.instances
        ),
    }
    return result


def comparison_metrics(result: Dict) -> Dict[str, float]:
    pair_total = sum(result["pair_counts"].values())
    cross_count = 0
    for key, count in result["pair_counts"].items():
        p_name, d_name = key.split("->")
        if not is_local_pair(p_name, d_name):
            cross_count += count
    network_values = list(result["network"].values())
    instance_values = list(result["instance_utilization"].values())
    network_util_values = [item["utilization_percent"] for item in network_values]
    decode_instance_values = [
        value * 100.0
        for name, value in result["instance_utilization"].items()
        if name.startswith("D")
    ]
    prefill_instance_values = [
        value * 100.0
        for name, value in result["instance_utilization"].items()
        if name.startswith("P")
    ]

    return {
        "ttft_slo": result["slo_attainment"]["ttft"],
        "tpot_slo": result["slo_attainment"]["tpot"],
        "e2e_slo": result["slo_attainment"]["e2e"],
        "all_slo": result["slo_attainment"]["all"],
        "goodput_requests_per_second": result["goodput_requests_per_second"],
        "goodput_tokens_per_second": result.get("goodput_tokens_per_second", 0.0),
        "total_tokens_per_second": result.get("total_tokens_per_second", 0.0),
        "ttft_avg_ms": result["latency"]["ttft"]["avg"],
        "ttft_p95_ms": result["latency"]["ttft"]["p95"],
        "ttft_p99_ms": result["latency"]["ttft"]["p99"],
        "tpot_avg_ms": result["latency"]["tpot"]["avg"],
        "tpot_p95_ms": result["latency"]["tpot"]["p95"],
        "tpot_p99_ms": result["latency"]["tpot"]["p99"],
        "e2e_avg_ms": result["latency"]["e2e"]["avg"],
        "e2e_p95_ms": result["latency"]["e2e"]["p95"],
        "e2e_p99_ms": result["latency"]["e2e"]["p99"],
        "network_gib": sum(item["gib"] for item in network_values),
        "network_avg_mbps": sum(item["avg_mbps"] for item in network_values),
        "network_max_util_percent": max((item["utilization_percent"] for item in network_values), default=0.0),
        "network_util_cv": coefficient_of_variation(network_util_values),
        "cross_pair_ratio": cross_count / max(1, pair_total),
        "instance_avg_util_percent": (mean(instance_values) * 100.0) if instance_values else 0.0,
        "instance_max_util_percent": (max(instance_values) * 100.0) if instance_values else 0.0,
        "decode_instance_util_cv": coefficient_of_variation(decode_instance_values),
        "prefill_instance_util_cv": coefficient_of_variation(prefill_instance_values),
    }
