"""Joint controller, gateway, network, and vLLM batching simulation."""

from __future__ import annotations

import argparse
import bisect
import copy
import csv
import heapq
import json
import os
from math import ceil
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import DefaultDict, Dict, List, Optional, Tuple

from ..env.lifecycle import RequestRecord
from ..env.metrics import comparison_metrics
from ..env.topology import (
    DECODE_POOLS,
    DEFAULT_DATASET,
    PREFILL_POOLS,
    QWEN25_7B_KV_BYTES_PER_TOKEN,
    clamp,
    is_local_pair,
)
from ..gateway.slo_instance_scheduler import (
    SLOAwareDecodePoolSimulator,
    SLOAwarePrefillPoolSimulator,
    load_tpot_profile,
    load_ttft_profile,
)
from ..profile.loader import profile_path
from ..utils.io import write_json
from ..utils.stats import coefficient_of_variation, percentile, stats
from .flat.distserve import (
    select_distserve_decode_instance,
    select_distserve_decode_instance_gen_tps,
    select_distserve_prefill_instance,
    select_distserve_prefill_instance_token_jsq,
    take_distserve_prefill_batch,
)
from .primary.adaptive import (
    estimate_decode_batch_size,
    estimate_decode_time_ms,
    estimate_prefill_time_ms,
    select_pair_adaptive_variance,
)
from .primary.least_load import select_pair_least_load
from .primary.max_compute import select_pair_max_compute
from .primary.pso import select_pair_pso
from .primary.rr import select_pair_round_robin
from .registry import instance_policies_for_controller_policy
from .slo_config import SLO_TTFT_MS


DEFAULT_RESULT = Path(__file__).resolve().parents[1] / "result" / "latest_joint_result.json"
DEFAULT_COMPARISON_RESULT = Path(__file__).resolve().parents[1] / "result" / "latest_joint_comparison.json"
DEFAULT_COMPARISON_FIGURE = Path(__file__).resolve().parents[1] / "result" / "latest_joint_comparison.png"
POLICIES = (
    "pso_slo",
    "round_robin",
    "global_pair_round_robin",
    "least_load",
    "max_compute",
    "adaptive_variance",
    "distserve_batched",
    "distserve",
    "distserve_flat",
)
DIST_SERVE_DIRECT_PREFILL_BATCH_TOKENS = 4096


class RequestRanker:
    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self.queue: deque[int] = deque()
        self.sorted_values: List[int] = []

    def rank_after_update(self, value: int) -> float:
        if len(self.queue) >= self.window_size:
            old = self.queue.popleft()
            idx = bisect.bisect_left(self.sorted_values, old)
            if idx < len(self.sorted_values) and self.sorted_values[idx] == old:
                self.sorted_values.pop(idx)
        self.queue.append(value)
        bisect.insort(self.sorted_values, value)
        idx = bisect.bisect_left(self.sorted_values, value)
        return clamp(idx / max(1, len(self.sorted_values)), 0.01, 0.99)


def iter_dataset(dataset: Path, limit: Optional[int], qps: Optional[float], time_scale: float):
    from ..dataset.readers import read_workload_rows

    for index, (raw_ts, prompt_tokens, response_tokens) in enumerate(
        read_workload_rows(dataset), start=1
    ):
        if limit is not None and index > limit:
            break
        arrival_s = (index - 1) / qps if qps is not None else raw_ts / time_scale
        yield (
            f"req-{index}",
            arrival_s * 1000.0,
            prompt_tokens,
            response_tokens,
        )


def kv_transfer_ms(tokens: int, bandwidth_mbps: float, compress_factor: float) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    bytes_ = max(1, tokens) * QWEN25_7B_KV_BYTES_PER_TOKEN * compress_factor
    return (bytes_ * 8.0) / (bandwidth_mbps * 1000.0)


def instance_policies_for_controller_policy(
    policy: str,
    prefill_override: Optional[str] = None,
    decode_override: Optional[str] = None,
) -> Tuple[str, str]:
    """兼容层：实现位于 ``controller/registry.py``。"""
    from .registry import instance_policies_for_controller_policy as _resolve

    return _resolve(policy, prefill_override, decode_override)


def take_distserve_prefill_batch(pending: deque, max_batch_tokens: int) -> List[Dict]:
    """兼容层：实现位于 ``controller/flat/distserve.py``。"""
    from .flat.distserve import take_distserve_prefill_batch as _impl

    return _impl(pending, max_batch_tokens)


def select_distserve_prefill_instance(prefill_pools) -> Tuple[str, str]:
    from .flat.distserve import select_distserve_prefill_instance as _impl

    return _impl(prefill_pools)


def select_distserve_decode_instance(decode_pools) -> Tuple[str, str]:
    from .flat.distserve import select_distserve_decode_instance as _impl

    return _impl(decode_pools)


def select_distserve_prefill_instance_token_jsq(
    prefill_pools, cursor: int = 0,
) -> Tuple[str, str, int]:
    from .flat.distserve import select_distserve_prefill_instance_token_jsq as _impl

    return _impl(prefill_pools, cursor)


def select_distserve_decode_instance_gen_tps(
    decode_pools, now_ms: float, cursor: int = 0,
) -> Tuple[str, str, int]:
    from .flat.distserve import select_distserve_decode_instance_gen_tps as _impl

    return _impl(decode_pools, now_ms, cursor)


def build_prefill_pools(max_num_batched_tokens: int, instance_policy: str, instance_count: int = 2):
    return {
        name: SLOAwarePrefillPoolSimulator(
            name,
            load_ttft_profile(profile_path(spec.machine, "ttft")),
            instance_count=instance_count,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=instance_policy,
        )
        for name, spec in PREFILL_POOLS.items()
    }


def build_decode_pools(instance_policy: str, instance_count: int = 2):
    return {
        name: SLOAwareDecodePoolSimulator(
            name,
            load_tpot_profile(profile_path(spec.machine, "tpot")),
            # max_decode_req_num 是每实例上限，池模拟器内部会再除以实例数
            max_decode_req_num=int(spec.max_decode_req_num) * instance_count,
            instance_count=instance_count,
            policy=instance_policy,
        )
        for name, spec in DECODE_POOLS.items()
    }


def load_prefill_profiles():
    return {
        name: load_ttft_profile(profile_path(spec.machine, "ttft"))
        for name, spec in PREFILL_POOLS.items()
    }


def load_decode_profiles():
    return {
        name: load_tpot_profile(profile_path(spec.machine, "tpot"))
        for name, spec in DECODE_POOLS.items()
    }


def normalized_prefill_loads(prefill_pools, now_ms: float) -> Dict[str, float]:
    return {
        name: sum(
            req.remaining_tokens
            for inst in pool.instances
            for req in inst.queue
        ) / max(1.0, PREFILL_POOLS[name].max_prompt_throughput * len(pool.instances))
        for name, pool in prefill_pools.items()
    }


def normalized_decode_loads(decode_pools) -> Dict[str, float]:
    return {
        name: sum(
            len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
            for inst in pool.instances
        ) / max(1.0, DECODE_POOLS[name].max_decode_req_num * len(pool.instances))
        for name, pool in decode_pools.items()
    }


def simulate(args: argparse.Namespace) -> Dict:
    """薄封装：使用 BanditEnv 执行仿真，保留所有原有策略的结果不变。"""
    from ..rl.env_adapter import run_simulation
    return run_simulation(args)


def print_summary(result: Dict) -> None:
    print("\nJoint Controller/Instance Simulation")
    print("=" * 100)
    print(f"simulation_mode: {result.get('simulation_mode')}")
    print(f"policy: {result['policy']}, instance_policy: {result['instance_policy']}")
    print(f"requests: {result['requests']}, arrival_mode: {result['arrival_mode']}, qps: {result['qps']}")
    print(f"slo_attainment: {result['slo_attainment']}")
    print(f"goodput_requests_per_second: {result['goodput_requests_per_second']:.3f}")
    if result.get("distserve"):
        distserve = result["distserve"]
        print(
            "distserve: "
            f"mode={distserve['mode']}, "
            f"prefill_max_num_batched_tokens={distserve['prefill_max_num_batched_tokens']}"
        )
    print(f"latency: {result['latency']}")
    print("-" * 100)
    print("Pair counts:")
    for key, value in sorted(result["pair_counts"].items(), key=lambda item: item[1], reverse=True):
        print(f"  {key}: {value}")
    print("Instance utilization:")
    for key, value in sorted(result["instance_utilization"].items()):
        print(f"  {key}: {value * 100:.2f}%")
    print("Network:")
    for key, value in sorted(result["network"].items()):
        print(f"  {key}: {value['gib']:.3f} GiB, avg={value['avg_mbps']:.3f} Mbps, util={value['utilization_percent']:.3f}%")
    print(f"decode_steps: {result['decode_steps']}")
    print("=" * 100)


def build_comparison_result(args: argparse.Namespace) -> Dict:
    runs = {}
    comparison = {}
    for policy in POLICIES:
        policy_args = copy.copy(args)
        policy_args.policy = policy
        policy_args.compare_all = False
        runs[policy] = simulate(policy_args)
        comparison[policy] = comparison_metrics(runs[policy])
    return {
        "comparison_mode": True,
        "policies": list(POLICIES),
        "runs": runs,
        "comparison": comparison,
    }


def print_comparison_summary(result: Dict) -> None:
    print("\nJoint Controller/Instance Simulation Comparison")
    print("=" * 145)
    header = (
        f"{'policy':<18} {'TTFT':>7} {'TPOT':>7} {'E2E':>7} {'ALL':>7} {'goodput':>9} "
        f"{'TTFT_p95':>10} {'TPOT_p95':>10} {'E2E_p95':>10} "
        f"{'net_cv':>8} {'max_net%':>9} {'pre_cv':>8} {'dec_cv':>8} {'max_inst%':>10}"
    )
    print(header)
    print("-" * 145)
    for policy in result["policies"]:
        metrics = result["comparison"][policy]
        print(
            f"{policy:<18} "
            f"{metrics['ttft_slo']:>7.3f} {metrics['tpot_slo']:>7.3f} {metrics['e2e_slo']:>7.3f} "
            f"{metrics['all_slo']:>7.3f} {metrics['goodput_requests_per_second']:>9.3f} "
            f"{metrics['ttft_p95_ms']:>10.2f} {metrics['tpot_p95_ms']:>10.2f} {metrics['e2e_p95_ms']:>10.2f} "
            f"{metrics['network_util_cv']:>8.3f} {metrics['network_max_util_percent']:>9.3f} "
            f"{metrics['prefill_instance_util_cv']:>8.3f} {metrics['decode_instance_util_cv']:>8.3f} "
            f"{metrics['instance_max_util_percent']:>10.2f}"
        )
    print("=" * 145)


def save_comparison_png(result: Dict, output_path: Path) -> Path:
    mpl_config_dir = output_path.parent / ".matplotlib"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_dir))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = result["policies"]
    comparison = result["comparison"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#72b7b2", "#e45756"]

    fig, axes = plt.subplots(2, 3, figsize=(19, 10), dpi=160)
    fig.suptitle("Joint Controller/Instance Baseline Comparison", fontsize=15, fontweight="bold")

    def grouped_bars(ax, groups, metric_names, title, ylabel):
        width = min(0.8 / max(1, len(policies)), 0.22)
        x_positions = list(range(len(metric_names)))
        for offset, policy in enumerate(policies):
            values = [comparison[policy][name] for name in metric_names]
            center = (len(policies) - 1) / 2.0
            xs = [x + (offset - center) * width for x in x_positions]
            ax.bar(xs, values, width=width, label=policy, color=colors[offset % len(colors)])
        ax.set_xticks(x_positions)
        ax.set_xticklabels(groups)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    grouped_bars(
        axes[0][0],
        ["TTFT", "TPOT", "E2E", "ALL"],
        ["ttft_slo", "tpot_slo", "e2e_slo", "all_slo"],
        "SLO Attainment",
        "ratio",
    )
    axes[0][0].set_ylim(0.0, 1.05)

    grouped_bars(
        axes[0][1],
        ["TTFT p95", "TTFT p99", "TPOT p95", "TPOT p99", "E2E p95", "E2E p99"],
        ["ttft_p95_ms", "ttft_p99_ms", "tpot_p95_ms", "tpot_p99_ms", "e2e_p95_ms", "e2e_p99_ms"],
        "Latency Tail",
        "ms",
    )

    grouped_bars(
        axes[0][2],
        ["Goodput"],
        ["goodput_requests_per_second"],
        "Fixed-workload Goodput",
        "requests/s",
    )

    grouped_bars(
        axes[1][0],
        ["Net util CV", "Max link util %"],
        ["network_util_cv", "network_max_util_percent"],
        "Network Load Balance",
        "CV / percent",
    )

    grouped_bars(
        axes[1][1],
        ["Decode util CV", "Max util %"],
        ["decode_instance_util_cv", "instance_max_util_percent"],
        "Decode Instance Load Balance",
        "CV / percent",
    )

    grouped_bars(
        axes[1][2],
        ["Cross pair ratio"],
        ["cross_pair_ratio"],
        "Cross-machine Routing",
        "ratio",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png")
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint controller/gateway/vLLM batching simulation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--scenario", choices=["dynamic", "burst"], default="dynamic")
    parser.add_argument("--policy", choices=POLICIES + ("learned_scorer",), default="pso_slo")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="learned_scorer 的模型权重路径，默认 checkpoints/latest.pt",
    )
    parser.add_argument("--compare-all", action="store_true")
    parser.add_argument("--qps", type=float, default=200)
    parser.add_argument("--time-scale", type=float, default=None)
    # 默认值统一取自 controller/slo_config.py，可由命令行临时覆盖
    parser.add_argument("--slo-ttft-ms", type=float, default=SLO_TTFT_MS)
    parser.add_argument("--slo-tpot-ms", type=float, default=40.0)
    parser.add_argument("--slo-e2e-ms", type=float, default=21500.0)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument(
        "--distserve-prefill-batch-tokens",
        type=int,
        default=2048,
        help="DistServe gateway FCFS logical-batch limit L_m (independent of vLLM batching).",
    )
    parser.add_argument("--local-bandwidth-mbps", type=float, default=20000.0)
    parser.add_argument("--cross-bandwidth-mbps", type=float, default=1000.0)
    parser.add_argument("--compress-factor", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--figure-output", type=Path, default=DEFAULT_COMPARISON_FIGURE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.compare_all:
        result = build_comparison_result(args)
        print_comparison_summary(result)
        if args.figure_output:
            figure_path = save_comparison_png(result, args.figure_output)
            print(f"wrote figure: {figure_path}")
        if args.output_json == DEFAULT_RESULT:
            args.output_json = DEFAULT_COMPARISON_RESULT
    else:
        result = simulate(args)
        print_summary(result)
    if args.output_json:
        write_json(args.output_json, result)
        print(f"wrote: {args.output_json}")


if __name__ == "__main__":
    main()
