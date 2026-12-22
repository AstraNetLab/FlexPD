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

try:
    from .controller_bandwidth_simulation import (
        DECODE_POOLS,
        DECODE_RANKS,
        DEFAULT_DATASET,
        PREFILL_POOLS,
        PREFILL_RANKS,
        QWEN25_7B_KV_BYTES_PER_TOKEN,
        adaptive_variance_fitness,
        clamp,
        is_local_pair,
        link_bandwidth_mbps,
        scheduler_fitness,
    )
    from ..gateway.slo_instance_scheduler import (
        SLOAwareDecodePoolSimulator,
        SLOAwarePrefillPoolSimulator,
        load_tpot_profile,
        load_ttft_profile,
    )
    from .slo_config import SLO_TTFT_MS
except ImportError:
    from controller_bandwidth_simulation import (
        DECODE_POOLS,
        DECODE_RANKS,
        DEFAULT_DATASET,
        PREFILL_POOLS,
        PREFILL_RANKS,
        QWEN25_7B_KV_BYTES_PER_TOKEN,
        adaptive_variance_fitness,
        clamp,
        is_local_pair,
        link_bandwidth_mbps,
        scheduler_fitness,
    )
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from gateway.slo_instance_scheduler import (  # type: ignore
        SLOAwareDecodePoolSimulator,
        SLOAwarePrefillPoolSimulator,
        load_tpot_profile,
        load_ttft_profile,
    )
    from slo_config import SLO_TTFT_MS  # type: ignore


PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profile"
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


@dataclass
class RequestRecord:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    response_tokens: int
    prefill_pool: str
    decode_pool: str
    prefill_instance: str
    decode_instance: str
    prefill_done_ms: float
    kv_done_ms: float
    decode_done_ms: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    ttft_met: bool
    tpot_met: bool
    e2e_met: bool
    all_slo_met: bool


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


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def stats(values: List[float]) -> Dict[str, float]:
    return {
        "avg": mean(values) if values else 0.0,
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def profile_path(machine: str, kind: str) -> Path:
    if kind == "ttft":
        return PROFILE_ROOT / f"profile_{machine}" / "TTFT_predictor" / "artifacts" / "prefill_ttft_regressor.pkl"
    return PROFILE_ROOT / f"profile_{machine}" / "TPOT_predictor" / "artifacts" / "decode_tpot_regressor.pkl"


def iter_dataset(dataset: Path, limit: Optional[int], qps: Optional[float], time_scale: float):
    try:
        from ..dataset.request_workload import read_workload_rows
    except ImportError:
        import sys
        sys.path.append(str(Path(__file__).resolve().parents[1]))
        from dataset.request_workload import read_workload_rows  # type: ignore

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
    """返回 (prefill 二级策略, decode 二级策略)。

    prefill_override / decode_override 用于组合矩阵测试：一级策略决定 P/D 池的选择，
    二级策略单独指定，从而可以交叉对比不同一级与二级调度组合。
    """
    if policy == "pso_slo":
        prefill_policy, decode_policy = "slo_aware", "slo_aware"
    elif policy == "adaptive_variance":
        prefill_policy, decode_policy = "slo_aware", "slo_aware_least_load_safe"
    elif policy in ("round_robin", "least_load"):
        prefill_policy, decode_policy = policy, policy
    elif policy == "global_pair_round_robin":
        # 全实例配对轮询：在 (P 实例, D 实例) 全组合上轮询，池内选择被绕过，
        # 这里的实例策略只用于池对象初始化，不会真正参与选择。
        prefill_policy, decode_policy = "round_robin", "round_robin"
    elif policy in ("distserve", "distserve_batched", "distserve_flat"):
        # DistServe performs global instance selection in the gateway simulation.
        prefill_policy, decode_policy = "slo_aware", "slo_aware"
    elif policy == "learned_scorer":
        # 学习型一级调度：二级默认与 pso_slo 对齐为 slo_aware，保证对比公平
        prefill_policy, decode_policy = "slo_aware", "slo_aware"
    elif policy == "max_compute":
        # 最大算力一级调度：二级默认与 pso_slo 对齐
        prefill_policy, decode_policy = "slo_aware", "slo_aware"
    else:
        raise ValueError(f"unknown policy: {policy}")
    return (
        prefill_override or prefill_policy,
        decode_override or decode_policy,
    )


def take_distserve_prefill_batch(pending: deque, max_batch_tokens: int) -> List[Dict]:
    """Pop one FCFS DistServe logical batch from the gateway queue.

    A head request whose prompt is at least L_m runs alone. Otherwise requests
    are admitted in arrival order until the next one would exceed L_m.
    """
    if not pending:
        return []
    limit = max(1, int(max_batch_tokens))
    first_tokens = int(pending[0]["prompt_tokens"])
    if first_tokens >= limit:
        return [pending.popleft()]
    batch: List[Dict] = []
    total_tokens = 0
    while pending:
        next_tokens = int(pending[0]["prompt_tokens"])
        if batch and total_tokens + next_tokens > limit:
            break
        batch.append(pending.popleft())
        total_tokens += next_tokens
        if total_tokens >= limit:
            break
    return batch


def select_distserve_prefill_instance(prefill_pools) -> Tuple[str, str]:
    candidates = (
        (instance.effective_request_load(), instance.instance_id, pool_name)
        for pool_name, pool in prefill_pools.items()
        for instance in pool.instances
    )
    _load, instance_id, pool_name = min(candidates)
    return pool_name, instance_id


def select_distserve_decode_instance(decode_pools) -> Tuple[str, str]:
    candidates = (
        (instance.effective_request_load(), instance.instance_id, pool_name)
        for pool_name, pool in decode_pools.items()
        for instance in pool.instances
    )
    _load, instance_id, pool_name = min(candidates)
    return pool_name, instance_id


def select_distserve_prefill_instance_token_jsq(
    prefill_pools, cursor: int = 0,
) -> Tuple[str, str, int]:
    """复刻 distserve.py 的 Prefill JSQ：按在途 prompt token 总数最小选实例，并列轮询。

    主脚本用 ``inflight_tokens``（已派发但 prefill 未返回的 prompt token 之和），
    这里用实例队列中未完成请求的 prompt_tokens 之和等价表示。
    """
    candidates = []
    for pool_name, pool in prefill_pools.items():
        for instance in pool.instances:
            inflight_tokens = sum(
                max(0, int(req.prompt_tokens)) for req in instance.queue
            ) + int(getattr(instance, "inflight_kv_tokens", 0))
            candidates.append((inflight_tokens, pool_name, instance.instance_id))
    best = min(item[0] for item in candidates)
    ties = [item for item in candidates if item[0] == best]
    # 与主脚本一致：先自增游标再取，len==1 时恒为 0
    cursor = (cursor + 1) % len(ties)
    return ties[cursor][1], ties[cursor][2], cursor


def select_distserve_decode_instance_gen_tps(
    decode_pools, now_ms: float, cursor: int = 0,
) -> Tuple[str, str, int]:
    """复刻 distserve.py 的 Decode 选择：gen_tps 升序，无数据视为 inf，再用 active 兜底。

    主脚本用 /metrics 的 3s 滑动窗口 gen_tps，并列时先比 active 再轮询；
    这里由 DecodeInstanceState.gen_tps_at 复刻同样的采样与窗口语义。
    """
    candidates = []
    for pool_name, pool in decode_pools.items():
        for instance in pool.instances:
            tps = instance.gen_tps_at(now_ms)
            score = float("inf") if tps is None else tps
            candidates.append(
                (score, instance.effective_request_load(), pool_name, instance.instance_id)
            )
    candidates.sort(key=lambda item: (item[0], item[1]))
    best_tps, best_active = candidates[0][0], candidates[0][1]
    ties = [item for item in candidates if item[0] == best_tps and item[1] == best_active]
    cursor = (cursor + 1) % len(ties)
    _, _, pool_name, instance_id = ties[cursor]
    return pool_name, instance_id, cursor


def build_prefill_pools(max_num_batched_tokens: int, instance_policy: str):
    return {
        name: SLOAwarePrefillPoolSimulator(
            name,
            load_ttft_profile(profile_path(spec.machine, "ttft")),
            instance_count=2,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=instance_policy,
        )
        for name, spec in PREFILL_POOLS.items()
    }


def build_decode_pools(instance_policy: str):
    return {
        name: SLOAwareDecodePoolSimulator(
            name,
            load_tpot_profile(profile_path(spec.machine, "tpot")),
            max_decode_req_num=int(spec.max_decode_req_num),
            instance_count=2,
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
        ) / max(1.0, PREFILL_POOLS[name].max_prompt_throughput)
        for name, pool in prefill_pools.items()
    }


def normalized_decode_loads(decode_pools) -> Dict[str, float]:
    return {
        name: sum(
            len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
            for inst in pool.instances
        ) / max(1.0, DECODE_POOLS[name].max_decode_req_num)
        for name, pool in decode_pools.items()
    }


def select_pair_pso(
    req_rank: float,
    prompt_tokens: int,
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    network_loads: Dict[Tuple[str, str], float],
    args: argparse.Namespace,
) -> Tuple[str, str]:
    best = None
    for p_name in PREFILL_POOLS:
        for d_name in DECODE_POOLS:
            score = scheduler_fitness(
                req_rank,
                prompt_tokens,
                p_name,
                d_name,
                prefill_loads,
                decode_loads,
                network_loads,
                args.local_bandwidth_mbps,
                args.cross_bandwidth_mbps,
                args.compress_factor,
            )
            if best is None or score < best[0]:
                best = (score, p_name, d_name)
    assert best is not None
    return best[1], best[2]


def select_pair_round_robin(rr_index: int) -> Tuple[str, str, int]:
    pairs = [(p_name, d_name) for p_name in PREFILL_POOLS for d_name in DECODE_POOLS]
    p_name, d_name = pairs[rr_index % len(pairs)]
    return p_name, d_name, rr_index + 1


def select_pair_least_load(prefill_loads: Dict[str, float], decode_loads: Dict[str, float]) -> Tuple[str, str]:
    p_name = min(PREFILL_POOLS, key=lambda name: (prefill_loads.get(name, 0.0), name))
    d_name = min(DECODE_POOLS, key=lambda name: (decode_loads.get(name, 0.0), name))
    return p_name, d_name


def select_pair_max_compute() -> Tuple[str, str]:
    """最大算力基线：P 选 flops 最大的池，D 选内存带宽最大的池。"""
    p_name = max(PREFILL_POOLS, key=lambda name: (PREFILL_POOLS[name].flops, name))
    d_name = max(DECODE_POOLS, key=lambda name: (DECODE_POOLS[name].mem_bandwidth, name))
    return p_name, d_name


def estimate_prefill_time_ms(prefill_profiles, p_name: str, prompt_tokens: int) -> float:
    return prefill_profiles[p_name].predict_ms(prompt_tokens)


def estimate_decode_batch_size(decode_pools, d_name: str) -> int:
    pool = decode_pools[d_name]
    running_reqs = sum(
        len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
        for inst in pool.instances
    )
    instance_count = max(1, len(pool.instances))
    return max(1, ceil((running_reqs + 1) / instance_count))


def estimate_decode_time_ms(
    decode_profiles,
    decode_pools,
    d_name: str,
    prompt_tokens: int,
    response_tokens: int,
) -> float:
    batch_size = estimate_decode_batch_size(decode_pools, d_name)
    step_ms = decode_profiles[d_name].predict_step_ms(batch_size=batch_size, context_len=prompt_tokens)
    return max(1, int(response_tokens)) * step_ms


def select_pair_adaptive_variance(
    req_rank: float,
    decode_req_rank: float,
    prompt_tokens: int,
    response_tokens: int,
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    network_loads: Dict[Tuple[str, str], float],
    prefill_profiles,
    decode_profiles,
    decode_pools,
    args: argparse.Namespace,
) -> Tuple[str, str]:
    best = None
    for p_name in PREFILL_POOLS:
        prefill_time_ms = estimate_prefill_time_ms(prefill_profiles, p_name, prompt_tokens)
        for d_name in DECODE_POOLS:
            decode_time_ms = estimate_decode_time_ms(
                decode_profiles,
                decode_pools,
                d_name,
                prompt_tokens,
                response_tokens,
            )
            score = adaptive_variance_fitness(
                req_rank,
                prompt_tokens,
                p_name,
                d_name,
                prefill_loads,
                decode_loads,
                network_loads,
                args.local_bandwidth_mbps,
                args.cross_bandwidth_mbps,
                args.compress_factor,
                prefill_time_ms,
                decode_time_ms,
                decode_request_rank=decode_req_rank,
            )
            if best is None or score < best[0]:
                best = (score, p_name, d_name)
    assert best is not None
    return best[1], best[2]


def simulate(args: argparse.Namespace) -> Dict:
    """薄封装：使用 BanditEnv 执行仿真，保留所有原有策略的结果不变。"""
    try:
        from .rl_env import BanditEnv
    except ImportError:
        from rl_env import BanditEnv
    env = BanditEnv()
    env.reset(args=args)
    while not env.done:
        env.step()
    return env.get_result()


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

    def coefficient_of_variation(values: List[float]) -> float:
        if not values:
            return 0.0
        avg = mean(values)
        if avg <= 0.0:
            return 0.0
        variance = sum((value - avg) ** 2 for value in values) / len(values)
        return (variance ** 0.5) / avg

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
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"wrote: {args.output_json}")


if __name__ == "__main__":
    main()
