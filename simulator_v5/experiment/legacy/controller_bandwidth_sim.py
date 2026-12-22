"""Offline controller scheduling simulation for P/D pair bandwidth usage.

Replays BurstGPT requests against the built-in topology. 该模块原为
``env/topology.py`` 的离线仿真部分，仅作旧代分析工具保留，不参与在线仿真。
"""
from __future__ import annotations

import argparse
import bisect
import csv
import heapq
import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Tuple

from ...controller.primary.pso import scheduler_fitness
from ...env.network import is_local_pair, link_bandwidth_mbps, network_time_ms
from ...env.topology import (
    DECODE_POOLS,
    DEFAULT_DATASET,
    PREFILL_POOLS,
    QWEN25_7B_KV_BYTES_PER_TOKEN,
    clamp,
)


@dataclass
class SimulationResult:
    scenario: str
    arrival_mode: str
    qps: Optional[float]
    dataset: str
    processed_requests: int
    timestamp_start: Optional[float]
    timestamp_end: Optional[float]
    simulated_duration_s: float
    local_bandwidth_mbps: float
    cross_bandwidth_mbps: float
    pair_counts: Dict[str, int]
    pair_request_percent: Dict[str, float]
    pair_kv_gib: Dict[str, float]
    local_requests: int
    cross_requests: int
    local_request_percent: float
    cross_request_percent: float
    local_kv_gib: float
    cross_kv_gib: float
    cross_avg_mbps: float
    cross_avg_utilization_percent: float


class RequestRanker:
    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self.history_queue: deque[int] = deque()
        self.sorted_values: List[int] = []

    def get_rank_after_update(self, value: int) -> float:
        if len(self.history_queue) >= self.window_size:
            old_value = self.history_queue.popleft()
            idx = bisect.bisect_left(self.sorted_values, old_value)
            if idx < len(self.sorted_values) and self.sorted_values[idx] == old_value:
                self.sorted_values.pop(idx)

        self.history_queue.append(value)
        bisect.insort(self.sorted_values, value)
        if not self.sorted_values:
            return 0.5
        idx = bisect.bisect_left(self.sorted_values, value)
        return clamp(idx / len(self.sorted_values), 0.01, 0.99)


def choose_pair(
    request_rank: float,
    token_length: int,
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    network_loads: Dict[Tuple[str, str], float],
    local_bandwidth_mbps: float,
    cross_bandwidth_mbps: float,
    compress_factor: float,
) -> Tuple[str, str, float]:
    best: Optional[Tuple[float, str, str]] = None
    for prefill_name in PREFILL_POOLS:
        for decode_name in DECODE_POOLS:
            score = scheduler_fitness(
                request_rank,
                token_length,
                prefill_name,
                decode_name,
                prefill_loads,
                decode_loads,
                network_loads,
                local_bandwidth_mbps,
                cross_bandwidth_mbps,
                compress_factor,
            )
            if best is None or score < best[0]:
                best = (score, prefill_name, decode_name)
    assert best is not None
    score, prefill_name, decode_name = best
    return prefill_name, decode_name, score


def iter_requests(dataset: Path, limit: Optional[int]) -> Iterable[Tuple[int, int, int, int]]:
    with dataset.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            if limit is not None and index > limit:
                break
            timestamp = int(float(row["Timestamp"]))
            request_tokens = max(1, int(float(row["Request tokens"])))
            response_tokens = max(1, int(float(row["Response tokens"])))
            yield index, timestamp, request_tokens, response_tokens


def simulate(
    dataset: Path,
    limit: Optional[int],
    scenario: str,
    time_scale: float,
    local_bandwidth_mbps: float,
    cross_bandwidth_mbps: float,
    compress_factor: float,
    decode_tokens_per_second: float,
    qps: Optional[float],
) -> SimulationResult:
    dynamic = scenario in {"dynamic", "burst"}
    arrival_mode = "fixed_qps" if qps is not None else "dataset_timestamp"
    ranker = RequestRanker()

    pair_counts: Counter[Tuple[str, str]] = Counter()
    pair_kv_bytes: DefaultDict[Tuple[str, str], float] = defaultdict(float)
    prefill_active: Counter[str] = Counter()
    decode_active: Counter[str] = Counter()
    network_active_bytes: DefaultDict[Tuple[str, str], float] = defaultdict(float)
    prefill_heap: List[Tuple[float, str]] = []
    decode_heap: List[Tuple[float, str]] = []
    network_heap: List[Tuple[float, Tuple[str, str], float]] = []

    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    processed_requests = 0

    for request_index, timestamp, request_tokens, response_tokens in iter_requests(dataset, limit):
        if qps is not None:
            scaled_time = (request_index - 1) / qps
        else:
            scaled_time = timestamp / time_scale
        if timestamp_start is None:
            timestamp_start = scaled_time
        timestamp_end = scaled_time

        if dynamic:
            while prefill_heap and prefill_heap[0][0] <= scaled_time:
                _, prefill_name = heapq.heappop(prefill_heap)
                prefill_active[prefill_name] -= 1
            while decode_heap and decode_heap[0][0] <= scaled_time:
                _, decode_name = heapq.heappop(decode_heap)
                decode_active[decode_name] -= 1
            while network_heap and network_heap[0][0] <= scaled_time:
                _, pair_key, active_bytes = heapq.heappop(network_heap)
                network_active_bytes[pair_key] -= active_bytes

            prefill_loads = {
                name: prefill_active[name] / max(1.0, spec.max_prompt_throughput / 1000.0)
                for name, spec in PREFILL_POOLS.items()
            }
            decode_loads = {
                name: decode_active[name] / max(1.0, spec.max_decode_req_num)
                for name, spec in DECODE_POOLS.items()
            }
            network_loads = {}
            for prefill_name in PREFILL_POOLS:
                for decode_name in DECODE_POOLS:
                    bandwidth = link_bandwidth_mbps(
                        prefill_name,
                        decode_name,
                        local_bandwidth_mbps,
                        cross_bandwidth_mbps,
                    )
                    bytes_per_second = bandwidth * 1_000_000.0 / 8.0
                    network_loads[(prefill_name, decode_name)] = (
                        network_active_bytes[(prefill_name, decode_name)] / bytes_per_second
                        if bytes_per_second > 0
                        else 1.0
                    )
        else:
            prefill_loads = {name: 0.0 for name in PREFILL_POOLS}
            decode_loads = {name: 0.0 for name in DECODE_POOLS}
            network_loads = {
                (prefill_name, decode_name): 0.0
                for prefill_name in PREFILL_POOLS
                for decode_name in DECODE_POOLS
            }

        request_rank = ranker.get_rank_after_update(request_tokens)
        prefill_name, decode_name, _ = choose_pair(
            request_rank,
            request_tokens,
            prefill_loads,
            decode_loads,
            network_loads,
            local_bandwidth_mbps,
            cross_bandwidth_mbps,
            compress_factor,
        )

        pair_key = (prefill_name, decode_name)
        kv_bytes = request_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * compress_factor
        pair_counts[pair_key] += 1
        pair_kv_bytes[pair_key] += kv_bytes
        processed_requests += 1

        if dynamic:
            prefill_duration = request_tokens / PREFILL_POOLS[prefill_name].max_prompt_throughput
            decode_duration = response_tokens / max(decode_tokens_per_second, 1e-9)
            transfer_duration = network_time_ms(
                request_tokens,
                prefill_name,
                decode_name,
                local_bandwidth_mbps,
                cross_bandwidth_mbps,
                compress_factor,
            ) / 1000.0
            heapq.heappush(prefill_heap, (scaled_time + prefill_duration, prefill_name))
            heapq.heappush(decode_heap, (scaled_time + decode_duration, decode_name))
            heapq.heappush(network_heap, (scaled_time + transfer_duration, pair_key, kv_bytes))
            prefill_active[prefill_name] += 1
            decode_active[decode_name] += 1
            network_active_bytes[pair_key] += kv_bytes

    total = max(processed_requests, 1)
    local_requests = 0
    cross_requests = 0
    local_kv_bytes = 0.0
    cross_kv_bytes = 0.0
    for pair_key, count in pair_counts.items():
        kv_bytes = pair_kv_bytes[pair_key]
        if is_local_pair(*pair_key):
            local_requests += count
            local_kv_bytes += kv_bytes
        else:
            cross_requests += count
            cross_kv_bytes += kv_bytes

    simulated_duration_s = max(0.0, (timestamp_end or 0.0) - (timestamp_start or 0.0))
    cross_avg_mbps = (
        (cross_kv_bytes * 8.0) / (simulated_duration_s * 1_000_000.0)
        if simulated_duration_s > 0
        else 0.0
    )
    pair_counts_str = {f"{p}->{d}": count for (p, d), count in sorted(pair_counts.items())}
    pair_request_percent = {key: (value / total) * 100.0 for key, value in pair_counts_str.items()}
    pair_kv_gib = {
        f"{p}->{d}": pair_kv_bytes[(p, d)] / (1024.0**3)
        for p, d in sorted(pair_kv_bytes)
    }

    return SimulationResult(
        scenario=scenario,
        arrival_mode=arrival_mode,
        qps=qps,
        dataset=str(dataset),
        processed_requests=processed_requests,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        simulated_duration_s=simulated_duration_s,
        local_bandwidth_mbps=local_bandwidth_mbps,
        cross_bandwidth_mbps=cross_bandwidth_mbps,
        pair_counts=pair_counts_str,
        pair_request_percent=pair_request_percent,
        pair_kv_gib=pair_kv_gib,
        local_requests=local_requests,
        cross_requests=cross_requests,
        local_request_percent=(local_requests / total) * 100.0,
        cross_request_percent=(cross_requests / total) * 100.0,
        local_kv_gib=local_kv_bytes / (1024.0**3),
        cross_kv_gib=cross_kv_bytes / (1024.0**3),
        cross_avg_mbps=cross_avg_mbps,
        cross_avg_utilization_percent=(cross_avg_mbps / cross_bandwidth_mbps) * 100.0
        if cross_bandwidth_mbps > 0
        else 0.0,
    )


def print_result(result: SimulationResult) -> None:
    print()
    print("Controller Bandwidth Simulation")
    print("=" * 88)
    print(f"scenario: {result.scenario}")
    print(f"arrival_mode: {result.arrival_mode}")
    print(f"qps: {result.qps if result.qps is not None else 'N/A'}")
    print(f"dataset: {result.dataset}")
    print(f"processed_requests: {result.processed_requests}")
    print(f"simulated_duration_s: {result.simulated_duration_s:.2f}")
    print(f"local_bandwidth_mbps: {result.local_bandwidth_mbps:.2f}")
    print(f"cross_bandwidth_mbps: {result.cross_bandwidth_mbps:.2f}")
    print("-" * 88)
    print(f"{'pair':<10} {'requests':>12} {'req_%':>10} {'kv_GiB':>14}")
    print("-" * 88)
    for pair_name, count in sorted(result.pair_counts.items(), key=lambda item: item[1], reverse=True):
        print(
            f"{pair_name:<10} {count:>12} "
            f"{result.pair_request_percent[pair_name]:>9.2f}% "
            f"{result.pair_kv_gib[pair_name]:>14.2f}"
        )
    print("-" * 88)
    print(
        f"local: requests={result.local_requests} "
        f"({result.local_request_percent:.2f}%), kv={result.local_kv_gib:.2f} GiB"
    )
    print(
        f"cross: requests={result.cross_requests} "
        f"({result.cross_request_percent:.2f}%), kv={result.cross_kv_gib:.2f} GiB"
    )
    print(
        f"cross_avg_mbps={result.cross_avg_mbps:.2f}, "
        f"cross_avg_utilization={result.cross_avg_utilization_percent:.2f}%"
    )
    print("=" * 88)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate controller P/D scheduling bandwidth usage.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=200000)
    parser.add_argument("--scenario", choices=["static", "dynamic", "burst"], default="dynamic")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=None,
        help="Timestamp compression factor. Defaults to 1 for dynamic and 100 for burst.",
    )
    parser.add_argument("--local-bandwidth-mbps", type=float, default=20000.0)
    parser.add_argument("--cross-bandwidth-mbps", type=float, default=1000.0)
    parser.add_argument("--compress-factor", type=float, default=1.0)
    parser.add_argument("--decode-tokens-per-second", type=float, default=20.0)
    parser.add_argument(
        "--qps",
        type=float,
        default=200,
        help="Replay requests at a fixed QPS while preserving BurstGPT token distribution.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.time_scale is None:
        time_scale = 100.0 if args.scenario == "burst" else 1.0
    else:
        time_scale = max(args.time_scale, 1e-9)
    qps = None if args.qps is None else max(args.qps, 1e-9)

    result = simulate(
        dataset=args.dataset,
        limit=args.limit,
        scenario=args.scenario,
        time_scale=time_scale,
        local_bandwidth_mbps=args.local_bandwidth_mbps,
        cross_bandwidth_mbps=args.cross_bandwidth_mbps,
        compress_factor=args.compress_factor,
        decode_tokens_per_second=args.decode_tokens_per_second,
        qps=qps,
    )
    print_result(result)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(asdict(result), handle, ensure_ascii=False, indent=2)
        print(f"wrote: {args.output_json}")


if __name__ == "__main__":
    main()
