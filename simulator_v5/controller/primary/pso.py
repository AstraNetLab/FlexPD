"""PSO 一级调度：按容量/负载/链路评分在当前所有 (P, D) 池中选最优。"""
from __future__ import annotations

import argparse
from typing import Dict, Optional, Sequence, Tuple

from ...env.network import network_time_ms
from ...env.topology import DECODE_POOLS, DECODE_RANKS, PREFILL_POOLS, PREFILL_RANKS, clamp


def capacity_loss(capacity_rank: float, request_rank: float) -> float:
    diff = clamp(capacity_rank) - clamp(request_rank)
    if diff >= 0:
        return clamp(0.5 * diff)
    return clamp(abs(diff))


def scheduler_fitness(
    request_rank: float,
    token_length: int,
    prefill_name: str,
    decode_name: str,
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    network_loads: Dict[Tuple[str, str], float],
    local_bandwidth_mbps: float,
    cross_bandwidth_mbps: float,
    compress_factor: float,
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    prefill_ranks: Optional[Dict[str, float]] = None,
    decode_ranks: Optional[Dict[str, float]] = None,
) -> float:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    p_ranks = prefill_ranks if prefill_ranks is not None else PREFILL_RANKS
    d_ranks = decode_ranks if decode_ranks is not None else DECODE_RANKS
    net_times = [
        network_time_ms(token_length, p_name, d_name, local_bandwidth_mbps, cross_bandwidth_mbps, compress_factor)
        for p_name in p_names
        for d_name in d_names
    ]
    min_net_time = min(net_times)
    max_net_time = max(net_times)

    selected_net_time = network_time_ms(
        token_length,
        prefill_name,
        decode_name,
        local_bandwidth_mbps,
        cross_bandwidth_mbps,
        compress_factor,
    )
    denominator = max_net_time - min_net_time
    net_time_loss = 0.0 if denominator <= 1e-9 else (selected_net_time - min_net_time) / denominator
    net_load = clamp(network_loads.get((prefill_name, decode_name), 0.0))
    network_loss = clamp(0.5 * clamp(net_time_loss) + 0.5 * net_load)

    ability_loss = (
        capacity_loss(p_ranks[prefill_name], request_rank)
        + capacity_loss(d_ranks[decode_name], request_rank)
    ) / 2.0
    load_loss = (
        clamp(prefill_loads.get(prefill_name, 0.0))
        + clamp(decode_loads.get(decode_name, 0.0))
        + net_load
    ) / 3.0
    return (0.45 * ability_loss) + (0.10 * network_loss) + (0.45 * load_loss)


def select_pair_pso(
    req_rank: float,
    prompt_tokens: int,
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    network_loads: Dict[Tuple[str, str], float],
    args: argparse.Namespace,
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    prefill_ranks: Optional[Dict[str, float]] = None,
    decode_ranks: Optional[Dict[str, float]] = None,
) -> Tuple[str, str]:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    best = None
    for p_name in p_names:
        for d_name in d_names:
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
                prefill_names=p_names,
                decode_names=d_names,
                prefill_ranks=prefill_ranks,
                decode_ranks=decode_ranks,
            )
            if best is None or score < best[0]:
                best = (score, p_name, d_name)
    assert best is not None
    return best[1], best[2]
