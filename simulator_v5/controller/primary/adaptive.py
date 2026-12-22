"""自适应方差一级调度：按预测时延加权的容量损失 + 负载方差选择 (P, D)。"""
from __future__ import annotations

import argparse
from math import ceil
from typing import Dict, List, Optional, Sequence, Tuple

from ...env.network import network_time_ms
from ...env.topology import (
    DECODE_POOLS,
    DECODE_RANKS,
    PREFILL_POOLS,
    PREFILL_RANKS,
    clamp,
)
from .pso import capacity_loss


def _variance(values: List[float]) -> float:
    if not values:
        return 0.0
    avg = sum(values) / len(values)
    return sum((value - avg) ** 2 for value in values) / len(values)


def adaptive_variance_fitness(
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
    prefill_time_ms: float,
    decode_time_ms: float,
    decode_request_rank: Optional[float] = None,
    ability_weight: float = 0.5,
    load_weight: float = 0.5,
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    prefill_ranks: Optional[Dict[str, float]] = None,
    decode_ranks: Optional[Dict[str, float]] = None,
    prefill_specs: Optional[Dict] = None,
    decode_specs: Optional[Dict] = None,
) -> float:
    """Dynamic ability mismatch plus variance-based workload imbalance.

    Smaller is better. Prefill/decode time estimates are supplied by the caller
    so the online joint simulator can use its TTFT/TPOT profiles.
    """
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    p_ranks = prefill_ranks if prefill_ranks is not None else PREFILL_RANKS
    d_ranks = decode_ranks if decode_ranks is not None else DECODE_RANKS
    p_specs = prefill_specs if prefill_specs is not None else PREFILL_POOLS
    d_specs = decode_specs if decode_specs is not None else DECODE_POOLS
    net_times = {
        (p_name, d_name): network_time_ms(
            token_length,
            p_name,
            d_name,
            local_bandwidth_mbps,
            cross_bandwidth_mbps,
            compress_factor,
        )
        for p_name in p_names
        for d_name in d_names
    }
    min_net_time = min(net_times.values())
    max_net_time = max(net_times.values())
    selected_net_time = net_times[(prefill_name, decode_name)]
    denominator = max_net_time - min_net_time
    normalized_net_time = 0.0 if denominator <= 1e-9 else (selected_net_time - min_net_time) / denominator
    network_capacity_rank = clamp(1.0 - normalized_net_time, 0.01, 0.99)

    safe_prefill_time = max(0.0, float(prefill_time_ms))
    safe_network_time = max(0.0, float(selected_net_time))
    safe_decode_time = max(0.0, float(decode_time_ms))
    e2e_est_ms = max(safe_prefill_time + safe_network_time + safe_decode_time, 1e-9)

    alpha_p = safe_prefill_time / e2e_est_ms
    alpha_n = safe_network_time / e2e_est_ms
    alpha_d = safe_decode_time / e2e_est_ms

    effective_decode_rank = request_rank if decode_request_rank is None else decode_request_rank
    p_loss = capacity_loss(p_ranks[prefill_name], request_rank)
    d_loss = capacity_loss(d_ranks[decode_name], effective_decode_rank)
    n_loss = capacity_loss(network_capacity_rank, request_rank)
    ability_loss = alpha_p * p_loss + alpha_n * n_loss + alpha_d * d_loss

    # 池级容量 = 每实例容量 × 实例数；与 rank / 负载归一化保持同一口径
    delta_p = clamp(token_length / max(1.0, p_specs[prefill_name].pool_prompt_throughput))
    delta_n = clamp(safe_network_time / e2e_est_ms)
    delta_d = clamp(1.0 / max(1.0, d_specs[decode_name].pool_decode_req_num))

    prefill_vector = [
        clamp(prefill_loads.get(name, 0.0) + (delta_p if name == prefill_name else 0.0))
        for name in p_names
    ]
    decode_vector = [
        clamp(decode_loads.get(name, 0.0) + (delta_d if name == decode_name else 0.0))
        for name in d_names
    ]
    network_vector = [
        clamp(network_loads.get((p_name, d_name), 0.0) + (delta_n if (p_name, d_name) == (prefill_name, decode_name) else 0.0))
        for p_name in p_names
        for d_name in d_names
    ]

    load_loss = (
        0.33 * _variance(prefill_vector)
        + 0.33 * _variance(decode_vector)
        + 0.33 * _variance(network_vector)
    )
    return ability_weight * ability_loss + load_weight * load_loss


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
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    prefill_ranks: Optional[Dict[str, float]] = None,
    decode_ranks: Optional[Dict[str, float]] = None,
    prefill_specs: Optional[Dict] = None,
    decode_specs: Optional[Dict] = None,
) -> Tuple[str, str]:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    best = None
    for p_name in p_names:
        prefill_time_ms = estimate_prefill_time_ms(prefill_profiles, p_name, prompt_tokens)
        for d_name in d_names:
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
                prefill_names=p_names,
                decode_names=d_names,
                prefill_ranks=prefill_ranks,
                decode_ranks=decode_ranks,
                prefill_specs=prefill_specs,
                decode_specs=decode_specs,
            )
            if best is None or score < best[0]:
                best = (score, p_name, d_name)
    assert best is not None
    return best[1], best[2]
