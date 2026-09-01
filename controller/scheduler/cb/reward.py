"""奖励计算（线性延迟 + PSO 模拟，永不归零）

CB 版本的奖励函数与 DRL 版本完全一致。
"""

import numpy as np


def compute_reward(
    ttft_ms: float,
    tpot_ms: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    ttft_weight: float = 0.7,
    tpot_weight: float = 0.2,
    # ===== PSO 模拟参数 =====
    req_rank: float = 0.5,
    p_flops_rank: float = 0.5,
    p_load: float = 0.0,
    d_membw_rank: float = 0.5,
    d_load: float = 0.0,
    latency_rank: float = 0.5,
    bandwidth_rank: float = 0.5,
    pso_reward_weight: float = 0.35,
) -> float:
    if ttft_ms is None or ttft_ms <= 0:
        return 0.0
    if tpot_ms is None or tpot_ms < 0:
        tpot_ms = 0.0

    ttft_ratio = ttft_ms / ttft_slo_ms if ttft_slo_ms > 0 else 1.0
    tpot_ratio = tpot_ms / tpot_slo_ms if tpot_slo_ms > 0 else 1.0

    # ===== 1. 延迟奖励（纯线性，永不归零） =====
    if ttft_ratio <= 1.0:
        ttft_reward = 1.0 - 0.5 * ttft_ratio
    else:
        ttft_reward = max(0.05, 1.0 - 0.5 * (ttft_ratio - 1.0))

    if tpot_ratio <= 1.0:
        tpot_reward = 1.0 - 0.5 * tpot_ratio
    else:
        tpot_reward = max(0.05, 1.0 - 0.5 * (tpot_ratio - 1.0))

    delay_reward = max(0.05, min(1.0, ttft_weight * ttft_reward + tpot_weight * tpot_reward))

    # ===== 2. PSO 模拟奖励（仅达标时生效） =====
    pso_reward = 0.0
    ttft_satisfied = ttft_ratio <= 1.0

    if ttft_satisfied:
        match_prefill = 1.0 - abs(req_rank - p_flops_rank)
        match_decode = 1.0 - abs(req_rank - d_membw_rank)
        ability_match = 0.5 * match_prefill + 0.5 * match_decode

        load_score = 1.0 - (p_load + d_load) / 2.0

        latency_score = 1.0 - latency_rank
        bandwidth_score = bandwidth_rank
        network_score = 0.5 * latency_score + 0.5 * bandwidth_score

        pso_score = 0.50 * ability_match + 0.30 * load_score + 0.20 * network_score
        pso_score = max(0.0, min(1.0, pso_score))
        pso_reward = pso_score * pso_reward_weight

    # ===== 3. 总奖励 =====
    total = delay_reward + pso_reward
    max_reward = 1.0 + pso_reward_weight
    return float(max(0.05, min(max_reward, total)))


def compute_reward_detailed(
    ttft_ms: float,
    tpot_ms: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    ttft_weight: float = 0.7,
    tpot_weight: float = 0.2,
    req_rank: float = 0.5,
    p_flops_rank: float = 0.5,
    p_load: float = 0.0,
    d_membw_rank: float = 0.5,
    d_load: float = 0.0,
    latency_rank: float = 0.5,
    bandwidth_rank: float = 0.5,
    pso_reward_weight: float = 0.35,
) -> dict:
    """详细版本，用于日志"""
    if ttft_ms is None or ttft_ms <= 0:
        return {
            'reward': 0.0,
            'delay_reward': 0.0,
            'pso_reward': 0.0,
            'ttft_reward': 0.0,
            'tpot_reward': 0.0,
            'ttft_ratio': None,
            'tpot_ratio': None,
            'ttft_satisfied': False,
            'ability_match': 0.0,
            'load_score': 0.0,
            'network_score': 0.0,
            'pso_score': 0.0,
        }

    if tpot_ms is None or tpot_ms < 0:
        tpot_ms = 0.0

    ttft_ratio = ttft_ms / ttft_slo_ms if ttft_slo_ms > 0 else 1.0
    tpot_ratio = tpot_ms / tpot_slo_ms if tpot_slo_ms > 0 else 1.0
    ttft_satisfied = ttft_ratio <= 1.0

    # 延迟奖励
    if ttft_ratio <= 1.0:
        ttft_reward = 1.0 - 0.5 * ttft_ratio
    else:
        ttft_reward = max(0.05, 1.0 - 0.5 * (ttft_ratio - 1.0))

    if tpot_ratio <= 1.0:
        tpot_reward = 1.0 - 0.5 * tpot_ratio
    else:
        tpot_reward = max(0.05, 1.0 - 0.5 * (tpot_ratio - 1.0))

    delay_reward = max(0.05, min(1.0, ttft_weight * ttft_reward + tpot_weight * tpot_reward))

    # PSO 模拟
    pso_reward = 0.0
    ability_match = 0.0
    load_score = 0.0
    network_score = 0.0
    pso_score = 0.0

    if ttft_satisfied:
        match_prefill = 1.0 - abs(req_rank - p_flops_rank)
        match_decode = 1.0 - abs(req_rank - d_membw_rank)
        ability_match = 0.5 * match_prefill + 0.5 * match_decode

        load_score = 1.0 - (p_load + d_load) / 2.0

        latency_score = 1.0 - latency_rank
        bandwidth_score = bandwidth_rank
        network_score = 0.5 * latency_score + 0.5 * bandwidth_score

        pso_score = 0.50 * ability_match + 0.30 * load_score + 0.20 * network_score
        pso_score = max(0.0, min(1.0, pso_score))
        pso_reward = pso_score * pso_reward_weight

    total = delay_reward + pso_reward
    max_reward = 1.0 + pso_reward_weight

    return {
        'reward': float(max(0.05, min(max_reward, total))),
        'delay_reward': float(delay_reward),
        'pso_reward': float(pso_reward),
        'ttft_reward': float(ttft_reward),
        'tpot_reward': float(tpot_reward),
        'ttft_ratio': float(ttft_ratio),
        'tpot_ratio': float(tpot_ratio),
        'ttft_satisfied': ttft_satisfied,
        'ability_match': float(ability_match),
        'load_score': float(load_score),
        'network_score': float(network_score),
        'pso_score': float(pso_score),
        'req_rank': float(req_rank),
        'p_flops_rank': float(p_flops_rank),
        'p_load': float(p_load),
        'd_membw_rank': float(d_membw_rank),
        'd_load': float(d_load),
        'latency_rank': float(latency_rank),
        'bandwidth_rank': float(bandwidth_rank),
    }