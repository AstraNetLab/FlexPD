"""奖励计算（线性延迟 + PSO 模拟，永不归零）

核心逻辑：
  1. 延迟奖励：纯线性（永不归零），范围 0.05~1.0
     - 达标区：1.0 - 0.5 * ratio → 0.5~1.0
     - 违规区：max(0.05, 1.0 - 0.5 * (ratio - 1.0)) → 0.05~1.0

  2. PSO 模拟奖励：仅当 TTFT 达标时生效，范围 0~0.35
     三个维度（用 rank 数据）：
       - 能力匹配 (50%)：请求 vs 池子能力排名
       - 负载均衡 (30%)：选中池子的负载
       - 网络质量 (20%)：延迟排名 + 带宽排名
"""

import numpy as np


def compute_reward(
    ttft_ms: float,
    tpot_ms: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    ttft_weight: float = 0.7,
    tpot_weight: float = 0.2,
    # ===== PSO 模拟参数（用 rank 数据） =====
    req_rank: float = 0.5,
    p_flops_rank: float = 0.5,
    p_load: float = 0.0,
    d_membw_rank: float = 0.5,
    d_load: float = 0.0,
    latency_rank: float = 0.5,
    bandwidth_rank: float = 0.5,
    pso_reward_weight: float = 0.35,
) -> float:
    """
    总奖励 = 延迟奖励 + PSO 模拟奖励（达标时）
    """
    if ttft_ms is None or ttft_ms <= 0:
        return 0.0
    if tpot_ms is None or tpot_ms < 0:
        tpot_ms = 0.0

    ttft_ratio = ttft_ms / ttft_slo_ms if ttft_slo_ms > 0 else 1.0
    tpot_ratio = tpot_ms / tpot_slo_ms if tpot_slo_ms > 0 else 1.0

    # ===== 1. 延迟奖励（纯线性，永不归零） =====
    # TTFT
    if ttft_ratio <= 1.0:
        ttft_reward = 1.0 - 0.5 * ttft_ratio  # 范围 0.5~1.0
    else:
        ttft_reward = max(0.05, 1.0 - 0.5 * (ttft_ratio - 1.0))  # 范围 0.05~1.0

    # TPOT
    if tpot_ratio <= 1.0:
        tpot_reward = 1.0 - 0.5 * tpot_ratio
    else:
        tpot_reward = max(0.05, 1.0 - 0.5 * (tpot_ratio - 1.0))

    delay_reward = max(0.05, min(1.0, ttft_weight * ttft_reward + tpot_weight * tpot_reward))

    # ===== 2. PSO 模拟奖励（仅达标时生效） =====
    pso_reward = 0.0
    ttft_satisfied = ttft_ratio <= 1.0

    if ttft_satisfied:
        # 维度 1：能力匹配（50%）
        # 请求复杂度与 Prefill/Decode 能力排名的匹配度
        match_prefill = 1.0 - abs(req_rank - p_flops_rank)
        match_decode = 1.0 - abs(req_rank - d_membw_rank)
        ability_match = 0.5 * match_prefill + 0.5 * match_decode

        # 维度 2：负载均衡（30%）
        # 负载越低越好（p_load 和 d_load 都是 0~1）
        load_score = 1.0 - (p_load + d_load) / 2.0

        # 维度 3：网络质量（20%）
        # latency_rank 越小越好，bandwidth_rank 越大越好
        latency_score = 1.0 - latency_rank
        bandwidth_score = bandwidth_rank
        network_score = 0.5 * latency_score + 0.5 * bandwidth_score

        # 融合三个维度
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
    """详细版本，返回各分量用于日志"""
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

    # PSO 模拟（仅达标时）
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