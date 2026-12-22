"""特征提取与奖励计算。

状态设计（与 PPO 版本一致）：
    全局状态 (12 维):
        0-2:   请求特征 input_rank, output_rank, region_rank
        3-5:   prefill 池群统计 p_load_mean, p_load_max, p_nic_mean
        6-8:   decode 池群统计 d_load_mean, d_load_max, d_nic_mean
        9-11:  时间瓶颈占比均值 alpha_p_mean, alpha_d_mean, alpha_n_mean

    每个候选对 (i,j) 的原子特征 (7 维):
        0: alpha_p * p_match   prefill 能力匹配
        1: alpha_d * d_match   decode 能力匹配
        2: alpha_n * n_match   网络能力匹配
        3: p_balance           prefill 负载均衡度
        4: d_balance           decode 负载均衡度
        5: n_lat               网络延迟质量
        6: n_bw                网络带宽质量
"""
import numpy as np
from typing import List, Dict, Tuple, Optional

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from common.schemas.identifier import InferenceIdentifier

from .config import AWRConfig

EPS = 1e-6
LAT_INVALID = 1e6


def _norm(x, lo=0.01, hi=0.99):
    """min-max 归一化到 [lo, hi]。"""
    x = np.asarray(x, dtype=np.float32)
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < EPS:
        return np.full_like(x, (lo + hi) / 2.0)
    return np.clip((x - xmin) / (xmax - xmin + EPS), lo, hi)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """不对称能力损失。能力过剩罚 0.5 倍，不足罚全价。"""
    diff = float(capacity_rank) - float(request_rank)
    if diff >= 0:
        return 0.5 * diff
    return abs(diff)


def extract_features(
    identifier: InferenceIdentifier,
    prefill_pools: List[PoolInfo],
    decode_pools: List[PoolInfo],
    network_states: Dict[Tuple[int, int], PoolNetworkState],
    config: AWRConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Dict[str, np.ndarray]]:
    """提取全局状态和每个候选对的 7 个原子特征。

    Returns:
        global_state:  (global_dim,)  float32
        terms:         (M*N, term_dim) float32
        mask:          (M*N,) bool
        shape:         (M, N)
        extras:        dict，alpha 及其计算原料（alpha_p/alpha_d/alpha_n 为 (M,N)，
                       p_time (M,) d_time (N,) n_time (M,N)，prompt_size/gen_size 标量），
                       供数据集存档使用
    """
    M = len(prefill_pools)
    N = len(decode_pools)

    # ===== 原始量 =====
    p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
    p_load = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32)
    p_nic = np.array([p.nic_load for p in prefill_pools], dtype=np.float32)

    d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
    d_load = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32)
    d_nic = np.array([d.nic_load for d in decode_pools], dtype=np.float32)

    n_lat = np.full((M, N), LAT_INVALID, dtype=np.float32)
    n_bw = np.zeros((M, N), dtype=np.float32)
    net_valid = np.zeros((M, N), dtype=bool)
    for i, p in enumerate(prefill_pools):
        for j, d in enumerate(decode_pools):
            ns = network_states.get((p.pool_id, d.pool_id))
            if ns is not None and np.isfinite(ns.latency) and ns.latency < LAT_INVALID / 2:
                n_lat[i, j] = float(ns.latency)
                n_bw[i, j] = float(ns.bandwidth)
                net_valid[i, j] = True

    # ===== 请求需求 =====
    prompt_size = float(identifier.input_idx) + 1.0
    gen_size = float(identifier.output_idx) + 1.0
    prompt_rank = float(np.clip(prompt_size / 32.0, 0.03, 0.97))
    decode_rank = float(np.clip(gen_size / 64.0, 0.02, 0.98))

    # ===== 能力排名归一化 =====
    p_rank = _norm(p_flops)
    d_rank = _norm(d_membw)

    if net_valid.any():
        valid_lat = n_lat[net_valid]
        lat_min, lat_max = float(valid_lat.min()), float(valid_lat.max())
        if lat_max - lat_min > EPS:
            lat_rank = 1.0 - np.clip((n_lat - lat_min) / (lat_max - lat_min + EPS), 0.0, 1.0)
        else:
            lat_rank = np.full_like(n_lat, 0.5)
        lat_rank[~net_valid] = 0.01

        if n_bw.max() > EPS:
            bw_rank = _norm(n_bw.flatten()).reshape(M, N)
        else:
            bw_rank = np.full_like(n_bw, 0.5)
        bw_rank[~net_valid] = 0.01

        net_rank = 0.5 * bw_rank + 0.5 * lat_rank
    else:
        lat_rank = np.full((M, N), 0.5, dtype=np.float32)
        bw_rank = np.full((M, N), 0.5, dtype=np.float32)
        net_rank = np.full((M, N), 0.5, dtype=np.float32)

    # ===== 时间占比 alpha =====
    p_time = prompt_size / (p_flops + EPS)
    d_time = gen_size / (d_membw + EPS)
    n_time = np.where(n_bw > EPS, prompt_size / (n_bw + EPS), LAT_INVALID)

    total_time = p_time[:, None] + d_time[None, :] + n_time
    alpha_p = p_time[:, None] / (total_time + EPS)
    alpha_d = d_time[None, :] / (total_time + EPS)
    alpha_n = n_time / (total_time + EPS)

    # ===== 7 个原子特征 =====
    p_match = np.array([1.0 - _capacity_loss(p_rank[i], prompt_rank) for i in range(M)])
    d_match = np.array([1.0 - _capacity_loss(d_rank[j], decode_rank) for j in range(N)])
    n_match = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        for j in range(N):
            n_match[i, j] = 1.0 - _capacity_loss(net_rank[i, j], prompt_rank)

    p_delta = np.clip(p_time / (p_time.max() + EPS), 0.0, 1.0)
    d_delta = np.clip(d_time / (d_time.max() + EPS), 0.0, 1.0)

    p_var_after = np.zeros(M, dtype=np.float32)
    for i in range(M):
        new_load = p_load.copy()
        new_load[i] = min(1.0, new_load[i] + p_delta[i])
        p_var_after[i] = float(new_load.var())
    p_balance = np.clip(1.0 - p_var_after, 0.0, 1.0)

    d_var_after = np.zeros(N, dtype=np.float32)
    for j in range(N):
        new_load = d_load.copy()
        new_load[j] = min(1.0, new_load[j] + d_delta[j])
        d_var_after[j] = float(new_load.var())
    d_balance = np.clip(1.0 - d_var_after, 0.0, 1.0)

    # 组装 terms
    terms = np.zeros((M, N, 7), dtype=np.float32)
    terms[:, :, 0] = alpha_p * p_match[:, None]
    terms[:, :, 1] = alpha_d * d_match[None, :]
    terms[:, :, 2] = alpha_n * n_match
    terms[:, :, 3] = p_balance[:, None]
    terms[:, :, 4] = d_balance[None, :]
    terms[:, :, 5] = lat_rank
    terms[:, :, 6] = bw_rank

    # ===== 全局状态 =====
    # 注意：InferenceIdentifier 没有 region 字段，region 编码在 loc1（0~63）中，
    # 与 pool.region 对齐（见 identifier.py from_semantic 的说明）。
    input_rank = float(identifier.input_idx) / 31.0
    output_rank = float(identifier.output_idx) / 63.0
    region_rank = float(identifier.loc1) / 63.0

    if net_valid.any():
        alpha_p_mean = float(alpha_p[net_valid].mean())
        alpha_d_mean = float(alpha_d[net_valid].mean())
        alpha_n_mean = float(alpha_n[net_valid].mean())
    else:
        alpha_p_mean = float(alpha_p.mean())
        alpha_d_mean = float(alpha_d.mean())
        alpha_n_mean = float(alpha_n.mean())

    global_state = np.array([
        input_rank,
        output_rank,
        region_rank,
        float(p_load.mean()) if M > 0 else 0.0,
        float(p_load.max()) if M > 0 else 0.0,
        float(p_nic.mean()) if M > 0 else 0.0,
        float(d_load.mean()) if N > 0 else 0.0,
        float(d_load.max()) if N > 0 else 0.0,
        float(d_nic.mean()) if N > 0 else 0.0,
        alpha_p_mean,
        alpha_d_mean,
        alpha_n_mean,
    ], dtype=np.float32)

    mask = net_valid.copy()
    if not mask.any():
        mask[:] = True

    terms_flat = terms.reshape(-1, 7).astype(np.float32)
    mask_flat = mask.reshape(-1)

    # ===== 供数据集存档的附属量 =====
    # alpha 及其计算原料，均为配对级 (M,N)。采集器“分开选”时不再用 alpha 加权，
    # 但这些量仍存入数据集，便于后续训练分析或重建加权项。
    extras = {
        "alpha_p": alpha_p.astype(np.float32),
        "alpha_d": alpha_d.astype(np.float32),
        "alpha_n": alpha_n.astype(np.float32),
        "p_time":  p_time.astype(np.float32),   # (M,)
        "d_time":  d_time.astype(np.float32),   # (N,)
        "n_time":  n_time.astype(np.float32),   # (M,N)
        "prompt_size": prompt_size,             # 标量
        "gen_size":    gen_size,                # 标量
    }

    return global_state, terms_flat, mask_flat, (M, N), extras


def compute_step_reward(
    ttft: Optional[float],
    tpot: Optional[float],
    input_tokens: int,
    output_tokens: int,
    config: AWRConfig,
) -> Tuple[float, Dict[str, float]]:
    """计算单步奖励。"""
    if ttft is not None and ttft <= config.ttft_slo:
        r_ttft = 1.0
    else:
        r_ttft = 0.0

    if tpot is not None and tpot <= config.tpot_slo_ms:
        r_tpot = 1.0
    else:
        r_tpot = 0.0

    if ttft is not None and ttft <= config.ttft_slo:
        token_count = input_tokens + output_tokens
        r_token = min(token_count / config.token_upper_bound, 1.0)
    else:
        r_token = 0.0

    reward = (
        config.w_ttft * r_ttft
        + config.w_tpot * r_tpot
        + config.w_token * r_token
    )

    return float(reward), {
        "r_ttft": r_ttft,
        "r_tpot": r_tpot,
        "r_token": r_token,
    }