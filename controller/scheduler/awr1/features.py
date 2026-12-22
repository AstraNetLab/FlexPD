"""特征提取 —— 与训练脚本严格对齐。

【8 维 state】与训练脚本 extract_state 完全一致。
【17 维 candidate】= 7 term + 4 prefill 属性 + 4 decode 属性 + 2 网络属性
   7 term 的公式完全复刻 controller/scheduler/awr/features.py 的
   extract_features() 里的计算（也就是采集时用的那份）。

⚠️ 任何改动都要同步到训练脚本，否则模型失效。
"""
import numpy as np
from typing import List, Dict, Tuple, Optional

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from common.schemas.identifier import InferenceIdentifier

EPS = 1e-6
LAT_INVALID = 1e6


# ---------- 内部工具 ----------

def _norm(x, lo=0.01, hi=0.99):
    """min-max 归一化到 [lo, hi]。"""
    x = np.asarray(x, dtype=np.float32)
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < EPS:
        return np.full_like(x, (lo + hi) / 2.0)
    return np.clip((x - xmin) / (xmax - xmin + EPS), lo, hi)


def _capacity_loss(capacity_rank, request_rank):
    """不对称能力损失：能力过剩罚 0.5 倍，不足罚全价。"""
    diff = float(capacity_rank) - float(request_rank)
    if diff >= 0:
        return 0.5 * diff
    return abs(diff)


# ---------- 8 维 state ----------

def extract_state(
    identifier: InferenceIdentifier,
    prefill_pools: List[PoolInfo],
    decode_pools: List[PoolInfo],
    network_states: Dict[Tuple[int, int], PoolNetworkState],
) -> np.ndarray:
    """与训练脚本 extract_state 逐行一致。"""
    p_load = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32)
    d_load = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32)

    n_lat = []
    n_bw = []
    for ns in network_states.values():
        lat = ns.latency
        bw = ns.bandwidth
        if np.isfinite(lat) and lat < LAT_INVALID / 2:
            n_lat.append(lat)
            n_bw.append(bw)

    return np.array([
        float(identifier.input_idx) / 31.0,
        float(identifier.output_idx) / 63.0,
        float(p_load.mean()) if len(p_load) else 0.0,
        float(p_load.max()) if len(p_load) else 0.0,
        float(p_load.std()) if len(p_load) else 0.0,
        float(d_load.mean()) if len(d_load) else 0.0,
        float(np.mean(n_lat)) if n_lat else 0.0,
        float(np.mean(n_bw)) if n_bw else 0.0,
    ], dtype=np.float32)


# ---------- 17 维 candidate ----------

def extract_all_candidates(
    prefill_pools: List[PoolInfo],
    decode_pools: List[PoolInfo],
    network_states: Dict[Tuple[int, int], PoolNetworkState],
    identifier: InferenceIdentifier,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """对所有 (i, j) 候选提取 17 维特征。

    Returns:
        candidates:     List[(17,)]  每个候选的特征
        valid_actions:  List[(i, j)] 对应的索引
    """
    M = len(prefill_pools)
    N = len(decode_pools)
    if M == 0 or N == 0:
        return [], []

    # ===== 原始量 =====
    p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
    p_load = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32)
    d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
    d_load = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32)

    n_lat = np.full((M, N), LAT_INVALID, dtype=np.float32)
    n_bw = np.zeros((M, N), dtype=np.float32)
    net_valid = np.zeros((M, N), dtype=bool)
    for i, p in enumerate(prefill_pools):
        for j, d in enumerate(decode_pools):
            ns = network_states.get((p.pool_id, d.pool_id))
            if (ns is not None and np.isfinite(ns.latency)
                    and ns.latency < LAT_INVALID / 2):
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
            lat_rank = 1.0 - np.clip(
                (n_lat - lat_min) / (lat_max - lat_min + EPS), 0.0, 1.0)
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
    n_time = np.where(n_bw > EPS, prompt_size / (n_bw + EPS),
                       np.float32(LAT_INVALID))
    total_time = p_time[:, None] + d_time[None, :] + n_time

    alpha_p = p_time[:, None] / (total_time + EPS)
    alpha_d = d_time[None, :] / (total_time + EPS)
    alpha_n = n_time / (total_time + EPS)

    # ===== 能力匹配 =====
    p_match = np.array([1.0 - _capacity_loss(p_rank[i], prompt_rank)
                         for i in range(M)], dtype=np.float32)
    d_match = np.array([1.0 - _capacity_loss(d_rank[j], decode_rank)
                         for j in range(N)], dtype=np.float32)
    n_match = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        for j in range(N):
            n_match[i, j] = 1.0 - _capacity_loss(net_rank[i, j], prompt_rank)

    # ===== 负载均衡 =====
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

    # ===== 组装每个候选的 17 维 =====
    candidates = []
    valid_actions = []
    for i in range(M):
        for j in range(N):
            p = prefill_pools[i]
            d = decode_pools[j]

            term_vec = np.array([
                float(alpha_p[i, j] * p_match[i]),           # [0]
                float(alpha_d[i, j] * d_match[j]),           # [1]
                float(alpha_n[i, j] * n_match[i, j]),        # [2]
                float(p_balance[i]),                          # [3]
                float(d_balance[j]),                          # [4]
                float(lat_rank[i, j]),                        # [5]
                float(bw_rank[i, j]),                         # [6]
            ], dtype=np.float32)

            p_attrs = np.array([
                float(min(max(p.compute_load, 0.0), 1.0)),
                float(p.nic_load),
                float(p.flops) / 200.0,
                float(p.nic_bandwidth) / 1000.0,
            ], dtype=np.float32)

            d_attrs = np.array([
                float(min(max(d.compute_load, 0.0), 1.0)),
                float(d.nic_load),
                float(d.mem_bw) / 1000.0,
                float(d.nic_bandwidth) / 1000.0,
            ], dtype=np.float32)

            if np.isfinite(n_lat[i, j]) and n_lat[i, j] < LAT_INVALID / 2:
                n_attrs = np.array([
                    float(n_lat[i, j]) / 100.0,
                    float(n_bw[i, j]) / 1000.0,
                ], dtype=np.float32)
            else:
                n_attrs = np.array([10.0, 0.001], dtype=np.float32)

            candidates.append(
                np.concatenate([term_vec, p_attrs, d_attrs, n_attrs]))
            valid_actions.append((i, j))

    return candidates, valid_actions