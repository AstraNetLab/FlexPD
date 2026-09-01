"""
直接穷举调度器（适配您系统的负载定义）。

负载定义：
  - Prefill 负载 = prompt吞吐量利用率 (0~1)，来自 PoolInfo.compute_load
  - Decode 负载  = 并发请求槽利用率 (0~1)，来自 PoolInfo.compute_load

Delta（增量）含义：
  - Prefill Delta = 该请求消耗的吞吐量 / 池最大吞吐量 (由 flops 代理)
  - Decode Delta  = 该请求占用的槽位时间 / 池总槽位 (由 mem_bw 和 gen_size 共同代理)

适应度 = 0.8 * 能力损失 + 0.2 * 负载方差
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier import InferenceIdentifier


ABILITY_WEIGHT = 0.8
LOAD_WEIGHT = 0.2


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(max(float(value), lower), upper)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    diff = _clamp(capacity_rank) - _clamp(request_rank)
    if diff >= 0:
        return _clamp(0.5 * diff)
    return _clamp(abs(diff))


class Algorithm:
    def __init__(self):
        self._counter = 0

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)
        ident: InferenceIdentifier = task.identifier

        # ===== 1. 提取原始数据 =====
        p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
        p_load = np.array([p.compute_load for p in prefill_pools], dtype=np.float32)  # 当前吞吐利用率

        d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
        d_load = np.array([d.compute_load for d in decode_pools], dtype=np.float32)   # 当前并发利用率

        net_lat = np.full((M, N), np.inf, dtype=np.float32)
        net_bw = np.zeros((M, N), dtype=np.float32)
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns = network_states.get((p.pool_id, d.pool_id))
                if ns:
                    net_lat[i, j] = ns.latency
                    net_bw[i, j] = ns.bandwidth

        prompt_size = float(ident.input_idx) + 1.0   # 1~32，代表 prompt 长度等级
        gen_size = float(ident.output_idx) + 1.0     # 1~64，代表生成长度等级

        prompt_rank = _clamp(prompt_size / 32.0, 0.01, 0.99)
        decode_rank = _clamp(gen_size / 64.0, 0.01, 0.99)

        # ===== 2. 能力排名（归一化） =====
        p_rank = np.zeros_like(p_flops)
        if p_flops.max() > p_flops.min():
            p_rank = (p_flops - p_flops.min()) / (p_flops.max() - p_flops.min() + 1e-8)
        p_rank = _clamp(p_rank, 0.01, 0.99)

        d_rank = np.zeros_like(d_membw)
        if d_membw.max() > d_membw.min():
            d_rank = (d_membw - d_membw.min()) / (d_membw.max() - d_membw.min() + 1e-8)
        d_rank = _clamp(d_rank, 0.01, 0.99)

        bw_rank = np.zeros_like(net_bw)
        if net_bw.max() > net_bw.min():
            bw_rank = (net_bw - net_bw.min()) / (net_bw.max() - net_bw.min() + 1e-8)
        lat_rank = np.zeros_like(net_lat)
        finite_lat = net_lat[np.isfinite(net_lat)]
        if finite_lat.size > 0:
            lat_min, lat_max = finite_lat.min(), finite_lat.max()
            if lat_max > lat_min:
                lat_rank = 1.0 - (net_lat - lat_min) / (lat_max - lat_min + 1e-8)
            else:
                lat_rank = np.ones_like(net_lat)
        net_rank = _clamp(0.5 * bw_rank + 0.5 * lat_rank, 0.01, 0.99)
        net_rank[~np.isfinite(net_lat)] = 0.01

        # ===== 3. 预估时间比例（Alpha 权重） =====
        p_time = prompt_size / (p_flops + 1e-8)
        d_time = gen_size / (d_membw + 1e-8)
        net_time = prompt_size / (net_bw + 1e-8)
        net_time[~np.isfinite(net_time)] = 1e9
        total_time = p_time[:, None] + net_time + d_time[None, :]
        alpha_p = p_time[:, None] / (total_time + 1e-8)
        alpha_d = d_time[None, :] / (total_time + 1e-8)
        alpha_n = net_time / (total_time + 1e-8)

        # ===== 4. 能力损失 =====
        p_loss = np.array([_capacity_loss(rank, prompt_rank) for rank in p_rank])
        d_loss = np.array([_capacity_loss(rank, decode_rank) for rank in d_rank])
        n_loss = np.array([[_capacity_loss(net_rank[i, j], prompt_rank) for j in range(N)] for i in range(M)])
        ability_loss = alpha_p[:, None] * p_loss[:, None] + alpha_n * n_loss + alpha_d[None, :] * d_loss[None, :]

        # ===== 5. 负载损失（方差） =====
        # 5a. Delta 增量：该请求会给对应池/链路带来多少额外利用率
        # Prefill Delta = 该请求的吞吐量消耗 / (池能力代理)
        p_delta_raw = prompt_size / (p_flops + 1e-8)
        p_delta = _clamp(p_delta_raw / (p_delta_raw.max() + 1e-8), 0.0, 1.0)

        # Decode Delta = 该请求的槽位占用时间 / (池能力代理)
        d_delta_raw = gen_size / (d_membw + 1e-8)
        d_delta = _clamp(d_delta_raw / (d_delta_raw.max() + 1e-8), 0.0, 1.0)

        # Network Delta = 该请求的带宽消耗 / (链路能力代理)
        net_delta_raw = prompt_size / (net_bw + 1e-8)
        net_delta = _clamp(net_delta_raw / (net_delta_raw.max() + 1e-8), 0.0, 1.0)
        net_delta[~np.isfinite(net_delta)] = 1.0

        # 5b. 计算分配后的方差
        # Prefill 池间方差
        p_load_sum = p_load.sum()
        p_load_sq_sum = (p_load ** 2).sum()
        p_var_after = np.zeros(M)
        for i in range(M):
            delta = p_delta[i]
            new_sum = p_load_sum + delta
            new_sq_sum = p_load_sq_sum + 2 * delta * p_load[i] + delta ** 2
            p_var_after[i] = new_sq_sum / M - (new_sum / M) ** 2
        p_var_mat = p_var_after[:, None]

        # Decode 池间方差
        d_load_sum = d_load.sum()
        d_load_sq_sum = (d_load ** 2).sum()
        d_var_after = np.zeros(N)
        for j in range(N):
            delta = d_delta[j]
            new_sum = d_load_sum + delta
            new_sq_sum = d_load_sq_sum + 2 * delta * d_load[j] + delta ** 2
            d_var_after[j] = new_sq_sum / N - (new_sum / N) ** 2
        d_var_mat = d_var_after[None, :]

        # 网络链路间方差
        max_bw = net_bw.max() + 1e-8 if net_bw.max() > 0 else 1.0
        net_base_load = 1.0 - _clamp(net_bw / max_bw, 0.0, 1.0)  # 当前带宽利用率（近似）
        net_base_load[~np.isfinite(net_base_load)] = 1.0
        net_flat = net_base_load.flatten()
        L = M * N
        net_sum = net_flat.sum()
        net_sq_sum = (net_flat ** 2).sum()
        net_var_after = np.zeros((M, N))
        for i in range(M):
            for j in range(N):
                delta = net_delta[i, j]
                k = i * N + j
                new_sum = net_sum + delta
                new_sq_sum = net_sq_sum + 2 * delta * net_flat[k] + delta ** 2
                net_var_after[i, j] = new_sq_sum / L - (new_sum / L) ** 2

        load_loss = (p_var_mat + d_var_mat + net_var_after) / 3.0

        # ===== 6. 总适应度并选择最优 =====
        fitness = ABILITY_WEIGHT * ability_loss + LOAD_WEIGHT * load_loss
        flat_idx = np.argmin(fitness)
        i = flat_idx // N
        j = flat_idx % N

        return prefill_pools[i], decode_pools[j]