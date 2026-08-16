# controller/scheduler/drl/state_builder.py
"""State 构建器。

从 Store 中的池列表、网络状态表、以及当前 task 的标识构建 9 维 state：
  1. req_feat  (1,)  : [req_rank]          — 请求复杂度排名（基于最近 N 个请求）
  2. p_feat    (M, 3): [flops_rank, load, distance]  — Prefill 池特征
  3. d_feat    (N, 3): [membw_rank, load, distance]  — Decode 池特征
  4. net_feat  (M, N, 2): [latency_rank, bandwidth_rank]  — 网络配对特征

所有维度均通过 rankdata 归一化到 [0, 1]，无需额外归一化。
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier_config import TTFT_MAP

# TTFT 等级 -> 毫秒，反查表
_TTFT_REVERSE = {v: k for k, v in TTFT_MAP.items()}


def _rankdata_normalized(values: np.ndarray) -> np.ndarray:
    """计算归一化排名（'average' 处理平局），返回 [0, 1] 区间。

    公式: (rank - 0.5) / N  （rank 为 1-based）
    单元素时返回 [0.5]。
    """
    n = len(values)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([0.5])

    sorted_idx = np.argsort(values)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and values[sorted_idx[j + 1]] == values[sorted_idx[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-based average
        for k in range(i, j + 1):
            ranks[sorted_idx[k]] = avg_rank
        i = j + 1
    return (ranks - 0.5) / n


class StateBuilder:
    """构建 DRL state。

    维护一个最近 N 个请求的复杂度滑动窗口，用于计算 req_rank。
    """

    def __init__(self, recent_request_window: int = 50,
                 ttft_slo_ms: float = 1500.0):
        self.window_size = recent_request_window
        self.default_ttft_slo = ttft_slo_ms
        # 滑动窗口：存储最近 N 个请求的复杂度（input_token_len / ttft_slo）
        self._req_window: deque = deque(maxlen=recent_request_window)

    def update_request_window(self, task: SchedulingTask):
        """将当前请求的复杂度加入滑动窗口。在 select() 时调用。"""
        complexity = self._compute_complexity(task)
        self._req_window.append(complexity)

    def _compute_complexity(self, task: SchedulingTask) -> float:
        """计算请求复杂度 = input_token_length / ttft_slo_ms。"""
        ident = task.identifier
        # 从 input_idx 反推近似 token 长度
        # input_idx = min((input_len - 1) // 128, 31)
        approx_len = (ident.input_idx + 1) * 128.0
        # 从 ttft_level 反查 SLO
        ttft_slo = _TTFT_REVERSE.get(ident.ttft_level, self.default_ttft_slo)
        if ttft_slo <= 0:
            ttft_slo = self.default_ttft_slo
        return approx_len / ttft_slo

    def _compute_req_rank(self, task: SchedulingTask) -> float:
        """计算当前请求在滑动窗口中的归一化排名 [0, 1]。"""
        complexity = self._compute_complexity(task)
        if len(self._req_window) == 0:
            return 0.5
        values = np.array(list(self._req_window) + [complexity])
        ranks = _rankdata_normalized(values)
        return float(ranks[-1])

    def build_state(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Optional[dict]:
        """构建完整的 state dict。

        返回:
            {
                'req_feat': tensor (1,),
                'p_feat':   tensor (M, 3),
                'd_feat':   tensor (N, 3),
                'net_feat': tensor (M, N, 2),
            }
            若 prefill_pools 或 decode_pools 为空，返回 None。
        """
        if not prefill_pools or not decode_pools:
            return None

        M = len(prefill_pools)
        N = len(decode_pools)

        # ---------- 1. req_feat ----------
        req_rank = self._compute_req_rank(task)
        req_feat = torch.tensor([req_rank], dtype=torch.float32)

        # ---------- 2. p_feat: [flops_rank, load, distance] ----------
        p_flops = np.array([p.flops for p in prefill_pools])
        p_flops_ranks = _rankdata_normalized(p_flops)

        p_feat_list = []
        for i, pool in enumerate(prefill_pools):
            distance = 1.0 if task.identifier.loc1 == pool.region else 0.0
            p_feat_list.append([
                float(p_flops_ranks[i]),
                float(max(0.0, min(1.0, pool.compute_load))),
                distance,
            ])
        p_feat = torch.tensor(p_feat_list, dtype=torch.float32)  # (M, 3)

        # ---------- 3. d_feat: [membw_rank, load, distance] ----------
        d_membw = np.array([d.mem_bw for d in decode_pools])
        d_membw_ranks = _rankdata_normalized(d_membw)

        d_feat_list = []
        for j, pool in enumerate(decode_pools):
            distance = 1.0 if task.identifier.loc1 == pool.region else 0.0
            d_feat_list.append([
                float(d_membw_ranks[j]),
                float(max(0.0, min(1.0, pool.compute_load))),
                distance,
            ])
        d_feat = torch.tensor(d_feat_list, dtype=torch.float32)  # (N, 3)

        # ---------- 4. net_feat: [latency_rank, bandwidth_rank] ----------
        # 收集所有配对的延迟和带宽
        latencies = np.zeros(M * N)
        bandwidths = np.zeros(M * N)
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                idx = i * N + j
                ns = network_states.get((p.pool_id, d.pool_id))
                if ns:
                    latencies[idx] = ns.latency
                    bandwidths[idx] = ns.bandwidth

        latency_ranks = _rankdata_normalized(latencies)
        bandwidth_ranks = _rankdata_normalized(bandwidths)

        net_feat_list = []
        for i in range(M):
            row = []
            for j in range(N):
                idx = i * N + j
                row.append([
                    float(latency_ranks[idx]),
                    float(bandwidth_ranks[idx]),
                ])
            net_feat_list.append(row)
        net_feat = torch.tensor(net_feat_list, dtype=torch.float32)  # (M, N, 2)

        return {
            'req_feat': req_feat,
            'p_feat': p_feat,
            'd_feat': d_feat,
            'net_feat': net_feat,
        }

    def build_next_state(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Optional[dict]:
        """构建 next_state（不更新请求窗口）。"""
        return self.build_state(prefill_pools, decode_pools, network_states, task)
