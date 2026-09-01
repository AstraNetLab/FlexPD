"""State 构建器（修复了旧 DRL 的重复计数 Bug）。"""
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier_config import TTFT_MAP

_TTFT_REVERSE = {v: k for k, v in TTFT_MAP.items()}


def build_model_input_from_state(state: dict) -> torch.Tensor:
    """state dict -> (M*N, input_dim) 配对特征张量。"""
    req = state['req_feat']  # (1,)
    p = state['p_feat']      # (M, 3)
    d = state['d_feat']      # (N, 3)
    net = state['net_feat']  # (M, N, 2)

    M, N = p.shape[0], d.shape[0]
    req_exp = req.unsqueeze(0).unsqueeze(0).expand(M, N, -1)
    p_exp = p.unsqueeze(1).expand(-1, N, -1)
    d_exp = d.unsqueeze(0).expand(M, -1, -1)
    combined = torch.cat([req_exp, p_exp, d_exp, net], dim=-1)
    return combined.view(-1, combined.shape[-1])


def _rankdata_normalized(values: np.ndarray) -> np.ndarray:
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
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[sorted_idx[k]] = avg_rank
        i = j + 1
    return (ranks - 0.5) / n


class StateBuilder:
    def __init__(self, recent_request_window: int = 50, ttft_slo_ms: float = 1500.0):
        self.window_size = recent_request_window
        self.default_ttft_slo = ttft_slo_ms
        self._req_window: deque = deque(maxlen=recent_request_window)

    def update_request_window(self, task: SchedulingTask):
        complexity = self._compute_complexity(task)
        self._req_window.append(complexity)

    def _compute_complexity(self, task: SchedulingTask) -> float:
        ident = task.identifier
        approx_len = (ident.input_idx + 1) * 128.0
        ttft_slo = _TTFT_REVERSE.get(ident.ttft_level, self.default_ttft_slo)
        if ttft_slo <= 0:
            ttft_slo = self.default_ttft_slo
        return approx_len / ttft_slo

    def _compute_req_rank(self, task: SchedulingTask) -> float:
        current_complexity = self._compute_complexity(task)
        if len(self._req_window) == 0:
            return 0.5
        values = np.array(list(self._req_window) + [current_complexity])
        ranks = _rankdata_normalized(values)
        return float(ranks[-1])

    def build_state(
            self,
            prefill_pools: List[PoolInfo],
            decode_pools: List[PoolInfo],
            network_states: Dict[Tuple[int, int], PoolNetworkState],
            task: SchedulingTask,
    ) -> Optional[dict]:
        if not prefill_pools or not decode_pools:
            return None

        M, N = len(prefill_pools), len(decode_pools)

        req_rank = self._compute_req_rank(task)
        req_feat = torch.tensor([req_rank], dtype=torch.float32)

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
        p_feat = torch.tensor(p_feat_list, dtype=torch.float32)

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
        d_feat = torch.tensor(d_feat_list, dtype=torch.float32)

        latencies = np.full(M * N, 1e9, dtype=float)
        bandwidths = np.zeros(M * N, dtype=float)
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
        net_feat = torch.tensor(net_feat_list, dtype=torch.float32)

        return {
            'req_feat': req_feat,
            'p_feat': p_feat,
            'd_feat': d_feat,
            'net_feat': net_feat,
        }

    def build_next_state(self, prefill_pools, decode_pools, network_states, task):
        """别名，和 build_state 一样（用于 DQN 的 next_state）。"""
        return self.build_state(prefill_pools, decode_pools, network_states, task)