"""Pairwise Scorer v3 一级调度算法。

特征口径严格对齐 simulator_v3 的 PairwiseScorer v6（5 维 state + 6 维 pair），
确保 sim2real 无分布漂移。

state 5 维：
    [prompt_norm, response_norm,
     p_health_mean, d_health_mean, net_health_mean]   # 越大越好

pair 6 维：
    [p_match, n_match, d_match,
     p_health, d_health, net_health]                 # 越大越好
"""
import bisect
import logging
import random
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier import InferenceIdentifier
from models import DEFAULT_OUTPUT_TOKENS

from .config import PairwiseConfig
from .scorer import PairwiseScorer, load_checkpoint

log = logging.getLogger(__name__)

# ---------------- 全局单例（configure 时初始化） ----------------
_model: Optional[PairwiseScorer] = None
_model_device: str = "cpu"
_config: Optional[PairwiseConfig] = None
_prompt_ranker: Optional["RequestRanker"] = None
_response_ranker: Optional["RequestRanker"] = None


# ---------------- RequestRanker（与 simulator 同口径） ----------------
class RequestRanker:
    """滑动窗口分位计算器。窗口未填满时用已有数据算分位，越填越准。"""

    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self.history_queue: deque = deque()
        self.sorted_values: List[int] = []

    def get_rank_after_update(self, value: int) -> float:
        if len(self.history_queue) >= self.window_size:
            old = self.history_queue.popleft()
            idx = bisect.bisect_left(self.sorted_values, old)
            if idx < len(self.sorted_values) and self.sorted_values[idx] == old:
                self.sorted_values.pop(idx)
        self.history_queue.append(value)
        bisect.insort(self.sorted_values, value)
        if not self.sorted_values:
            return 0.5
        idx = bisect.bisect_left(self.sorted_values, value)
        return max(min(idx / len(self.sorted_values), 0.99), 0.01)


def _clamp(v, lo, hi):
    return max(min(float(v), hi), lo)


def _saturate(x: float) -> float:
    """单调压缩 x/(1+x)，保留过载区梯度（simulator_v3 口径）。"""
    x = max(0.0, float(x))
    return x / (1.0 + x)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """PSO 非对称容量损失：容量不足全额罚，容量过剩只罚一半。"""
    diff = float(capacity_rank) - float(request_rank)
    return 0.5 * diff if diff >= 0 else -diff


def _build_rank_map(values) -> List[float]:
    """值归一化到 0.01~0.99（分母为当前池最大值），与 simulator 同口径。"""
    vals = [max(float(v), 0.0) for v in values]
    max_v = max(vals) if vals else 0.0
    if max_v <= 0:
        return [0.5 for _ in vals]
    return [_clamp(v / max_v, 0.01, 0.99) for v in vals]


# ---------------- KV 传输时间 ----------------
def _kv_transfer_ms(tokens: int, bandwidth_mbps: float, rtt_ms: float = 0.0) -> float:
    """KV 传输时间（ms），与 simulator_v3 口径一致。"""
    if bandwidth_mbps <= 0:
        return float("inf")
    kv_bytes = max(1, int(tokens)) * (_config.kv_bytes_per_token if _config else 57344) * \
               (_config.compress_factor if _config else 1.0)
    return rtt_ms + (kv_bytes * 8.0) / (bandwidth_mbps * 1000.0)


class Algorithm:
    """Pairwise Scorer v3 一级调度：模型打分 → topk 随机选。"""

    def select(self, prefill_pools, decode_pools, network_states, task):
        if _model is None:
            log.warning("[pairwisev3] 模型未加载，回退到 %s",
                        _config.fallback_algorithm if _config else "pso_direct")
            return self._fallback(prefill_pools, decode_pools, network_states, task)
        try:
            return self._select_impl(prefill_pools, decode_pools, network_states, task)
        except Exception as e:
            log.error("[pairwisev3] 推理异常，回退到 PSO: %s", e, exc_info=True)
            return self._fallback(prefill_pools, decode_pools, network_states, task)

    def _fallback(self, prefill_pools, decode_pools, network_states, task):
        from controller.scheduler.pso_direct import Algorithm as PSOAlgorithm
        return PSOAlgorithm().select(prefill_pools, decode_pools, network_states, task)

    def _select_impl(self, prefill_pools: List[PoolInfo], decode_pools: List[PoolInfo],
                     network_states, task: SchedulingTask) -> Tuple[PoolInfo, PoolInfo]:
        import torch

        ident: InferenceIdentifier = task.identifier
        prompt_tokens = ident.decode_input_tokens()
        gen_tokens = ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS)

        # ---- 请求规模分位 ----
        prompt_norm = _prompt_ranker.get_rank_after_update(prompt_tokens)
        response_norm = _response_ranker.get_rank_after_update(gen_tokens)

        M = len(prefill_pools)
        N = len(decode_pools)
        if M == 0 or N == 0:
            return self._fallback(prefill_pools, decode_pools, network_states, task)

        # ---- 池能力 rank：prefill 用 flops，decode 用 mem_bw ----
        p_ranks = _build_rank_map([p.flops for p in prefill_pools])
        d_ranks = _build_rank_map([d.mem_bw for d in decode_pools])

        # ---- 池负载：主系统 compute_load（网关注报，通常 0~1） ----
        # 若 compute_load 上报时未 clamp（实例超负载 >1），_saturate 保留过载梯度
        p_loads = [float(p.compute_load or 0.0) for p in prefill_pools]
        d_loads = [float(d.compute_load or 0.0) for d in decode_pools]

        # ---- 链路遍历 ----
        net_map = network_states or {}
        pair_rows: List[Tuple[int, int, PoolInfo, PoolInfo, Optional[PoolNetworkState]]] = []
        net_times: List[float] = []
        link_utils: List[float] = []

        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns: Optional[PoolNetworkState] = net_map.get((p.pool_id, d.pool_id))
                # 用标称带宽算传输时间（与 simulator 训练口径一致）
                max_bw = float(ns.max_bandwidth if ns else 0.0)
                # 主系统 latency_map 可能走不同 key 格式，先直接读 ns.latency
                rtt_ms = float(ns.latency if ns else 0.0)
                if max_bw <= 0 and ns is not None:
                    # 回退：同机取 pcie_bandwidth，没有再取可用带宽
                    max_bw = float(ns.pcie_bandwidth if ns.same_machine else ns.bandwidth)
                t_kv = _kv_transfer_ms(prompt_tokens, max_bw, rtt_ms)
                net_times.append(t_kv)
                # 链路利用率：1 - available/max_bandwidth
                avail = float(ns.bandwidth if ns else 0.0)
                maxb = float(ns.max_bandwidth if ns else 0.0)
                link_util = _clamp(1.0 - avail / maxb, 0.0, 1.0) if maxb > 0 else 0.0
                link_utils.append(link_util)
                pair_rows.append((i, j, p, d, ns))

        # ---- 网络耗时 min-max 分位 ----
        finite_t = [t for t in net_times if t != float("inf")]
        min_t = min(finite_t) if finite_t else 0.0
        max_t = max(finite_t) if finite_t else 0.0
        t_denom = max(1e-9, max_t - min_t)
        net_time_ranks = [
            0.5 if t == float("inf")
            else _clamp(1.0 - (t - min_t) / t_denom, 0.01, 0.99)
            for t in net_times
        ]

        # ---- state (5,)：请求规模 + 全局健康度均值（越大越好） ----
        p_health_mean = float(np.mean([1.0 - _saturate(x) for x in p_loads])) if p_loads else 0.0
        d_health_mean = float(np.mean([1.0 - _saturate(x) for x in d_loads])) if d_loads else 0.0
        net_health_mean = float(np.mean([1.0 - x for x in link_utils])) if link_utils else 0.0
        state = np.array(
            [prompt_norm, response_norm, p_health_mean, d_health_mean, net_health_mean],
            dtype=np.float32,
        )

        # ---- pair_feats (M*N, 6)：越大越好 ----
        pair_feats = np.zeros((len(pair_rows), 6), dtype=np.float32)
        for idx, (i, j, p, d, ns) in enumerate(pair_rows):
            p_loss = _capacity_loss(p_ranks[i], prompt_norm)
            d_loss = _capacity_loss(d_ranks[j], response_norm)
            n_loss = _capacity_loss(net_time_ranks[idx], prompt_norm)
            pair_feats[idx] = [
                _clamp(1.0 - p_loss, 0.0, 1.0),           # 输入侧容量匹配度
                _clamp(1.0 - n_loss, 0.0, 1.0),           # 网络侧容量匹配度
                _clamp(1.0 - d_loss, 0.0, 1.0),           # 输出侧容量匹配度
                _clamp(1.0 - _saturate(p_loads[i]), 0.0, 1.0),    # prefill 负载健康度
                _clamp(1.0 - _saturate(d_loads[j]), 0.0, 1.0),    # decode 负载健康度
                _clamp(1.0 - link_utils[idx], 0.0, 1.0),          # 链路负载健康度
            ]

        mask = np.ones(len(pair_rows), dtype=bool)

        # ---- 模型推理 ----
        state_t = torch.from_numpy(state).unsqueeze(0).to(_model_device)
        pair_t = torch.from_numpy(pair_feats).unsqueeze(0).to(_model_device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(_model_device)
        with torch.no_grad():
            q = _model(state_t, pair_t, mask_t).squeeze(0).cpu().numpy()

        # ---- topk 随机选 ----
        topk = max(1, _config.topk if _config else 1)
        k = min(topk, len(q))
        top_indices = np.argsort(-q)[:k]
        chosen_idx = int(random.choice(top_indices))
        i, j, p, d, ns = pair_rows[chosen_idx]
        return p, d
