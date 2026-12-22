"""Pairwise Scorer 一级调度算法（特征 v3，与 simulator 训练侧一致）。

输入口径与 simulator/controller/rl_env.py::_build_observation 完全一致：
5 维全局 state + 9 维 pair 特征。

    state = [prompt_rank, response_rank, s(p_load_mean), s(d_load_mean), net_load_mean]
    pair  = [alpha_p*p_loss, alpha_n*n_loss, alpha_d*d_loss,
             p_rank, d_rank, net_bw_rank, s(p_load), s(d_load), link_util]

其中：
- s(x) = x/(1+x)：负载压缩，负载可 >1（过载），不截断到 1.0
- p_loss/d_loss/n_loss：PSO 非对称容量损失
- alpha_*：三段耗时占比（基于 p_time / n_time / d_time 的真实估算）
- *_rank：池能力 / 链路标称带宽的归一化分位（0.01~0.99）
"""
import bisect
import logging
import random
from collections import deque
from typing import List, Optional

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier import InferenceIdentifier
from models import DEFAULT_OUTPUT_TOKENS, get_compress_factor, kv_bytes_per_token

from .config import PairwiseConfig
from .scorer import (
    FEATURE_VERSION,
    PAIR_DIM,
    STATE_DIM,
    PairwiseScorer,
    load_checkpoint,
)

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


# ---------------- 特征工具 ----------------
def _clamp(v, lo, hi):
    return max(min(float(v), hi), lo)


def _saturate(value: float) -> float:
    """负载类特征的单调压缩 x/(1+x)，与 simulator 一致。

    负载可 >1（过载），clamp 到 1.0 会抹平过载区差异；该映射严格单调且落在 [0,1)。
    """
    value = max(0.0, float(value))
    return value / (1.0 + value)


def _build_rank_map(values):
    """值归一化到 0.01~0.99（分母为当前存活池最大值），与 PSO 一致。"""
    vals = [max(float(v), 0.0) for v in values]
    max_v = max(vals) if vals else 0.0
    if max_v <= 0:
        return [0.5 for _ in vals]
    return [_clamp(v / max_v, 0.01, 0.99) for v in vals]


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """PSO 的非对称容量损失：容量不足全额罚，容量过剩只罚一半。"""
    diff = float(capacity_rank) - float(request_rank)
    return 0.5 * diff if diff >= 0 else -diff


class Algorithm:
    """Pairwise Scorer 一级调度：模型打分 → topk 随机选。"""

    def select(self, prefill_pools, decode_pools, network_states, task):
        if _model is None:
            log.warning("[pairwise] 模型未加载，回退到 %s",
                        _config.fallback_algorithm if _config else "pso_direct")
            return self._fallback(prefill_pools, decode_pools, network_states, task)
        try:
            return self._select_impl(prefill_pools, decode_pools, network_states, task)
        except Exception as e:
            log.error("[pairwise] 推理异常，回退到 PSO: %s", e, exc_info=True)
            return self._fallback(prefill_pools, decode_pools, network_states, task)

    def _fallback(self, prefill_pools, decode_pools, network_states, task):
        from controller.scheduler.pso_direct import Algorithm as PSOAlgorithm
        return PSOAlgorithm().select(prefill_pools, decode_pools, network_states, task)

    def _select_impl(self, prefill_pools, decode_pools, network_states, task):
        import torch

        M = len(prefill_pools)
        N = len(decode_pools)
        if M == 0 or N == 0:
            return self._fallback(prefill_pools, decode_pools, network_states, task)

        ident: InferenceIdentifier = task.identifier
        prompt_tokens = max(1, ident.decode_input_tokens())
        gen_tokens = max(1, ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS))

        # ---- 请求规模分位（滑窗，与训练侧一致） ----
        prompt_norm = _prompt_ranker.get_rank_after_update(prompt_tokens)
        response_norm = _response_ranker.get_rank_after_update(gen_tokens)

        # ---- 池能力 rank（分母为存活池最大值）与负载（不截断，过载可 >1） ----
        p_ranks = _build_rank_map([p.flops for p in prefill_pools])
        d_ranks = _build_rank_map([d.mem_bw for d in decode_pools])
        p_loads = [max(0.0, float(p.compute_load)) for p in prefill_pools]
        d_loads = [max(0.0, float(d.compute_load)) for d in decode_pools]
        # 池级容量（网关上报的是每实例值，需乘实例数）
        p_caps = [max(1.0, float(p.max_prompt_throughput) * max(1, p.instance_count))
                  for p in prefill_pools]
        d_caps = [max(1.0, float(d.max_decode_req_num) * max(1, d.instance_count))
                  for d in decode_pools]

        p_agg = sum(l * c for l, c in zip(p_loads, p_caps)) / max(1e-9, sum(p_caps))
        d_agg = sum(l * c for l, c in zip(d_loads, d_caps)) / max(1e-9, sum(d_caps))

        # ---- 链路：标称带宽（net_time / net_bw_rank）与实时利用率 ----
        net_map = network_states or {}
        pairs = []
        net_times: List[float] = []
        link_utils: List[float] = []
        max_bws: List[float] = []
        for i, p in enumerate(prefill_pools):
            kv_bpt = kv_bytes_per_token(p.model_name) * get_compress_factor(p.model_name)
            for j, d in enumerate(decode_pools):
                ns = net_map.get((p.pool_id, d.pool_id))
                max_bw = float(ns.max_bandwidth) if ns else 0.0
                rtt = float(ns.pcie_rtt_ms if getattr(ns, "same_machine", False) else ns.latency) if ns else 0.0
                available = float(ns.bandwidth) if ns else 0.0
                link_util = _clamp(1.0 - available / max_bw, 0.0, 1.0) if max_bw > 0 else 0.0
                if max_bw > 0 and kv_bpt > 0:
                    net_time_ms = rtt + (prompt_tokens * kv_bpt * 8.0) / (max_bw * 1000.0)
                else:
                    net_time_ms = float("inf")
                pairs.append((i, j))
                net_times.append(net_time_ms)
                link_utils.append(link_util)
                max_bws.append(max_bw)

        # 链路耗时分位：耗时越短分位越高（PSO network_capacity_rank 口径）
        finite_times = [t for t in net_times if t != float("inf")]
        min_t = min(finite_times) if finite_times else 0.0
        max_t = max(finite_times) if finite_times else 0.0
        t_denom = max_t - min_t
        net_time_ranks = [
            0.5 if t == float("inf")
            else _clamp(1.0 - ((t - min_t) / t_denom if t_denom > 1e-9 else 0.0), 0.01, 0.99)
            for t in net_times
        ]

        # 链路标称带宽分位（同机 PCIe / 跨机 NIC 的供给能力）
        max_bw_all = max(max_bws) if max_bws else 0.0
        net_bw_ranks = [
            _clamp(bw / max_bw_all, 0.01, 0.99) if max_bw_all > 0 else 0.5 for bw in max_bws
        ]

        # ---- state (5,) ----
        net_load_mean = float(np.mean(link_utils)) if link_utils else 0.0
        state = np.array(
            [prompt_norm, response_norm, _saturate(p_agg), _saturate(d_agg), net_load_mean],
            dtype=np.float32,
        )

        # ---- pair_feats (N*M, 9) ----
        pair_feats = np.zeros((len(pairs), PAIR_DIM), dtype=np.float32)
        for idx, (i, j) in enumerate(pairs):
            p_rank, d_rank = p_ranks[i], d_ranks[j]
            p_loss = _capacity_loss(p_rank, prompt_norm)
            d_loss = _capacity_loss(d_rank, response_norm)
            n_loss = _capacity_loss(net_time_ranks[idx], prompt_norm)

            # 三段耗时占比（与 simulator 一致：基于真实耗时估算）
            p_time_ms = prompt_tokens / p_caps[i] * 1000.0
            d_mem_bw = max(1e-9, float(decode_pools[j].mem_bw))
            d_time_ms = gen_tokens / d_mem_bw * 1000.0
            n_time_ms = net_times[idx]
            if n_time_ms == float("inf"):
                alpha_p, alpha_n, alpha_d = 0.0, 1.0, 0.0
            else:
                e2e_ms = max(p_time_ms + n_time_ms + d_time_ms, 1e-9)
                alpha_p, alpha_n, alpha_d = (
                    p_time_ms / e2e_ms, n_time_ms / e2e_ms, d_time_ms / e2e_ms)

            pair_feats[idx] = [
                alpha_p * p_loss,
                alpha_n * n_loss,
                alpha_d * d_loss,
                p_rank,
                d_rank,
                net_bw_ranks[idx],
                _saturate(p_loads[i]),
                _saturate(d_loads[j]),
                link_utils[idx],
            ]

        mask = np.ones(len(pairs), dtype=bool)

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
        i, j = pairs[chosen_idx]
        return prefill_pools[i], decode_pools[j]
