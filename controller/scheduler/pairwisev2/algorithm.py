"""Pairwise Scorer 一级调度算法。

输入严格对齐 simulator 的 PairwiseScorer 观测口径（5 维 state + 10 维 pair_feats），
确保 sim2real 不出现特征分布漂移。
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
from models import DEFAULT_OUTPUT_TOKENS, kv_tokens_per_second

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

    def __init__(self, window_size: int = 300):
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


def _build_rank_map(values):
    """值归一化到 0.01~0.99，与 simulator build_rank_map 一致。"""
    vals = [max(float(v), 0.0) for v in values]
    max_v = max(vals) if vals else 0.0
    if max_v <= 0:
        return [0.5 for _ in vals]
    return [_clamp(v / max_v, 0.01, 0.99) for v in vals]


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

        # ---- 池能力 rank 与负载 ----
        p_ranks = _build_rank_map([p.flops for p in prefill_pools])
        d_ranks = _build_rank_map([d.mem_bw for d in decode_pools])
        # Pairwise 按 [0,3] 截断负载
        p_loads = [_clamp(p.compute_load, 0.0, 3.0) for p in prefill_pools]
        d_loads = [_clamp(d.compute_load, 0.0, 3.0) for d in decode_pools]
        p_caps = [max(1.0, float(p.max_prompt_throughput)) for p in prefill_pools]
        d_caps = [max(1.0, float(d.max_decode_req_num)) for d in decode_pools]

        # 聚合负载（容量加权，0~3）
        p_cap_total = sum(p_caps)
        d_cap_total = sum(d_caps)
        p_agg = _clamp(sum(l * c for l, c in zip(p_loads, p_caps)) / p_cap_total, 0.0, 3.0)
        d_agg = _clamp(sum(l * c for l, c in zip(d_loads, d_caps)) / d_cap_total, 0.0, 3.0)

        # equiv = 实例数 × rank
        p_equiv = [max(1, p.instance_count) * r for p, r in zip(prefill_pools, p_ranks)]
        d_equiv = [max(1, d.instance_count) * r for d, r in zip(decode_pools, d_ranks)]
        max_p_equiv = max(p_equiv) if p_equiv else 1.0
        max_d_equiv = max(d_equiv) if d_equiv else 1.0

        # ---- 链路状态索引 ----
        # network_states 本身就是 Dict[(prefill_id, decode_id) -> PoolNetworkState]
        net_map = network_states or {}

        # ---- 逐 pair 计算：t_kv、链路利用率 ----
        pairs = []  # (i, j, p, d, ns)
        t_kv_list = []
        link_utils = []
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns = net_map.get((p.pool_id, d.pool_id))
                # available：实时剩余带宽；max_bw：标称带宽
                available = ns.bandwidth if ns else 0.0
                max_bw = ns.max_bandwidth if ns else 0.0
                # net_time 用标称带宽（max），与 simulator 训练口径一致；
                # link_bw_util 用动态利用率（1 - available/max），反映实时拥塞
                bw_for_time = max_bw if max_bw > 0 else available
                kv_tps = kv_tokens_per_second(p.model_name, bw_for_time) if bw_for_time > 0 else 0.0
                t_kv = (prompt_tokens / kv_tps) if kv_tps > 0 else float("inf")
                link_util = _clamp(1.0 - available / max_bw, 0.0, 1.0) if max_bw > 0 else 0.0
                pairs.append((i, j, p, d, ns))
                t_kv_list.append(t_kv)
                link_utils.append(link_util)

        # t_kv min-max 归一化
        finite_t = [t for t in t_kv_list if t != float("inf")]
        min_t = min(finite_t) if finite_t else 0.0
        max_t = max(finite_t) if finite_t else 0.0
        t_denom = max(1e-9, max_t - min_t)

        # ---- state (5,) ----
        bw_util_mean = float(np.mean(link_utils)) if link_utils else 0.0
        state = np.array(
            [prompt_norm, response_norm, p_agg, d_agg, bw_util_mean],
            dtype=np.float32,
        )

        # ---- pair_feats (N*M, 10) ----
        pair_feats = np.zeros((len(pairs), 10), dtype=np.float32)
        for idx, (i, j, p, d, ns) in enumerate(pairs):
            M_p = abs(prompt_norm - p_ranks[i])
            M_d = abs(response_norm - d_ranks[j])
            t_kv = t_kv_list[idx]
            net_time_loss = 0.0 if t_denom <= 1e-9 else _clamp((t_kv - min_t) / t_denom, 0.0, 1.0)
            link_bw_util = link_utils[idx]
            net_loss = _clamp(0.5 * net_time_loss + 0.5 * link_bw_util, 0.0, 1.0)
            P_load = p_loads[i]
            D_load = d_loads[j]
            P_available = max(0.0, 1.0 - min(3.0, P_load)) * p_equiv[i] / max_p_equiv
            D_available = max(0.0, 1.0 - min(3.0, D_load)) * d_equiv[j] / max_d_equiv
            pair_feats[idx] = [
                M_p, M_d, net_loss,
                p_ranks[i], d_ranks[j],
                P_load, D_load,
                P_available, D_available,
                link_bw_util,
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
        i, j, p, d, ns = pairs[chosen_idx]
        return p, d

