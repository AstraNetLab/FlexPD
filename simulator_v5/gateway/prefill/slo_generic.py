"""通用 SLO 感知 prefill 实例选择：逐请求违约 + 最小余量 + least-load。

不依赖 tight/medium/loose 三档标签，适用于任意档数甚至连续 SLO。
每个请求的 deadline 已由 ``PrefillInstanceState.deadlines`` 保存，
``candidate_evaluation`` 会按各自的 deadline 评估整条队列。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
           rr_index: int, priority: int = 1) -> Tuple[object, int]:
    """选违约最少 -> 最小余量最大 -> prompt_throughput 最小（最闲）。"""
    evaluations = [
        (inst, inst.candidate_evaluation(arrival_ms, prompt_tokens, slo_ttft_ms))
        for inst in instances
    ]
    target = min(
        evaluations,
        key=lambda pair: (
            pair[1]["violation_count"],
            -pair[1]["min_margin"],
            pair[0].prompt_throughput,
            pair[0].instance_id,
        ),
    )[0]
    return target, rr_index
