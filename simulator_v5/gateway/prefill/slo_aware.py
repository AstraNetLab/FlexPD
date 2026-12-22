"""Prefill 池内 SLO-aware 选择。

* ``slo_aware``：按下一批的违约惩罚与排队长度选择（原 PSO 口径）。
* ``slo_aware_simple``：只预测当前请求加入后的完成时刻，取 deadline 盈余最大。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float, rr_index: int) -> Tuple[object, int]:
    best = min(
        instances,
        key=lambda inst: (
            inst.next_batch_penalty(arrival_ms, slo_ttft_ms)[0],
            inst.next_batch_penalty(arrival_ms, slo_ttft_ms)[1],
            len(inst.queue),
        ),
    )
    return best, rr_index


def select_simple(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float, rr_index: int) -> Tuple[object, int]:
    deadline_ms = arrival_ms + slo_ttft_ms
    target = min(
        instances,
        key=lambda inst: (
            -(deadline_ms - inst.estimate_completion_ms(arrival_ms, prompt_tokens)),
            len(inst.queue),
            inst.instance_id,
        ),
    )
    return target, rr_index
