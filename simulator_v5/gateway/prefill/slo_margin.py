"""Prefill 池内 SLO-margin 选择：与 decode 侧 ``slo_aware`` 同思路。

对每个候选实例，把新请求追加到队尾后逐批推演整个队列，统计：
- ``violation_count``：加入后 TTFT 违约的请求数；
- ``min_margin``：所有受影响请求的最小 TTFT 余量。
优先选零违约且最小余量最大的实例；全部违约时选违约最少、余量最大者。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float, rr_index: int) -> Tuple[object, int]:
    evaluations = [
        (inst, inst.candidate_evaluation(arrival_ms, prompt_tokens, slo_ttft_ms))
        for inst in instances
    ]
    safe = [(inst, ev) for inst, ev in evaluations if ev["violation_count"] == 0]
    if safe:
        # 余量最大优先；并列时优先更短的队列（更早排到）
        target = max(safe, key=lambda pair: (pair[1]["min_margin"], -len(pair[0].queue)))[0]
    else:
        # 全部违约：先最小化违约数，再最大化最小余量
        target = max(evaluations, key=lambda pair: (-pair[1]["violation_count"], pair[1]["min_margin"]))[0]
    return target, rr_index
