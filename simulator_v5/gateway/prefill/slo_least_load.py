"""Prefill 池内 SLO 准入 + least-load 选择。

两段式设计：
1. 用 ``candidate_evaluation`` 推演「把新请求追加到队尾」后整个队列的 TTFT 余量，
   先筛出零违约实例（SLO 预测做准入）；
2. 在安全集合内选 ``prompt_throughput`` 最小的实例（沿用 least-load 的吞吐优势），
   吞吐并列时优先保留更大的 TTFT 余量。

全部实例都违约时退化为 SLO 优先：先最小化违约数，再最大化最小余量，
而不是继续追吞吐，避免过载下进一步恶化 SLO。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float, rr_index: int) -> Tuple[object, int]:
    evaluated = [
        (inst, inst.candidate_evaluation(arrival_ms, prompt_tokens, slo_ttft_ms))
        for inst in instances
    ]
    safe = [(inst, ev) for inst, ev in evaluated if ev["violation_count"] == 0]
    if safe:
        target = min(
            safe,
            key=lambda pair: (
                pair[0].prompt_throughput,
                -pair[1]["min_margin"],
                pair[0].instance_id,
            ),
        )[0]
    else:
        target = max(
            evaluated,
            key=lambda pair: (
                -pair[1]["violation_count"],
                pair[1]["min_margin"],
                -pair[0].prompt_throughput,
            ),
        )[0]
    return target, rr_index
