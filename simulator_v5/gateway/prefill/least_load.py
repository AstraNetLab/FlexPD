"""Prefill 池内最小负载。"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float, rr_index: int) -> Tuple[object, int]:
    return min(instances, key=lambda inst: (inst.prompt_throughput, inst.instance_id)), rr_index
