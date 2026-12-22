"""Decode 池内最小负载（生成吞吐）。"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, req, slo_tpot_ms: float, rr_index: int) -> Tuple[object, int]:
    return min(instances, key=lambda inst: (inst.generate_throughput, inst.instance_id)), rr_index
