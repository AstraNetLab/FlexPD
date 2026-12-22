"""Decode 池内轮询。"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, req, slo_tpot_ms: float, rr_index: int) -> Tuple[object, int]:
    target = instances[rr_index % len(instances)]
    return target, rr_index + 1
