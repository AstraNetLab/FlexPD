"""常用统计工具：分位数、均值/标准差与离散系数。"""
from __future__ import annotations

from statistics import mean
from typing import Dict, List


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def stats(values: List[float]) -> Dict[str, float]:
    return {
        "avg": mean(values) if values else 0.0,
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def coefficient_of_variation(values: List[float]) -> float:
    if not values:
        return 0.0
    avg = mean(values)
    if avg <= 0.0:
        return 0.0
    variance = sum((value - avg) ** 2 for value in values) / len(values)
    return (variance ** 0.5) / avg
