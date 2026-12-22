"""通用 SLO 感知 decode 实例选择：逐请求违约 + 最差余量 + least-load。

不依赖 tight/medium/loose 三档标签。``slo_balance_evaluation`` 对
active + waiting + 新请求逐请求使用各自的 ``slo_tpot_ms``，因此松请求
如果会把紧请求顶到违约，会被自动避开。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, req, slo_tpot_ms: float, rr_index: int,
           priority: int = 1) -> Tuple[object, int]:
    """选总违约最少 -> 最差余量最大 -> 当前负载最小（余量优先）。"""
    evaluations = [
        (inst, inst.slo_balance_evaluation(req, slo_tpot_ms))
        for inst in instances
    ]
    target = min(
        evaluations,
        key=lambda pair: (
            pair[1]["violation_count"],
            -pair[1]["min_margin"],
            pair[0].load_score(),
            pair[0].instance_id,
        ),
    )[0]
    return target, rr_index


def select_load_first(instances: List, req, slo_tpot_ms: float, rr_index: int,
                      priority: int = 1) -> Tuple[object, int]:
    """选总违约最少 -> 当前负载最小 -> 最差余量最大（PDSchedule 风格）。"""
    evaluations = [
        (inst, inst.slo_balance_evaluation(req, slo_tpot_ms))
        for inst in instances
    ]
    target = min(
        evaluations,
        key=lambda pair: (
            pair[1]["violation_count"],
            pair[0].load_score(),
            -pair[1]["min_margin"],
            pair[0].instance_id,
        ),
    )[0]
    return target, rr_index
