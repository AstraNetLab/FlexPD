"""Decode 池内 SLO-aware 选择。

* ``slo_aware``：安全集合内取 min_margin 最大者；
* ``slo_aware_least_load_safe``：安全集合内优先最低负载；
* ``slo_aware_simple``：只预测当前请求加入后的单步耗时。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, req, slo_tpot_ms: float, rr_index: int,
           priority: int = 1) -> Tuple[object, int]:
    """priority: 0=tight, 1=medium, 2=loose。

    - tight：安全集合内取 min_margin 最大者（最快路径）；
    - loose：在安全集合内取负载最高者，把快路径留给 tight（仍保证自身达标）；
    - medium：安全集合内取 min_margin 最大（与原行为一致）。
    """
    evaluations = [(inst, inst.candidate_evaluation(req, slo_tpot_ms)) for inst in instances]
    safe = [(inst, ev) for inst, ev in evaluations if ev["violation_count"] == 0]
    if safe and priority == 2:
        target = max(
            safe,
            key=lambda pair: (len(pair[0].active) + len(pair[0].waiting), pair[0].instance_id),
        )[0]
    elif safe:
        target = max(safe, key=lambda pair: (pair[1]["min_margin"], -len(pair[0].active), -len(pair[0].waiting)))[0]
    else:
        target = max(evaluations, key=lambda pair: (-pair[1]["violation_count"], pair[1]["min_margin"]))[0]
    return target, rr_index


def select_least_load_safe(instances: List, req, slo_tpot_ms: float, rr_index: int) -> Tuple[object, int]:
    evaluations = [(inst, inst.candidate_evaluation(req, slo_tpot_ms)) for inst in instances]
    safe = [(inst, ev) for inst, ev in evaluations if ev["violation_count"] == 0]
    if safe:
        target = min(safe, key=lambda pair: (pair[0].load_score(), -pair[1]["min_margin"], pair[0].instance_id))[0]
    else:
        target = max(evaluations, key=lambda pair: (-pair[1]["violation_count"], pair[1]["min_margin"]))[0]
    return target, rr_index


def select_simple(instances: List, req, slo_tpot_ms: float, rr_index: int) -> Tuple[object, int]:
    target = min(
        instances,
        key=lambda inst: (
            -inst.estimate_tpot_if_added(req, slo_tpot_ms)[1],
            inst.load_score(),
            inst.instance_id,
        ),
    )
    return target, rr_index
