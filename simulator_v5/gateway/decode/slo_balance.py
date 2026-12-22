"""Decode 池内 SLO 均衡选择（完全复现 PDSchedule ``slo_aware_decode``）。"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def select(instances: List, req, slo_tpot_ms: float, rr_index: int) -> Tuple[object, int]:
    """完全复现 PDSchedule ``slo_aware_decode``：

    * safe（0 违规）：选 ``(在途请求数, 生成吞吐, instance_id)`` 最小的；
      并列时取 ``min_margin`` 更大的；
    * 无 safe：违规数最少 -> ``min_margin`` 最大 -> 负载最低；
    * 全部不可预测：回退最低生成吞吐。
    """
    best_safe: Optional[Tuple[object, Dict[str, float]]] = None
    best_unsafe: Optional[Tuple[object, Dict[str, float]]] = None

    for inst in instances:
        evaluation = inst.slo_balance_evaluation(req, slo_tpot_ms)
        load_score = (
            len(inst.active) + len(inst.waiting),
            inst.generate_throughput,
            inst.instance_id,
        )
        evaluation["load_score"] = load_score
        if evaluation["violation_count"] == 0:
            if (
                best_safe is None
                or load_score < best_safe[1]["load_score"]
                or (
                    load_score == best_safe[1]["load_score"]
                    and evaluation["min_margin"] > best_safe[1]["min_margin"]
                )
            ):
                best_safe = (inst, evaluation)
            continue
        if (
            best_unsafe is None
            or evaluation["violation_count"] < best_unsafe[1]["violation_count"]
            or (
                evaluation["violation_count"] == best_unsafe[1]["violation_count"]
                and evaluation["min_margin"] > best_unsafe[1]["min_margin"]
            )
            or (
                evaluation["violation_count"] == best_unsafe[1]["violation_count"]
                and evaluation["min_margin"] == best_unsafe[1]["min_margin"]
                and load_score < best_unsafe[1]["load_score"]
            )
        ):
            best_unsafe = (inst, evaluation)

    chosen = best_safe or best_unsafe
    if chosen is not None:
        return chosen[0], rr_index
    return min(instances, key=lambda inst: (inst.generate_throughput, inst.instance_id)), rr_index
