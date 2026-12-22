"""二级调度注册表：池内 prefill/decode 实例选择策略的唯一注册点。"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from .decode import least_load as decode_least_load
from .decode import rr as decode_rr
from .decode import slo_aware as decode_slo_aware
from .decode import slo_balance as decode_slo_balance
from .decode import slo_generic as decode_slo_generic
from .prefill import least_load as prefill_least_load
from .prefill import rr as prefill_rr
from .prefill import slo_aware as prefill_slo_aware
from .prefill import slo_balance as prefill_slo_balance
from .prefill import slo_generic as prefill_slo_generic
from .prefill import slo_least_load as prefill_slo_least_load
from .prefill import slo_margin as prefill_slo_margin

PrefillSelector = Callable[[List, float, int, float, int], Tuple[object, int]]
DecodeSelector = Callable[[List, object, float, int], Tuple[object, int]]

PREFILL_SELECTORS: Dict[str, PrefillSelector] = {
    "round_robin": prefill_rr.select,
    "least_load": prefill_least_load.select,
    "slo_aware_simple": prefill_slo_aware.select_simple,
    "slo_aware": prefill_slo_aware.select,
    "slo_margin": prefill_slo_margin.select,
    "slo_least_load": prefill_slo_least_load.select,
    "slo_balance": prefill_slo_balance.select,
    # SLO Balance 增强版：整条队列的违约风险推演（FIFO 组批，无 PSO）
    "slo_balance_v2": prefill_slo_balance.select_v2,
    # SLO Balance 历史口径：安全集内按"落后 token 数"最少选实例
    "slo_balance_v3": prefill_slo_balance.select_v3,
    # PDSchedule：选择逻辑同 slo_balance，但启用 deadline/PSO 组批（见 PrefillInstanceState.priority）
    "pdschedule": prefill_slo_balance.select,
    # 通用 SLO 感知：逐请求违约/余量，不依赖档位数量
    "slo_generic": prefill_slo_generic.select,
}

DECODE_SELECTORS: Dict[str, DecodeSelector] = {
    "round_robin": decode_rr.select,
    "least_load": decode_least_load.select,
    "slo_aware_simple": decode_slo_aware.select_simple,
    "slo_aware": decode_slo_aware.select,
    "slo_aware_least_load_safe": decode_slo_aware.select_least_load_safe,
    "slo_balance": decode_slo_balance.select,
    # PDSchedule 的 decode 侧：安全集合内按 load_score 选择
    "pdschedule": decode_slo_aware.select,
    # 通用 SLO 感知：逐请求 TPOT 违约/余量，不依赖档位数量
    "slo_generic": decode_slo_generic.select,
    # 通用 SLO 感知（负载优先排序，PDSchedule 风格）
    "slo_generic_load": decode_slo_generic.select_load_first,
}


def select_prefill_instance(
    policy: str,
    instances: List,
    arrival_ms: float,
    prompt_tokens: int,
    slo_ttft_ms: float,
    rr_index: int,
) -> Tuple[object, int]:
    try:
        selector = PREFILL_SELECTORS[policy]
    except KeyError:
        raise ValueError(f"unknown prefill instance policy: {policy}") from None
    return selector(instances, arrival_ms, prompt_tokens, slo_ttft_ms, rr_index)


def select_decode_instance(
    policy: str,
    instances: List,
    req,
    slo_tpot_ms: float,
    rr_index: int,
) -> Tuple[object, int]:
    try:
        selector = DECODE_SELECTORS[policy]
    except KeyError:
        raise ValueError(f"unknown decode instance policy: {policy}") from None
    return selector(instances, req, slo_tpot_ms, rr_index)


__all__ = [
    "PREFILL_SELECTORS",
    "DECODE_SELECTORS",
    "select_prefill_instance",
    "select_decode_instance",
]
