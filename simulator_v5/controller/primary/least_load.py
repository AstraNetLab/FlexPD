"""最小负载一级调度：P 与 D 各自选归一化负载最低的池。"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from ...env.topology import DECODE_POOLS, PREFILL_POOLS


def select_pair_least_load(
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    p_name = min(p_names, key=lambda name: (prefill_loads.get(name, 0.0), name))
    d_name = min(d_names, key=lambda name: (decode_loads.get(name, 0.0), name))
    return p_name, d_name
