"""机内 PD 一级调度：只在 P 池与 D 池同机的池对中选择。

用于验证「全选机内 PD 是否绝对更优」：候选中排除所有跨机池对，
在剩余池对里按 P/D 归一化负载之和最小选择（并列按池名稳定排序）。
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

from ...env.topology import DECODE_POOLS, PREFILL_POOLS, is_local_pair


def select_pair_local(
    prefill_loads: Dict[str, float],
    decode_loads: Dict[str, float],
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    is_local: Optional[Callable[[str, str], bool]] = None,
) -> Tuple[str, str]:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    same_machine = is_local or is_local_pair
    candidates = [
        (p_name, d_name)
        for p_name in p_names
        for d_name in d_names
        if same_machine(p_name, d_name)
    ]
    # 极端情况下（没有同机池对）回退到全组合，保证仿真可继续
    if not candidates:
        candidates = [(p_name, d_name) for p_name in p_names for d_name in d_names]
    return min(
        candidates,
        key=lambda pair: (prefill_loads.get(pair[0], 0.0) + decode_loads.get(pair[1], 0.0), pair),
    )
