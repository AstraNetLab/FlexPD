"""轮询一级调度：在固定的 9 个 (P, D) 组合上顺序轮询。"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from ...env.topology import DECODE_POOLS, PREFILL_POOLS


def select_pair_round_robin(
    rr_index: int,
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
) -> Tuple[str, str, int]:
    p_names = list(prefill_names) if prefill_names else list(PREFILL_POOLS)
    d_names = list(decode_names) if decode_names else list(DECODE_POOLS)
    pairs = [(p_name, d_name) for p_name in p_names for d_name in d_names]
    p_name, d_name = pairs[rr_index % len(pairs)]
    return p_name, d_name, rr_index + 1
