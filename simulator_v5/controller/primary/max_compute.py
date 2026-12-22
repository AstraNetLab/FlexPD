"""最大算力一级调度基线。"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from ...env.topology import DECODE_POOLS, PREFILL_POOLS


def select_pair_max_compute(
    prefill_names: Optional[Sequence[str]] = None,
    decode_names: Optional[Sequence[str]] = None,
    prefill_specs: Optional[Dict] = None,
    decode_specs: Optional[Dict] = None,
) -> Tuple[str, str]:
    """最大算力基线：P 选 flops 最大的池，D 选内存带宽最大的池。"""
    p_specs = prefill_specs if prefill_specs is not None else PREFILL_POOLS
    d_specs = decode_specs if decode_specs is not None else DECODE_POOLS
    p_names = list(prefill_names) if prefill_names else list(p_specs)
    d_names = list(decode_names) if decode_names else list(d_specs)
    p_name = max(p_names, key=lambda name: (p_specs[name].flops, name))
    d_name = max(d_names, key=lambda name: (d_specs[name].mem_bandwidth, name))
    return p_name, d_name
