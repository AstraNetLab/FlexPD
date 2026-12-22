"""全实例配对轮询：把 (P 实例, D 实例) 全组合展开后固定顺序轮询。"""
from __future__ import annotations

from typing import List, Tuple


def next_global_pair(
    global_pairs: List[Tuple[str, str, str, str]], index: int,
) -> Tuple[Tuple[str, str, str, str], int]:
    """按固定顺序返回下一个 (P 池, P 实例, D 池, D 实例) 组合及新游标。"""
    if not global_pairs:
        raise RuntimeError("global_pair_round_robin: 没有可用实例组合")
    item = global_pairs[index % len(global_pairs)]
    return item, index + 1
