"""
最小负载调度器（Least Load Scheduler）。
选择 Prefill 池中负载最小的池，Decode 池随机选择或也选择负载最小的。
"""

import random
from typing import Dict, List, Optional, Tuple

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask


class Algorithm:
    """最小负载调度算法（单文件实现）。"""

    def __init__(self, decode_aware: bool = True):
        """
        Args:
            decode_aware: True 则 Decode 池也选负载最小的，False 则随机选
        """
        self.decode_aware = decode_aware
        self._counter = 0

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        # 1. 选 Prefill 池：负载最低的
        prefill_pool = min(prefill_pools, key=lambda p: p.compute_load)

        # 2. 选 Decode 池：如果 decode_aware=True，选负载最低的；否则随机轮询
        if self.decode_aware:
            decode_pool = min(decode_pools, key=lambda p: p.compute_load)
        else:
            self._counter += 1
            decode_pool = decode_pools[self._counter % len(decode_pools)]

        return prefill_pool, decode_pool