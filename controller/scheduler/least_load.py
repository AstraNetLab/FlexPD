# controller/scheduler/least_load.py
"""
最小负载调度器（Least Load Scheduler）。

选择 compute_load 最小的 Prefill 池；Decode 池默认同样选负载最小，
也可通过 decode_aware=False 退化为轮询。

说明：当前网关上报的 compute_load 是未截断的原始比值（可 >1，
上限 10.0），本算法只做相对比较，不做截断，因此不受影响。
"""

from typing import Dict, List, Optional, Tuple

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask


def _load(pool: PoolInfo) -> float:
    """读取池负载，容忍缺字段 / None，避免比较时抛 TypeError。"""
    return float(getattr(pool, "compute_load", 0.0) or 0.0)


class Algorithm:
    """最小负载调度算法（单文件实现）。"""

    def __init__(self, decode_aware: bool = True):
        """
        Args:
            decode_aware: True 则 Decode 池也选负载最小的，False 则轮询选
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

        prefill_pool = min(prefill_pools, key=_load)

        if self.decode_aware:
            decode_pool = min(decode_pools, key=_load)
        else:
            decode_pool = decode_pools[self._counter % len(decode_pools)]
            self._counter = (self._counter + 1) % len(decode_pools)

        return prefill_pool, decode_pool
