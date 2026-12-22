# controller/scheduler/round_robin.py
"""轮询调度器（Round Robin）。

Prefill / Decode 各维护一个游标，按池列表顺序轮转，忽略网络状态；
``network_states`` 参数保留用于未来扩展。

历史名称 ``random_round_robin`` 已废弃——实现中从未包含随机性。
"""
from typing import List, Tuple, Optional, Dict
from controller.store.pool_info import PoolInfo
from controller.store.task import SchedulingTask
from controller.store.network_state import PoolNetworkState


class Algorithm:
    def __init__(self):
        self.prefill_index = 0
        self.decode_index = 0

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None
        p_index = self.prefill_index % len(prefill_pools)
        d_index = self.decode_index % len(decode_pools)
        prefill = prefill_pools[p_index]
        decode = decode_pools[d_index]
        self.prefill_index = (self.prefill_index + 1) % len(prefill_pools)
        self.decode_index = (self.decode_index + 1) % len(decode_pools)
        return prefill, decode
