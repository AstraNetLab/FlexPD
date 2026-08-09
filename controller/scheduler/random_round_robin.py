# controller/scheduler/random_round_robin.py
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
        """
        随机轮询算法（忽略网络状态）。
        network_states 保留用于未来扩展。
        """
        if not prefill_pools or not decode_pools:
            return None, None
        p_index = self.prefill_index % len(prefill_pools)
        d_index = self.decode_index % len(decode_pools)
        prefill = prefill_pools[p_index]
        decode = decode_pools[d_index]
        self.prefill_index = (self.prefill_index + 1) % len(prefill_pools)
        self.decode_index = (self.decode_index + 1) % len(decode_pools)
        return prefill, decode