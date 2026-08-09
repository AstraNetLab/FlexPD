# controller/SchedulerService.py
import importlib
import logging
from typing import Optional, Tuple, Dict
from controller.StoreService import Store
from controller.store.task import SchedulingTask
from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState


class Scheduler:
    def __init__(self, store: Store, algorithm_name: str):
        self.store = store
        self.algorithm = self._load_algorithm(algorithm_name)

    def _load_algorithm(self, name: str):
        try:
            module = importlib.import_module(f"controller.scheduler.{name}")
            algorithm_class = getattr(module, "Algorithm")
            return algorithm_class()
        except Exception as e:
            logging.error(f"Failed to load algorithm {name}: {e}, using fallback")
            from controller.scheduler.random_round_robin import Algorithm
            return Algorithm()

    async def schedule(self, task: SchedulingTask) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        """
        调度核心：获取池列表 + 网络状态表，一并交给算法。
        算法可以自由选择使用哪些信息。
        """
        prefill_pools = await self.store.get_pools_by_type(PoolType.PREFILL)
        decode_pools = await self.store.get_pools_by_type(PoolType.DECODE)
        # 获取完整网络状态字典 (prefill_id, decode_id) -> PoolNetworkState
        network_states = await self.store.get_all_network_states()
        return self.algorithm.select(prefill_pools, decode_pools, network_states, task)