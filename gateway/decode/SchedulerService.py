import importlib
import logging
from typing import Optional, List
from gateway.decode.StoreService import Store
from gateway.decode.store.task import DecodeTask
from gateway.decode.store.instance_state import InstanceInfo

class Scheduler:
    def __init__(self, store: Store, algorithm_name: str):
        self.store = store
        self.algorithm = self._load_algorithm(algorithm_name)

    def _load_algorithm(self, name: str):
        try:
            module = importlib.import_module(f"gateway.decode.scheduler.{name}")
            algorithm_class = getattr(module, "Algorithm")
            return algorithm_class()
        except Exception as e:
            logging.error(f"Failed to load algorithm {name}: {e}, using fallback")
            from gateway.decode.scheduler.random_round_robin import Algorithm
            return Algorithm()

    async def schedule(self, task: DecodeTask, instances: List[InstanceInfo]) -> Optional[InstanceInfo]:
        """从实例列表中选择一个实例"""
        return self.algorithm.select(instances, task)