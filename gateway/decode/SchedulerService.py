"""Decode 网关实例级调度器：复用共享 GatewayScheduler 基类。"""

from typing import Optional, Dict, Any

from common.scheduling import GatewayScheduler
from gateway.decode.StoreService import Store


class Scheduler(GatewayScheduler):
    MODULE_PATH = "gateway.decode.scheduler"

    def __init__(self, store: Store, algorithm_name: str,
                 algorithm_config: Optional[Dict[str, Any]] = None):
        super().__init__(store, self.MODULE_PATH, algorithm_name, algorithm_config)
