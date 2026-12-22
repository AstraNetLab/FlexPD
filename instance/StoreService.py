# gateway/instance/StoreService.py
import asyncio
from typing import Optional
from instance.store.instance_status import InstanceStatus

class Store:
    def __init__(self):
        self.status: Optional[InstanceStatus] = None
        self.lock = asyncio.Lock()

    async def set_status(self, status: InstanceStatus):
        async with self.lock:
            self.status = status

    async def get_status(self) -> Optional[InstanceStatus]:
        async with self.lock:
            return self.status

    async def update_load(self, prompt_tps: float, gen_tps: float,
                          kv_cache_usage: float, running_reqs: int, waiting_reqs: int,
                          gpu_util: float = 0.0, gpu_mem_usage: float = 0.0):
        async with self.lock:
            if self.status:
                self.status.prompt_tps = prompt_tps
                self.status.gen_tps = gen_tps
                self.status.kv_cache_usage = kv_cache_usage
                self.status.running_reqs = running_reqs
                self.status.waiting_reqs = waiting_reqs
                self.status.gpu_util = gpu_util
                self.status.gpu_mem_usage = gpu_mem_usage
                self.status.last_collect_time = __import__('time').time()

    async def set_instance_id(self, instance_id: int):
        async with self.lock:
            if self.status:
                self.status.instance_id = instance_id
                self.status.registered = True
