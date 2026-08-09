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

    async def update_load(self, compute_load: float, nic_load: float, nic_bandwidth: float):
        async with self.lock:
            if self.status:
                self.status.compute_load = compute_load
                self.status.nic_load = nic_load
                self.status.nic_bandwidth = nic_bandwidth
                self.status.last_collect_time = __import__('time').time()

    async def set_instance_id(self, instance_id: int):
        async with self.lock:
            if self.status:
                self.status.instance_id = instance_id
                self.status.registered = True