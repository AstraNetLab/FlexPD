from typing import List, Optional
from gateway.decode.store.task import DecodeTask
from gateway.decode.store.instance_state import InstanceInfo

class Algorithm:
    def __init__(self):
        self.index = 0

    def select(self, instances: List[InstanceInfo], task: DecodeTask) -> Optional[InstanceInfo]:
        if not instances:
            return None
        idx = self.index % len(instances)
        self.index += 1
        return instances[idx]