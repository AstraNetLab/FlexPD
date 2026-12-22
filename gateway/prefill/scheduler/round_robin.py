"""gateway/prefill/scheduler/round_robin.py
========================================
纯 Round Robin：按实例列表顺序依次轮转，不做随机、不看负载。

历史名称 ``random_round_robin`` 已废弃——实现中从未包含随机性。
"""

from typing import List, Optional

from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.task import PrefillTask


class Algorithm:
    def __init__(self):
        self.index = 0

    def select(self, instances: List[InstanceInfo], task: PrefillTask) -> Optional[InstanceInfo]:
        if not instances:
            return None
        chosen = instances[self.index % len(instances)]
        self.index = (self.index + 1) % len(instances)
        return chosen
