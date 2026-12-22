# controller/scheduler/max_capability.py
"""
最大算力调度器（Max Capability Scheduler）。

Prefill 阶段是计算瓶颈，选 FLOPS 最大的池；
Decode 阶段是显存带宽瓶颈，选 MEM_BW 最大的池。
两者独立选择，忽略实时负载与网络状态。
"""
from typing import List, Tuple, Optional, Dict
from controller.store.pool_info import PoolInfo
from controller.store.task import SchedulingTask
from controller.store.network_state import PoolNetworkState


class Algorithm:
    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        prefill = max(prefill_pools, key=lambda p: float(getattr(p, "flops", 0.0) or 0.0))
        decode = max(decode_pools, key=lambda p: float(getattr(p, "mem_bw", 0.0) or 0.0))
        return prefill, decode
