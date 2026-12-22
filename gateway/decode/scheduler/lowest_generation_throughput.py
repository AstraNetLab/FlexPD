"""
gateway/decode/scheduler/lowest_generation_throughput.py
========================================================
Decode 实例级兜底算法：选生成吞吐量（gen_tps）最低的实例，即当前最空闲的解码器。

用途：当 profile 不可用时作为 slo_aware_decode 的退化策略，也可独立配置使用。
选择规则：gen_tps 最低 → 并列时 running+waiting 最少 → 再并列按轮询游标打散。
"""

from typing import List, Optional

from gateway.decode.store.task import DecodeTask
from gateway.decode.store.instance_state import InstanceInfo
from common.scheduling import algo_helpers as H


class Algorithm:
    def __init__(self):
        self._rr = 0

    def configure(self, cfg) -> None:
        # 该算法不依赖 profile / store，保留 configure 接口以兼容统一加载流程
        return

    def select(self, instances: List[InstanceInfo], task: DecodeTask) -> Optional[InstanceInfo]:
        if not instances:
            return None

        scored = [(H.gen_tps(inst), H.queue_count(inst), inst) for inst in instances]
        best_tps = min(s[0] for s in scored)
        cand = [s for s in scored if s[0] == best_tps]
        idx = self._rr % len(cand)
        self._rr += 1
        return cand[idx][2]
