"""
gateway/prefill/scheduler/jsq.py
================================
Token 加权 Join-Shortest-Queue（JSQ）实例级调度算法。

核心思想（对齐 PDSchedule 的 token-weighted JSQ）：
  - 每个请求的权重 = 其 prompt token 数；
  - 为每个 prefill 实例估算当前负载 = 已预约在途 token 数 + 上报的排队请求数；
  - 选负载最小的实例；并列时按游标轮询（round-robin）打散，避免所有同负载请求
    永久粘在同一实例上。

负载口径说明：
  - ``reserved_tokens`` 来自网关预约账本（本请求被选中后会记入，下一个请求可见），
    是真正 token 加权的在途量；
  - ``queue_count = running_reqs + waiting_reqs`` 来自实例心跳上报，是请求数口径，
    作为次级负载项（数量级远小于 token 数，主要起 tie-break 作用）。

如果未注入 store（账本不可用），自动退化为按 ``queue_count`` 最小选实例。
"""

from typing import List, Optional

from gateway.prefill.store.task import PrefillTask
from gateway.prefill.store.instance_state import InstanceInfo
from common.scheduling import algo_helpers as H


class Algorithm:
    def __init__(self):
        self._store = None
        self._rr = 0  # 并列时的轮询游标

    def configure(self, cfg) -> None:
        """注入网关 store（用于读取在途预约量）。"""
        self._store = H.get_store(cfg)

    def select(self, instances: List[InstanceInfo], task: PrefillTask) -> Optional[InstanceInfo]:
        if not instances:
            return None

        # 本请求的权重：prompt token 数（用于选中后预约，这里仅用于日志/潜在扩展）
        prompt_tokens = H.extract_prompt_tokens(task, default=0)

        # 计算每个实例的负载得分
        scored = []
        for inst in instances:
            reserved = H.reserved_sync(self._store, inst.instance_id)
            q = H.queue_count(inst)
            # 主项：在途预约 token（token 加权）；次项：排队请求数
            load = reserved + float(q)
            scored.append((load, q, inst))

        # 最小负载
        min_load = min(s[0] for s in scored)
        candidates = [s for s in scored if s[0] == min_load]

        # 并列轮询：在最小负载候选中按游标选一个
        idx = self._rr % len(candidates)
        self._rr += 1
        chosen = candidates[idx][2]
        return chosen
