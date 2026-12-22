"""经验缓冲区。

Transition: 一条轨迹记录
ReplayBuffer: 按 task_id 存 Transition，支持按 user_ip 填奖励
"""
import time
from collections import OrderedDict
from typing import Optional, List


class Transition:
    __slots__ = (
        "task_id", "user_ip",
        "global_state", "terms", "mask", "shape",
        "action_idx", "log_prob", "value",
        "input_tokens", "output_tokens",
        "timestamp",
        "reward", "step_reward", "slo_pass",
        "ttft", "tpot",
        "r_ttft", "r_tpot", "r_token",
    )

    def __init__(self, task_id, user_ip, global_state, terms, mask, shape,
                 action_idx, log_prob, value, input_tokens, output_tokens, timestamp):
        self.task_id = task_id
        self.user_ip = user_ip
        self.global_state = global_state
        self.terms = terms
        self.mask = mask
        self.shape = shape
        self.action_idx = action_idx
        self.log_prob = log_prob
        self.value = value
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.timestamp = timestamp
        self.reward = None
        self.step_reward = None
        self.slo_pass = False
        self.ttft = None
        self.tpot = None
        self.r_ttft = 0.0
        self.r_tpot = 0.0
        self.r_token = 0.0


class ReplayBuffer:
    def __init__(self, max_size: int = 2000):
        self.buffer: "OrderedDict[int, Transition]" = OrderedDict()
        self.max_size = max_size

    def add(self, trans: Transition):
        self.buffer[trans.task_id] = trans
        while len(self.buffer) > self.max_size:
            self.buffer.popitem(last=False)

    def fill_reward(self, user_ip: str, ttft: float, tpot: float) -> Optional[Transition]:
        """根据 user_ip 从最新往前找，填奖励。"""
        for tid in reversed(list(self.buffer.keys())):
            t = self.buffer[tid]
            if t.user_ip == user_ip and t.reward is None:
                t.ttft = ttft
                t.tpot = tpot
                return t
        return None

    def get_all(self) -> List[Transition]:
        return list(self.buffer.values())

    def ready_count(self) -> int:
        return sum(1 for t in self.buffer.values() if t.reward is not None)

    def get_ready_sorted(self) -> List[Transition]:
        ready = [t for t in self.buffer.values() if t.reward is not None]
        ready.sort(key=lambda t: t.timestamp)
        return ready

    def remove_with_reward(self):
        to_remove = [tid for tid, t in self.buffer.items() if t.reward is not None]
        for tid in to_remove:
            del self.buffer[tid]

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)