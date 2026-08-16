# controller/scheduler/drl/buffer.py
"""经验回放缓冲区。

从 test/drl/train.py 的 ReplayBuffer 移植，保持接口一致。
"""
import os
import random
import threading
from collections import deque

import torch


class ReplayBuffer:
    """线程安全的经验回放缓冲区。

    push 由 event loop（receive_reward）调用，sample 由 trainer 线程调用，
    因此需要加锁。
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        self._lock = threading.Lock()

    def push(self, state, action, reward, next_state, done):
        """存入一条 transition。

        state / next_state: dict（含 p_feat / d_feat / net_feat / req_feat 张量）
        action: int（展平后的 M*N 索引）
        reward: float
        done: bool
        """
        with self._lock:
            self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        with self._lock:
            batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return list(states), list(actions), list(rewards), list(next_states), list(dones)

    def __len__(self):
        return len(self.buffer)

    def save(self, path: str):
        torch.save(list(self.buffer), path)

    def load(self, path: str):
        if os.path.exists(path):
            data = torch.load(path, map_location='cpu')
            self.buffer = deque(data, maxlen=self.capacity)
