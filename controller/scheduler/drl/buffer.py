"""经验回放缓冲区（线程安全）。"""
import os
import random
import threading
from collections import deque

import torch


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        self._lock = threading.Lock()

    def push(self, state, action, reward, next_state, done):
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