import torch
import numpy as np
import queue
import threading
import time
from sim_env import SimEnv


class TestSimEnv(SimEnv):
    """每个PD对 模型输入维度 13 """

    def __init__(self, num_requests=100, M=10, N=10):
        self.M, self.N = M, N
        self.num_requests = num_requests
        self.action_space = M * N
        self.req_idx = 0
        self.p_feat = torch.randn(M, 2)
        self.d_feat = torch.randn(N, 2)
        self.net_feat = torch.randn(M, N, 1)
        self.requests = torch.randn(num_requests, 2)
        self.current_state = None
        self._update_state()
        self.next_id = 0
        self.pending = {}
        self.result_q = queue.Queue()

    def _update_state(self):
        """根据当前 req_idx 构建状态"""
        if self.req_idx < self.num_requests:
            self.current_state = {
                'req_feat': self.requests[self.req_idx],
                'p_feat': self.p_feat,
                'd_feat': self.d_feat,
                'net_feat': self.net_feat
            }
        else:
            self.current_state = None

    def reset(self):
        self.req_idx = 0
        self.p_feat = torch.randn(self.M, 2)
        self.d_feat = torch.randn(self.N, 2)
        self.net_feat = torch.randn(self.M, self.N, 1)
        self.requests = torch.randn(self.num_requests, 2)
        self._update_state()
        self.pending.clear()
        while not self.result_q.empty():
            try:
                self.result_q.get_nowait()
            except:
                break
        return self.current_state

    def get_state(self):
        """
        【核心修改】每次调用都主动刷新状态。
        这保证了即使在两次动作之间系统参数被外部修改，也能实时反映。
        """
        self._update_state()  # 确保返回的是最新缓存
        return self.current_state

    def get_action_space_size(self):
        return self.action_space

    def take_action(self, action):
        aid = self.next_id
        self.next_id += 1
        current_req_idx = self.req_idx

        # 保存动作前的状态（用于训练）
        state_before = self.current_state
        self.pending[aid] = (state_before, action, current_req_idx)

        # 【你的观点】动作发出，立即推进请求索引（不会错过请求）
        next_idx = current_req_idx + 1
        if next_idx < self.num_requests:
            self.req_idx = next_idx
        else:
            self.req_idx = self.num_requests

        # 异步计算奖励（与状态推进完全解耦）
        def worker(idx):
            time.sleep(0.01)  # 模拟计算延迟
            reward = np.random.randn()
            done = (idx + 1 >= self.num_requests)
            self.result_q.put((aid, reward, done))

        threading.Thread(target=worker, args=(current_req_idx,)).start()
        return aid

    def check_rewards(self):
        """
        【核心修改】只负责收奖励，绝对不改 req_idx。
        """
        results = []
        while not self.result_q.empty():
            aid, reward, done = self.result_q.get_nowait()
            results.append((aid, reward, done))
            if aid in self.pending:
                # 仅清理 pending，不修改状态
                del self.pending[aid]
        return results