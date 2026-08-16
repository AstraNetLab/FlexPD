"""
sim_env.py - 强化学习环境异步接口定义与基类
支持异步动作执行，action_id 用于匹配奖励。
"""
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
import torch

class SimEnv(ABC):
    """异步强化学习环境抽象基类"""

    @abstractmethod
    def reset(self) -> dict:
        """
        重置环境，返回初始状态。
        状态格式：
        {
            'req_feat': torch.Tensor of shape (5,),
            'p_feat':   torch.Tensor of shape (M, 3),
            'd_feat':   torch.Tensor of shape (N, 3),
            'net_feat': torch.Tensor of shape (M, N, 2)
        }
        """
        pass

    @abstractmethod
    def get_state(self) -> dict:
        """获取当前环境状态（非重置，用于观测）。"""
        pass

    @abstractmethod
    def take_action(self, action: int) -> int:
        """
        执行动作（非阻塞），立即返回该动作的标识符 action_id。
        环境内部开始异步处理，后续可通过 check_rewards() 获取结果。
        """
        pass

    @abstractmethod
    def check_rewards(self) -> List[Tuple[int, float, bool, dict]]:
        """
        检查所有已完成的动作结果。
        返回一个列表，每个元素为 (action_id, reward, done, next_state)。
        未完成的动作不返回，已完成的动作只返回一次，环境内部自动清理。
        如果没有任何完成的，返回空列表。
        """
        pass

    @abstractmethod
    def get_action_space_size(self) -> int:
        """返回动作空间大小 = Prefill * Decode"""
        pass