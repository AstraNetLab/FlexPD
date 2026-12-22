"""RL 适配层：把事件驱动仿真包装成 bandit/episode 视角的稳定接口。

env/simulator.py 仍是仿真引擎本体；这里提供 RL 侧常用的入口与类型，
避免训练/实验代码直接依赖具体实现细节。
"""
from __future__ import annotations

from typing import Dict

from ..env.simulator import PAIRS, BanditEnv
from .features import CompletedRecord, Observation, StepResult


def run_simulation(args) -> Dict:
    """按 args 跑完一整轮仿真，返回与 simulate() 相同格式的 result。"""
    env = BanditEnv()
    env.reset(seed=int(getattr(args, "seed", 0) or 0), args=args)
    while not env.done:
        env.step()
    return env.get_result()


__all__ = [
    "PAIRS",
    "BanditEnv",
    "CompletedRecord",
    "Observation",
    "StepResult",
    "run_simulation",
]
