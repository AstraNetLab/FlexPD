"""AWR1 部署模块。

对接离线训练的 scheduler.pt，实时推理。
对外接口：
    Algorithm().select(prefill_pools, decode_pools, network_states, task)
    → (prefill_pool, decode_pool)

设计：与 controller/scheduler/awr 完全同构 ——
  · configure(store, config) 由 ControllerService 在启动时调用
  · Algorithm.__init__ 无参，从模块级 state 拿 config
"""
import logging
from . import state
from .algorithm import Algorithm
from .config import AWR1Config


def configure(store, config: AWR1Config) -> None:
    """在 ControllerService 启动时调用，注入 store 和 config。"""
    state.set_state(store, config)
    # 提前实例化，让模型在启动时加载（失败快速暴露）
    _ = Algorithm()
    logging.info("[AWR1] configure done")


def shutdown() -> None:
    logging.info("[AWR1] shutdown")


__all__ = ["Algorithm", "configure", "shutdown", "AWR1Config"]