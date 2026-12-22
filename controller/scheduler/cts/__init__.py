"""CTS 部署模块。

Contextual Thompson Sampling for PD-disaggregated LLM inference scheduling.

两种模式：
  · neural_ts  : 神经网络近似后验（真正的 DRL）
  · tabular_ts : 表格型 Beta 分布（零训练的兜底方案）

对外接口：
  Algorithm().select(prefill_pools, decode_pools, network_states, task)
      → (prefill_pool, decode_pool)
  Algorithm().receive_reward(user_ip, ttft, tpot)
"""
import logging
from . import state as _state
from .algorithm import Algorithm
from .config import CTSConfig


def configure(store, config: CTSConfig) -> None:
    """ControllerService 启动时调用。"""
    _state.set_state(store, config)
    _ = Algorithm()  # 触发单例初始化
    logging.info("[CTS] configured (algo=%s)", config.algorithm)


def shutdown() -> None:
    """关闭时保存状态。"""
    try:
        Algorithm().save_state()
    except Exception as e:
        logging.error("[CTS] shutdown save failed: %s", e)
    logging.info("[CTS] shutdown")


__all__ = ["Algorithm", "configure", "shutdown", "CTSConfig"]