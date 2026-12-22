"""CB (Contextual Bandit) scheduler for FlexPD Controller。

与 PPO 的区别：
  - CB 只考虑单步奖励，不考虑跨请求的长期回报
  - advantage = r - V(s)，不用 GAE
  - 无 episode bonus，奖励只有单步奖励

使用方式：
    1. ControllerService.lifespan 中调用 configure(store, config)
    2. SchedulerService 加载 controller.scheduler.cb
    3. 客户端 POST /v1/drl/reward 反馈 TTFT/TPOT
"""
import logging

from . import state
from .config import CBConfig


def configure(store, config: CBConfig):
    """由 ControllerService 调用，注入 Store 和 CB 配置。

    注意：必须在创建 Scheduler 之前调用。
    """
    state.set_state(store, config)

    # 预创建实例，保证 SchedulerService 加载时拿到同一个实例
    from .algorithm import Algorithm
    Algorithm()

    logging.info(
        f"[CB] Configured: device={config.device}, "
        f"training_mode={config.training_mode}, "
        f"update_threshold={config.update_threshold}, "
        f"sync_interval={config.sync_interval}"
    )


def shutdown():
    """由 ControllerService 调用，保存 checkpoint。"""
    try:
        from .algorithm import get_instance
        inst = get_instance()
        if inst is not None:
            inst.shutdown()
    except Exception as e:
        logging.error(f"[CB] shutdown error: {e}")


# 暴露给 SchedulerService._load_algorithm
from .algorithm import Algorithm  # noqa: E402