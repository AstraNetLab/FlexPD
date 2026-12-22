"""PPO scheduler for FlexPD Controller。

使用方式：
    1. ControllerService.lifespan 中调用 configure(store, config)
    2. SchedulerService 加载 controller.scheduler.ppo
    3. 客户端 POST /v1/drl/reward 反馈 TTFT/TPOT
"""
import logging

from . import state
from .config import PPOConfig


def configure(store, config: PPOConfig):
    """由 ControllerService 调用，注入 Store 和 PPO 配置。

    注意：必须在创建 Scheduler 之前调用。
    """
    state.set_state(store, config)

    # 预创建实例，保证 SchedulerService 加载时拿到同一个实例
    from .algorithm import Algorithm
    Algorithm()

    logging.info(
        f"[PPO] Configured: device={config.device}, "
        f"training_mode={config.training_mode}, "
        f"episode_length={config.episode_length}, "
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
        logging.error(f"[PPO] shutdown error: {e}")


# 暴露给 SchedulerService._load_algorithm
from .algorithm import Algorithm  # noqa: E402