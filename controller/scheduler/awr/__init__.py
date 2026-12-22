"""AWR (Advantage Weighted Regression) scheduler for FlexPD Controller.

工作流程：
  - 采集模式（mode="collect"）：
      多个采集器轮转采样，记录 (状态, 候选特征, 动作, 奖励) 到磁盘。
  - 推理模式（mode="inference"）：
      加载离线训练的模型，argmax 推理。

离线训练：
    python -m controller.scheduler.awr.offline_train --data <path> --output <path>

使用方式：
    1. ControllerService.lifespan 中调用 configure(store, config)
    2. SchedulerService 加载 controller.scheduler.awr
    3. 客户端 POST /v1/drl/reward 反馈 TTFT/TPOT（采集模式下用）
"""
import logging

from . import state
from .config import AWRConfig


def configure(store, config: AWRConfig):
    """由 ControllerService 调用，注入 Store 和 AWR 配置。

    注意：必须在创建 Scheduler 之前调用。
    """
    state.set_state(store, config)

    # 预创建实例
    from .algorithm import Algorithm
    Algorithm()

    logging.info(
        f"[AWR] Configured: mode={config.mode}, device={config.device}, "
        f"collect_max_samples={config.collect_max_samples}, "
        f"data_path={config.collect_data_path}"
    )


def shutdown():
    """由 ControllerService 调用，采集模式下会保存数据。"""
    try:
        from .algorithm import get_instance
        inst = get_instance()
        if inst is not None:
            inst.shutdown()
    except Exception as e:
        logging.error(f"[AWR] shutdown error: {e}")


# 暴露给 SchedulerService._load_algorithm
from .algorithm import Algorithm  # noqa: E402