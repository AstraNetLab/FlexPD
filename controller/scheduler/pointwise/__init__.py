"""Pointwise Scorer 一级调度算法包。

用法：ControllerService 启动时调用 configure(store, config) 加载模型与日志；
shutdown() 释放资源。SchedulerService 通过 importlib 动态加载 algorithm.Algorithm，
因此 Algorithm 必须在包级导出。

特征口径对齐 simulator_v5 的 v6（11 维逐候选扁平特征）。
"""
import logging

from .config import PointwiseConfig
from . import algorithm
# SchedulerService 通过 getattr(module, "Algorithm") 动态加载，必须在包级导出
from .algorithm import Algorithm

log = logging.getLogger(__name__)


def configure(store, config: PointwiseConfig) -> None:
    """加载模型权重、初始化滑窗 ranker 与调度日志。"""
    algorithm._config = config
    algorithm.reset_ranker(500)
    algorithm.use_checkpoint(config)
    algorithm.open_logger(config)
    log.info(
        "[pointwise] configured: checkpoint=%s device=%s topk=%d log=%s(every_n=%d)",
        config.checkpoint_path, config.device, config.topk,
        config.log_path if config.log_enabled else "off", config.log_every_n,
    )


def shutdown() -> None:
    algorithm.close_logger()
    algorithm.set_model(None)
    algorithm._config = None
    algorithm._prompt_ranker = None
    algorithm._response_ranker = None
    log.info("[pointwise] 已释放模型与日志资源")


__all__ = ["Algorithm", "PointwiseConfig", "configure", "shutdown"]
