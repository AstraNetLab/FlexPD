"""Pairwise Scorer 一级调度算法包。

用法：在 ControllerService 启动时调用 configure(store, config) 加载模型；
shutdown() 释放资源。SchedulerService 通过 importlib 动态加载 algorithm.Algorithm。
"""
import logging

from .config import PairwiseConfig
from . import algorithm
# SchedulerService 通过 getattr(module, "Algorithm") 动态加载，必须在包级导出
from .algorithm import Algorithm

log = logging.getLogger(__name__)


def configure(store, config: PairwiseConfig) -> None:
    """先在局部变量中完成加载，再一次性发布，保证重载失败不影响旧模型。"""
    if not config.checkpoint_path:
        raise ValueError("[pairwise] 未配置 checkpoint_path")

    from .scorer import load_checkpoint

    # 准备阶段：所有可能失败的操作均不修改 algorithm 的模块级运行状态。
    model = load_checkpoint(config.checkpoint_path, map_location=config.device)
    model = model.to(config.device)
    prompt_ranker = algorithm.RequestRanker(config.request_rank_window)
    response_ranker = algorithm.RequestRanker(config.request_rank_window)

    # 发布阶段：Scheduler 的切换锁已排除并发推理。
    algorithm._config = config
    algorithm._model_device = config.device
    algorithm._prompt_ranker = prompt_ranker
    algorithm._response_ranker = response_ranker
    algorithm._model = model
    log.info("[pairwise] 模型加载成功: %s (device=%s, state_dim=%d, pair_dim=%d)",
             config.checkpoint_path, config.device,
             model.state_dim, model.pair_dim)


def shutdown() -> None:
    algorithm._model = None
    algorithm._config = None
    algorithm._prompt_ranker = None
    algorithm._response_ranker = None
    log.info("[pairwise] 已释放模型资源")
