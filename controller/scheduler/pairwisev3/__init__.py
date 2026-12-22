"""Pairwise Scorer v3 一级调度算法包。

用法：在 ControllerService 启动时调用 configure(store, config) 加载模型；
shutdown() 释放资源。SchedulerService 通过 importlib 动态加载 algorithm.Algorithm。

特征口径严格对齐 simulator_v3 的 v6（5 维 state + 6 维 pair）。
"""
import logging

from .config import PairwiseConfig
from . import algorithm
# SchedulerService 通过 getattr(module, "Algorithm") 动态加载，必须在包级导出
from .algorithm import Algorithm

log = logging.getLogger(__name__)


def configure(store, config: PairwiseConfig) -> None:
    """加载模型权重并初始化全局状态。"""
    algorithm._config = config

    # 初始化 RequestRanker（与训练侧窗口一致）
    algorithm._prompt_ranker = algorithm.RequestRanker(config.request_rank_window)
    algorithm._response_ranker = algorithm.RequestRanker(config.request_rank_window)

    algorithm._model_device = config.device

    if not config.checkpoint_path:
        log.error("[pairwisev3] 未配置 checkpoint_path，模型加载失败，将回退到 %s",
                  config.fallback_algorithm)
        algorithm._model = None
        return

    try:
        from .scorer import load_checkpoint
        model = load_checkpoint(config.checkpoint_path, map_location=config.device)
        model = model.to(config.device)
        algorithm._model = model
        log.info("[pairwisev3] 模型加载成功: %s (device=%s, state_dim=%d, pair_dim=%d)",
                 config.checkpoint_path, config.device,
                 model.state_dim, model.pair_dim)
    except Exception as e:
        log.error("[pairwisev3] 模型加载失败: %s，将回退到 %s", e, config.fallback_algorithm,
                  exc_info=True)
        algorithm._model = None


def shutdown() -> None:
    algorithm._model = None
    algorithm._config = None
    algorithm._prompt_ranker = None
    algorithm._response_ranker = None
    log.info("[pairwisev3] 已释放模型资源")
