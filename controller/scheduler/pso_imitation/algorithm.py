"""PSO 模仿学习调度算法（纯推理，加载离线训练的模型）。"""
import os
import time
import random
import logging
from typing import Dict, List, Optional, Tuple

import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from controller.scheduler.pso_imitation.config import PSOImitationConfig
from controller.scheduler.pso_imitation.model import PDMatchingModel
from controller.scheduler.cb.state_builder import StateBuilder, build_model_input_from_state

_store = None
_config: Optional[PSOImitationConfig] = None
_state_builder: Optional[StateBuilder] = None
_model: Optional[PDMatchingModel] = None
_logger: Optional[logging.Logger] = None
_device = None


def configure(store, config: PSOImitationConfig):
    global _store, _config, _state_builder, _model, _logger, _device

    _store = store
    _config = config

    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    if config.model_path and not os.path.isabs(config.model_path):
        config.model_path = os.path.join(_project_root, config.model_path)

    # 日志
    import sys
    _logger = logging.getLogger('PSOImitation')
    _logger.setLevel(logging.INFO)
    if not _logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        _logger.addHandler(ch)

    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _logger.info("=" * 60)
    _logger.info("配置 PSO 模仿学习调度器（纯推理模式）")
    _logger.info(f"设备: {_device}")

    # 加载模型
    input_dim = config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim
    _model = PDMatchingModel(input_dim=input_dim, hidden_dims=list(config.hidden_dims)).to(_device)

    if os.path.exists(config.model_path):
        try:
            _model.load_state_dict(torch.load(config.model_path, map_location=_device))
            _model.eval()
            _logger.info(f"✅ 模型加载成功: {config.model_path}")
        except Exception as e:
            _logger.error(f"❌ 模型加载失败: {e}")
            _model = None
    else:
        _logger.warning(f"⚠️ 模型文件不存在: {config.model_path}")
        _model = None

    _state_builder = StateBuilder(recent_request_window=50, ttft_slo_ms=1500.0)
    _logger.info("PSO 模仿学习调度器配置完成")
    _logger.info("=" * 60)


def is_configured() -> bool:
    return _model is not None and _config is not None


def shutdown():
    pass


class Algorithm:
    """PSO 模仿学习调度算法（纯推理）。"""

    def __init__(self):
        pass

    def select(
            self,
            prefill_pools: List[PoolInfo],
            decode_pools: List[PoolInfo],
            network_states: Dict[Tuple[int, int], PoolNetworkState],
            task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        if not is_configured():
            return random.choice(prefill_pools), random.choice(decode_pools)

        # 构建 state
        _state_builder.update_request_window(task)
        state = _state_builder.build_state(prefill_pools, decode_pools, network_states, task)
        if state is None:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)

        # 模型推理
        with torch.no_grad():
            pair_input = build_model_input_from_state(state).to(_device)
            scores = _model(pair_input)  # (M*N,)
            action = int(torch.argmax(scores).item())

        _logger.debug(f"PSO模型预测: action={action}, max_score={scores[action].item():.4f}")

        i = action // N
        j = action % N
        return prefill_pools[i], decode_pools[j]