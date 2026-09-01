"""CB 调度算法（监督学习版，无 MDP 依赖）。"""
import os
import time
import random
import logging
import threading
from typing import Dict, List, Optional, Tuple

import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from controller.scheduler.cb.config import CBConfig
from controller.scheduler.cb.model import PDMatchingModel
from controller.scheduler.cb.state_builder import StateBuilder, build_model_input_from_state
from controller.scheduler.cb.reward import compute_reward_detailed
from controller.scheduler.cb.trainer import CBTrainer, setup_logging

_store = None
_config: Optional[CBConfig] = None
_state_builder: Optional[StateBuilder] = None
_trainer: Optional[CBTrainer] = None
_logger: Optional[logging.Logger] = None
_device = None

_pending: Dict[str, tuple] = {}
_pending_lock = threading.Lock()
_train_steps = 0


def configure(store, config: CBConfig):
    global _store, _config, _state_builder, _trainer, _logger, _device

    _store = store
    _config = config

    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    if config.model_path and not os.path.isabs(config.model_path):
        config.model_path = os.path.join(_project_root, config.model_path)

    save_dir = os.path.dirname(os.path.abspath(config.model_path))
    plot_dir = config.plot_dir or save_dir

    _logger = setup_logging(save_dir)
    _logger.info("=" * 60)
    _logger.info("配置 CB 调度器（监督学习模式）")

    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    input_dim = config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim
    model = PDMatchingModel(
        input_dim=input_dim,
        hidden_dims=list(config.hidden_dims),
        dropout=config.dropout,
    ).to(_device)

    if os.path.exists(config.model_path):
        try:
            model.load_state_dict(torch.load(config.model_path, map_location=_device))
            _logger.info(f"加载已有模型: {config.model_path}")
        except Exception as e:
            _logger.error(f"模型加载失败: {e}")

    _state_builder = StateBuilder(
        recent_request_window=config.recent_request_window,
        ttft_slo_ms=config.ttft_slo_ms,
    )

    _trainer = CBTrainer(model, config, _logger, _device, plot_dir)
    if config.train_mode:
        _trainer.start()

    _logger.info(f"初始 epsilon: {config.epsilon_start}")
    _logger.info("CB 配置完成")
    _logger.info("=" * 60)


def is_configured() -> bool:
    return _trainer is not None and _config is not None


def shutdown():
    if _trainer:
        _trainer.stop()


class Algorithm:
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

        global _train_steps

        _state_builder.update_request_window(task)
        state = _state_builder.build_state(prefill_pools, decode_pools, network_states, task)
        if state is None:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)
        action_space = M * N

        # ε-greedy 探索
        epsilon = _trainer.get_epsilon(_train_steps)
        if random.random() < epsilon:
            action = random.randrange(action_space)
            _logger.debug(f"随机探索 action={action}, eps={epsilon:.3f}")
        else:
            with torch.no_grad():
                pair_input = build_model_input_from_state(state).to(_device)
                scores = _trainer.get_inference_model()(pair_input)
                action = int(torch.argmax(scores).item())

        # 记录 epsilon（用于绘图）
        _trainer.record_epsilon(epsilon)

        # 并发控制 + 记录 pending（CB 只需要 state 和 action，不需要 next_state）
        with _pending_lock:
            now = time.time()
            expired = [ip for ip, (_, _, ts, _) in _pending.items() if now - ts > _config.pending_timeout]
            for ip in expired:
                _pending.pop(ip, None)

            if len(_pending) >= _config.max_pending_actions:
                _logger.warning(f"Pending 超限 ({len(_pending)}), 随机选择")
                i = random.randrange(M)
                j = random.randrange(N)
                return prefill_pools[i], decode_pools[j]

            _pending[task.user_ip] = (state, action, time.time(), task)

        _train_steps += 1

        i = action // N
        j = action % N
        return prefill_pools[i], decode_pools[j]

    async def receive_reward(self, user_ip: str, ttft: float, tpot: float):
        if not is_configured():
            return

        with _pending_lock:
            entry = _pending.pop(user_ip, None)

        if entry is None:
            _logger.warning(f"未知 user_ip: {user_ip}")
            return

        state, action, timestamp, task = entry

        if time.time() - timestamp > _config.pending_timeout:
            _logger.debug(f"超时丢弃: {user_ip}")
            return

        # ===== 从 state 中提取排名数据 =====
        req_rank = state['req_feat'][0].item()
        M = state['p_feat'].shape[0]
        N = state['d_feat'].shape[0]
        i = action // N
        j = action % N

        p_flops_rank = state['p_feat'][i][0].item()
        p_load = state['p_feat'][i][1].item()
        d_membw_rank = state['d_feat'][j][0].item()
        d_load = state['d_feat'][j][1].item()
        latency_rank = state['net_feat'][i][j][0].item()
        bandwidth_rank = state['net_feat'][i][j][1].item()
        # ======================================

        # ===== 计算奖励 =====
        detail = compute_reward_detailed(
            ttft_ms=ttft, tpot_ms=tpot,
            ttft_slo_ms=_config.ttft_slo_ms,
            tpot_slo_ms=_config.tpot_slo_ms,
            ttft_weight=_config.ttft_weight,
            tpot_weight=_config.tpot_weight,
            req_rank=req_rank,
            p_flops_rank=p_flops_rank,
            p_load=p_load,
            d_membw_rank=d_membw_rank,
            d_load=d_load,
            latency_rank=latency_rank,
            bandwidth_rank=bandwidth_rank,
            pso_reward_weight=getattr(_config, 'pso_reward_weight', 0.35),
        )
        reward = detail['reward']
        # =====================

        # 入队训练（无 next_state，无 done）
        epsilon = _trainer.get_epsilon(_trainer.train_steps)
        _trainer.enqueue(
            state=state,
            action=action,
            reward=reward,
            ttft=ttft,
            tpot=tpot,
            ttft_ratio=detail['ttft_ratio'],
            tpot_ratio=detail['tpot_ratio'],
            epsilon=epsilon,
        )

        _logger.info(
            f"收到奖励: {user_ip} | reward={reward:.4f} | "
            f"TTFT={ttft:.1f}ms (ratio={detail['ttft_ratio']:.2f}) | "
            f"TPOT={tpot:.1f}ms (ratio={detail['tpot_ratio']:.2f}) | "
            f"pso_score={detail['pso_score']:.3f} | "
            f"ability={detail['ability_match']:.3f} | "
            f"load={detail['load_score']:.3f} | net={detail['network_score']:.3f}"
        )