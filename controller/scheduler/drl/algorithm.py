"""DRL 调度算法（DQN 版本）。"""
import os
import time
import random
import asyncio
import logging
import threading
from typing import Dict, List, Optional, Tuple

import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from controller.scheduler.drl.config import DRLConfig
from controller.scheduler.drl.model import PDMatchingModel
from controller.scheduler.drl.state_builder import StateBuilder, build_model_input_from_state
from controller.scheduler.drl.reward import compute_reward_detailed
from controller.scheduler.drl.trainer import DRLTrainer, setup_logging

_store = None
_config: Optional[DRLConfig] = None
_state_builder: Optional[StateBuilder] = None
_trainer: Optional[DRLTrainer] = None
_logger: Optional[logging.Logger] = None
_device = None

_pending: Dict[str, tuple] = {}
_pending_lock = threading.Lock()
_train_steps = 0


def configure(store, config: DRLConfig):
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
    _logger.info("配置 DRL DQN 调度器")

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

    _trainer = DRLTrainer(model, config, _logger, _device, plot_dir)
    if config.train_mode:
        _trainer.start()

    _logger.info(f"初始 epsilon: {config.epsilon_start}")
    _logger.info(f"推理模型同步频率: 每 {config.inference_sync_freq} 次训练会话")
    _logger.info("DRL 配置完成")
    _logger.info("=" * 60)


def is_configured() -> bool:
    return _trainer is not None and _config is not None


def shutdown():
    if _trainer:
        _trainer.stop()


class Algorithm:
    def __init__(self):
        self._pending_next_state_tasks: Dict[str, asyncio.Task] = {}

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

        # 1. 构建当前状态
        _state_builder.update_request_window(task)
        state = _state_builder.build_state(prefill_pools, decode_pools, network_states, task)
        if state is None:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)
        action_space = M * N

        # 2. ε-greedy 选择动作
        epsilon = _trainer.get_epsilon(_train_steps)
        if random.random() < epsilon:
            action = random.randrange(action_space)
            _logger.debug(f"随机探索 action={action}, eps={epsilon:.3f}")
        else:
            with torch.no_grad():
                pair_input = build_model_input_from_state(state).to(_device)
                scores = _trainer.get_inference_model()(pair_input)
                action = int(torch.argmax(scores).item())

        # 记录当前 epsilon（用于绘图）
        _trainer.record_epsilon(epsilon)

        # 3. 记录 pending（next_state 暂为空，由异步任务填充）
        with _pending_lock:
            # 清理超时
            now = time.time()
            expired = [ip for ip, (_, _, _, ts, _) in _pending.items() if now - ts > _config.pending_timeout]
            for ip in expired:
                _pending.pop(ip, None)

            if len(_pending) >= _config.max_pending_actions:
                _logger.warning(f"Pending 超限 ({len(_pending)}), 随机选择")
                i = random.randrange(M)
                j = random.randrange(N)
                return prefill_pools[i], decode_pools[j]

            _pending[task.user_ip] = (state, action, None, time.time(), task)

        _train_steps += 1

        # 4. 异步延迟获取 next_state
        asyncio.create_task(
            self._fetch_next_state_delayed(
                user_ip=task.user_ip,
                prefill_pools=prefill_pools,
                decode_pools=decode_pools,
                network_states=network_states,
                task=task,
                delay_ms=_config.next_state_delay_ms
            )
        )

        i = action // N
        j = action % N
        return prefill_pools[i], decode_pools[j]

    async def _fetch_next_state_delayed(self, user_ip, prefill_pools, decode_pools,
                                        network_states, task, delay_ms: int = 200):
        """延迟获取 next_state 并更新 pending。"""
        await asyncio.sleep(delay_ms / 1000.0)

        try:
            new_prefill = await _store.get_pools_by_type(PoolType.PREFILL)
            new_decode = await _store.get_pools_by_type(PoolType.DECODE)
            new_network = await _store.get_all_network_states()

            next_state = _state_builder.build_state(new_prefill, new_decode, new_network, task)

            with _pending_lock:
                if user_ip in _pending:
                    state, action, _, timestamp, task = _pending[user_ip]
                    _pending[user_ip] = (state, action, next_state, timestamp, task)
                    _logger.debug(f"✅ next_state 已更新: {user_ip}")
                else:
                    _logger.debug(f"⏳ Pending 已过期，跳过: {user_ip}")
        except Exception as e:
            _logger.error(f"获取 next_state 失败: {user_ip}, {e}")

    async def receive_reward(self, user_ip: str, ttft: float, tpot: float):
        if not is_configured():
            return

        with _pending_lock:
            entry = _pending.pop(user_ip, None)

        if entry is None:
            _logger.warning(f"未知 user_ip: {user_ip}")
            return

        state, action, next_state, timestamp, task = entry

        if time.time() - timestamp > _config.pending_timeout:
            _logger.debug(f"超时丢弃: {user_ip}")
            return

        # ===== 从 state 中提取排名数据（用于 PSO 模拟） =====
        req_rank = state['req_feat'][0].item()

        M = state['p_feat'].shape[0]
        N = state['d_feat'].shape[0]
        i = action // N
        j = action % N

        # 选中配对的各项 rank 数据
        p_flops_rank = state['p_feat'][i][0].item()
        p_load = state['p_feat'][i][1].item()
        d_membw_rank = state['d_feat'][j][0].item()
        d_load = state['d_feat'][j][1].item()
        latency_rank = state['net_feat'][i][j][0].item()
        bandwidth_rank = state['net_feat'][i][j][1].item()
        # ====================================================

        # ===== 计算奖励 =====
        detail = compute_reward_detailed(
            ttft_ms=ttft, tpot_ms=tpot,
            ttft_slo_ms=_config.ttft_slo_ms,
            tpot_slo_ms=_config.tpot_slo_ms,
            ttft_weight=_config.ttft_weight,
            tpot_weight=_config.tpot_weight,
            # PSO 模拟参数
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

        # 存入 Buffer
        epsilon = _trainer.get_epsilon(_trainer.train_steps)
        _trainer.enqueue(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=False,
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