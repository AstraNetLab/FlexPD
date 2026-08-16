# controller/scheduler/drl/algorithm.py
"""DRL 调度算法（PDMatchingModel 版本）。

整合 model / state_builder / reward / buffer / trainer，提供与
SchedulerService 对接的 Algorithm 类（select 方法）。

模块级 configure(store, config) 在 ControllerService lifespan 中被调用，
注入 Store 引用与 DRLConfig，完成模型加载、训练线程启动等初始化。

数据链路：
  1. 用户请求到达 → select() 构建 state、选择 action、记录 pending[user_ip]
  2. client 测量 TTFT/TPOT → POST /v1/drl/reward → receive_reward()
  3. receive_reward() 匹配 pending、计算 reward、构建 next_state、push buffer
  4. 后台 trainer 线程定时采样训练、保存模型
"""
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
from controller.scheduler.drl.config import DRLConfig
from controller.scheduler.drl.model import PDMatchingModel
from controller.scheduler.drl.buffer import ReplayBuffer
from controller.scheduler.drl.state_builder import StateBuilder
from controller.scheduler.drl.reward import compute_reward, compute_reward_detailed
from controller.scheduler.drl.trainer import DQNTrainer, setup_logging, build_model_input_from_state

# ========================= 模块级状态 =========================
_store = None
_config: Optional[DRLConfig] = None
_state_builder: Optional[StateBuilder] = None
# 推理模型（select 时实际使用的决策模型）。训练会话期间权重不变，
# 会话结束时一次性把训练模型权重复制过来，reward 曲线呈阶梯跳跃。
_inference_model: Optional[PDMatchingModel] = None
# 训练模型（仅 trainer 内部梯度更新使用，外部 select 不会用到）
_train_model: Optional[PDMatchingModel] = None
_target_model: Optional[PDMatchingModel] = None
_optimizer = None
_buffer: Optional[ReplayBuffer] = None
_trainer: Optional[DQNTrainer] = None
_logger: Optional[logging.Logger] = None
_device = None

# pending: user_ip -> (state, action, timestamp, task)
_pending: Dict[str, tuple] = {}
_pending_lock = threading.Lock()

# 探索率（仅 select 中修改，event loop 单线程，无需加锁）
_epsilon: float = 0.0


# ========================= 模块级配置接口 =========================
def configure(store, config: DRLConfig):
    """初始化 DRL 模块。在 ControllerService lifespan 中调用。"""
    global _store, _config, _state_builder, _inference_model, _train_model
    global _target_model, _optimizer, _buffer, _trainer, _logger, _device, _epsilon

    _store = store
    _config = config

    # ---------- 路径解析：相对路径基于项目根目录（而非启动 cwd）----------
    # 避免从 entrypoints/ 启动 Controller 时，model.pt / train.log / 曲线图
    # 被写进 entrypoints/controller/scheduler/drl/ 的错位目录。
    # algorithm.py 位于 controller/scheduler/drl/，上溯 4 层即为项目根目录。
    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    if config.model_path and not os.path.isabs(config.model_path):
        config.model_path = os.path.join(_project_root, config.model_path)
    if config.plot_dir and not os.path.isabs(config.plot_dir):
        config.plot_dir = os.path.join(_project_root, config.plot_dir)

    # ---------- 日志 & 绘图目录 ----------
    save_dir = os.path.dirname(os.path.abspath(config.model_path))
    if config.plot_dir:
        plot_dir = config.plot_dir
    else:
        plot_dir = save_dir

    _logger = setup_logging(save_dir)
    _logger.info("=" * 60)
    _logger.info("Configuring DRL scheduler")
    _logger.info(f"model_path: {config.model_path}")
    _logger.info(f"train_mode: {config.train_mode}")
    _logger.info(f"save_dir (logs + model): {save_dir}")
    _logger.info(f"plot_dir (curves): {plot_dir}")

    # ---------- 设备 ----------
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _logger.info(f"Device: {_device}")

    # ---------- 模型（推理模型 + 训练模型，两者分离）----------
    # 阶梯更新机制：
    #   inference_model 固定用于 select 决策，训练会话期间权重不变
    #   train_model 仅在 trainer 内部做多步梯度更新
    #   每次训练会话开始时：train_model 加载 inference_model 权重作为训练起点
    #   每次训练会话结束时：把 train_model 权重一次性同步回 inference_model
    #   → 效果体现为 reward 曲线阶梯跳跃
    input_dim = config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim
    _logger.info(f"PDMatchingModel: input_dim={input_dim}, hidden_dims={config.hidden_dims}, dropout={config.dropout}")
    _logger.info(f"Stepwise sync enabled: inference_model ↔ train_model (synced per session)")

    _inference_model = PDMatchingModel(
        input_dim=input_dim,
        hidden_dims=list(config.hidden_dims),
        dropout=config.dropout,
    ).to(_device)

    _train_model = PDMatchingModel(
        input_dim=input_dim,
        hidden_dims=list(config.hidden_dims),
        dropout=config.dropout,
    ).to(_device)

    _target_model = PDMatchingModel(
        input_dim=input_dim,
        hidden_dims=list(config.hidden_dims),
        dropout=config.dropout,
    ).to(_device)

    # ---------- 加载模型（先加载到 inference_model，再同步给 train_model / target_model）----------
    loaded = False
    if os.path.exists(config.model_path):
        try:
            state_dict = torch.load(config.model_path, map_location=_device)
            _inference_model.load_state_dict(state_dict)
            _train_model.load_state_dict(_inference_model.state_dict())
            _target_model.load_state_dict(_inference_model.state_dict())
            _logger.info(f"Loaded model from {config.model_path}")
            loaded = True
        except Exception as e:
            _logger.error(f"Failed to load model from {config.model_path}: {e}")
    else:
        _logger.info(f"Model file not found: {config.model_path}")

    if not loaded:
        if config.train_mode:
            _logger.info("Using randomly initialized model (train_mode=True, will train from scratch)")
        else:
            _logger.warning("Using randomly initialized model (train_mode=False, model not found or load failed)")

    # ---------- 优化器（仅绑定训练模型参数，推理模型不参与反向传播）----------
    if config.train_mode:
        import torch.optim as optim
        _optimizer = optim.AdamW(_train_model.parameters(), lr=config.learning_rate)
    else:
        _optimizer = None

    # ---------- Buffer ----------
    _buffer = ReplayBuffer(config.buffer_capacity)

    # ---------- State Builder ----------
    _state_builder = StateBuilder(
        recent_request_window=config.recent_request_window,
        ttft_slo_ms=config.ttft_slo_ms,
    )

    # ---------- Epsilon ----------
    _epsilon = config.epsilon if config.train_mode else 0.0
    _logger.info(f"Initial epsilon: {_epsilon}")

    # ---------- Trainer ----------
    _trainer = DQNTrainer(
        model=_train_model,
        inference_model=_inference_model,
        target_model=_target_model,
        optimizer=_optimizer,
        buffer=_buffer,
        config=config,
        logger=_logger,
        device=_device,
        plot_dir=plot_dir,
    )

    if config.train_mode:
        _trainer.start()

    _logger.info("DRL scheduler configured.")
    _logger.info("=" * 60)


def is_configured() -> bool:
    return _inference_model is not None and _config is not None


def shutdown():
    """停止训练线程，保存模型。在 ControllerService lifespan 退出时调用。"""
    global _trainer
    if _trainer:
        _trainer.stop()


# ========================= Algorithm 类 =========================
class Algorithm:
    """DRL 调度算法。由 SchedulerService 通过 importlib 加载。"""

    def __init__(self):
        pass

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        """选择 (prefill, decode) 配对。

        1. 构建 state
        2. epsilon-greedy 选择 action
        3. 记录 pending[user_ip] = (state, action, timestamp, task)
        4. 返回对应的 (PoolInfo, PoolInfo)
        """
        if not prefill_pools or not decode_pools:
            return None, None

        # 未配置时回退到随机
        if not is_configured():
            return random.choice(prefill_pools), random.choice(decode_pools)

        # ---------- 构建 state ----------
        _state_builder.update_request_window(task)
        state = _state_builder.build_state(prefill_pools, decode_pools, network_states, task)
        if state is None:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)
        action_space = M * N

        # ---------- epsilon-greedy ----------
        global _epsilon
        eps = _epsilon

        if random.random() < eps:
            action = random.randrange(action_space)
            _logger.debug(f"Random action {action} (eps={eps:.3f})")
        else:
            with torch.no_grad():
                pair_input = build_model_input_from_state(state).to(_device)  # (M*N, 9)
                scores = _inference_model(pair_input)  # (M*N,) — 越小越优
                q_values = -scores                # (M*N,) — 越大越优
                action = int(torch.argmax(q_values).item())
                _logger.debug(f"Model action {action} (eps={eps:.3f})")

        # 记录本次调度使用的探索率（衰减前）-> epsilon_data.csv + 曲线，体现真实衰减过程
        if _trainer is not None:
            _trainer.record_epsilon(eps)
        # ---------- 衰减 epsilon ----------
        if _config.train_mode:
            _epsilon = max(_config.epsilon_min, _epsilon * _config.epsilon_decay)

        # ---------- 记录 pending ----------
        with _pending_lock:
            if task.user_ip in _pending:
                _logger.debug(f"Overwriting pending entry for user_ip={task.user_ip}")
            _pending[task.user_ip] = (state, action, time.time(), task)
            _cleanup_pending_unlocked()

        # ---------- action -> (prefill, decode) ----------
        i = action // N
        j = action % N
        _logger.debug(
            f"Selected prefill={prefill_pools[i].pool_id}, decode={decode_pools[j].pool_id} "
            f"for user_ip={task.user_ip}, action={action}"
        )
        # 记录配对选择（用于分析日志的 action 分布诊断）
        if _trainer is not None:
            _trainer.record_selection(prefill_pools[i].pool_id, decode_pools[j].pool_id)
        return prefill_pools[i], decode_pools[j]

    async def receive_reward(self, user_ip: str, ttft: float, tpot: float):
        """接收 client 推送的 reward 数据。

        匹配 pending 中的 (state, action)，构建 next_state，push 到 buffer。
        """
        if not is_configured():
            return

        # ---------- 匹配 pending ----------
        with _pending_lock:
            entry = _pending.pop(user_ip, None)

        if entry is None:
            _logger.warning(f"Reward received for unknown user_ip={user_ip}")
            return

        state, action, timestamp, task = entry

        # ---------- 超时检查 ----------
        if time.time() - timestamp > _config.pending_timeout:
            _logger.debug(f"Reward for user_ip={user_ip} timed out, discarding")
            return

        # ---------- 计算 reward ----------
        detail = compute_reward_detailed(
            ttft_ms=ttft, tpot_ms=tpot,
            ttft_slo_ms=_config.ttft_slo_ms, tpot_slo_ms=_config.tpot_slo_ms,
            ttft_weight=_config.ttft_weight, tpot_weight=_config.tpot_weight,
            reward_mode=_config.reward_mode,
        )
        reward = detail['reward']
        _trainer.record_reward_detail(
            reward=reward,
            ttft=ttft, tpot=tpot,
            ttft_ratio=detail['ttft_ratio'],
            tpot_ratio=detail['tpot_ratio'],
            epsilon=_epsilon,
        )

        # ---------- 构建 next_state ----------
        prefill_pools = await _store.get_pools_by_type(PoolType.PREFILL)
        decode_pools = await _store.get_pools_by_type(PoolType.DECODE)
        network_states = await _store.get_all_network_states()
        next_state = _state_builder.build_next_state(prefill_pools, decode_pools, network_states, task)

        # ---------- push buffer ----------
        _buffer.push(state, action, reward, next_state, done=False)

        # ---------- 详细日志（含 reward 分解）----------
        ttft_r = detail['ttft_reward']
        tpot_r = detail['tpot_reward']
        ttft_ratio = detail['ttft_ratio']
        tpot_ratio = detail['tpot_ratio']
        _logger.info(
            f"Reward recorded: user_ip={user_ip}, mode={detail['mode']}, "
            f"ttft={ttft:.1f}ms (ratio={ttft_ratio:.2f}, r={ttft_r:.3f}), "
            f"tpot={tpot:.1f}ms (ratio={tpot_ratio:.2f}, r={tpot_r:.3f}), "
            f"total={reward:.4f}, eps={_epsilon:.4f}, buffer={len(_buffer)}"
        )


# ========================= 内部辅助 =========================
def _cleanup_pending_unlocked():
    """清理超时的 pending 条目。必须在 _pending_lock 内调用。"""
    if not _pending:
        return
    now = time.time()
    expired = [
        ip for ip, (_, _, ts, _) in _pending.items()
        if now - ts > _config.pending_timeout
    ]
    for ip in expired:
        _pending.pop(ip, None)
    if expired:
        _logger.debug(f"Cleaned up {len(expired)} expired pending entries")
