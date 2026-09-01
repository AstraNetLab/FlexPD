"""DRL 调度器配置（DQN 超参数）。"""
from typing import List, Optional


class DRLConfig:
    """DRL 配置（不依赖 dataclass，兼容 Python 3.6）。"""

    def __init__(self):
        # ---------- 模型结构 ----------
        self.model_path: str = "controller/scheduler/drl/outputs/model.pt"
        self.hidden_dims: List[int] = [128, 256, 128]
        self.dropout: float = 0.0
        self.plot_dir: Optional[str] = None

        # ---------- 输入特征维度 ----------
        self.p_feat_dim: int = 3
        self.d_feat_dim: int = 3
        self.net_feat_dim: int = 2
        self.req_feat_dim: int = 1

        # ---------- 训练模式 ----------
        self.train_mode: bool = True

        # ---------- DQN 超参数 ----------
        self.buffer_capacity: int = 50000
        self.batch_size: int = 64
        self.learning_rate: float = 1e-4
        self.gamma: float = 0.95
        self.target_update_freq: int = 1000          # 目标网络更新频率（梯度步）
        self.grad_clip: float = 1.0

        # ---------- 探索（与原始脚本一致：线性衰减） ----------
        self.epsilon_start: float = 0.5
        self.epsilon_end: float = 0.05
        self.epsilon_decay: float = 5000             # 衰减步数

        # ---------- 训练触发 ----------
        self.train_trigger_interval: int = 64        # 每收到 N 条 reward 触发训练
        self.train_steps_per_session: int = 10       # 每次会话训练步数
        self.train_interval: float = 60.0            # 时间兜底（秒）

        # ---------- 推理模型同步频率（新增：解耦训练模型和推理模型） ----------
        # 每 N 次训练会话同步一次推理模型（N=1 表示每次训练后都同步，即原始模式）
        # N>1 表示练 N 次才换一次推理模型，产生阶梯跳跃
        self.inference_sync_freq: int = 1            # 默认每次同步

        # ---------- next_state 延迟获取 ----------
        self.next_state_delay_ms: int = 200          # 毫秒

        # ---------- 奖励与 SLO ----------
        self.ttft_slo_ms: float = 1500.0
        self.tpot_slo_ms: float = 50.0
        self.ttft_weight: float = 0.7
        self.tpot_weight: float = 0.2
        self.pso_reward_weight: float = 0.35  # PSO 模拟奖励权重
        self.recent_request_window: int = 50
        self.pending_timeout: float = 300.0

        # ---------- 并发控制 ----------
        self.max_pending_actions: int = 200

        # ---------- 绘图与抽样 ----------
        self.plot_frequency: int = 1
        self.snapshot_frequency: int = 200
        self.io_sample_size: int = 10

    _VALID_FIELDS = {
        'model_path', 'hidden_dims', 'dropout', 'plot_dir',
        'p_feat_dim', 'd_feat_dim', 'net_feat_dim', 'req_feat_dim',
        'train_mode',
        'buffer_capacity', 'batch_size', 'learning_rate', 'gamma',
        'target_update_freq', 'grad_clip',
        'epsilon_start', 'epsilon_end', 'epsilon_decay',
        'train_trigger_interval', 'train_steps_per_session', 'train_interval',
        'inference_sync_freq',
        'next_state_delay_ms',
        'ttft_slo_ms', 'tpot_slo_ms', 'ttft_weight', 'tpot_weight',
        'match_weight', 'recent_request_window', 'pending_timeout',
        'max_pending_actions',
        'plot_frequency', 'snapshot_frequency', 'io_sample_size',
        'pso_reward_weight',
    }

    @classmethod
    def from_dict(cls, d) -> "DRLConfig":
        c = cls()
        if d is None:
            return c
        if hasattr(d, '_data'):
            d = d._data
        if not isinstance(d, dict):
            return c
        for k, v in d.items():
            if k in cls._VALID_FIELDS and v is not None:
                setattr(c, k, v)
        return c