"""CB 调度器配置（监督学习版）。"""
from typing import List, Optional


class CBConfig:
    """CB 配置（监督学习，不依赖 MDP）。"""

    def __init__(self):
        # ---------- 模型结构 ----------
        self.model_path: str = "controller/scheduler/cb/outputs/model.pt"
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

        # ---------- 监督学习超参 ----------
        self.learning_rate: float = 1e-3
        self.batch_size: int = 64
        self.grad_clip: float = 1.0

        # ---------- 训练触发 ----------
        self.train_trigger_interval: int = 32
        self.train_steps_per_session: int = 5
        self.train_interval: float = 30.0

        # ========== 新增：推理模型同步频率 ==========
        # 每 N 次训练会话同步一次推理模型
        # 1 = 每次同步（平滑上升），3+ = 阶梯状跳跃
        self.inference_sync_freq: int = 1

        # ---------- 探索 ----------
        self.epsilon_start: float = 0.5
        self.epsilon_end: float = 0.05
        self.epsilon_decay: float = 5000

        # ---------- 奖励与 SLO ----------
        self.ttft_slo_ms: float = 1500.0
        self.tpot_slo_ms: float = 50.0
        self.ttft_weight: float = 0.7
        self.tpot_weight: float = 0.2
        self.pso_reward_weight: float = 0.35
        self.recent_request_window: int = 50
        self.pending_timeout: float = 300.0

        # ---------- 并发控制 ----------
        self.max_pending_actions: int = 200

        # ---------- 绘图 ----------
        self.plot_frequency: int = 1
        self.snapshot_frequency: int = 200

    _VALID_FIELDS = {
        'model_path', 'hidden_dims', 'dropout', 'plot_dir',
        'p_feat_dim', 'd_feat_dim', 'net_feat_dim', 'req_feat_dim',
        'train_mode',
        'learning_rate', 'batch_size', 'grad_clip',
        'train_trigger_interval', 'train_steps_per_session', 'train_interval',
        'inference_sync_freq',  # 新增
        'epsilon_start', 'epsilon_end', 'epsilon_decay',
        'ttft_slo_ms', 'tpot_slo_ms', 'ttft_weight', 'tpot_weight',
        'pso_reward_weight', 'recent_request_window', 'pending_timeout',
        'max_pending_actions',
        'plot_frequency', 'snapshot_frequency',
    }

    @classmethod
    def from_dict(cls, d) -> "CBConfig":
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