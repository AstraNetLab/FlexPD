# controller/scheduler/drl/config.py
"""DRL 调度器配置类。

从 config/controller.yaml 的 `scheduler.drl` 节读取。提供默认值，未配置时
也能用随机初始化的模型跑通流程。

注意：不使用 dataclasses（兼容 Python 3.6）。
"""
from typing import List, Optional


class DRLConfig:
    """DRL 配置（不依赖 dataclass，兼容 Python 3.6）。"""

    # ---------- 模型结构 ----------
    DEFAULT_HIDDEN_DIMS = [128, 256, 128]

    def __init__(self):
        # ---------- 模型 ----------
        # 所有训练产物（model.pt, train.log, analysis.log, *.csv, training_curves.png）
        # 统一存放在 controller/scheduler/drl/outputs/ 目录，避免与源代码混杂
        self.model_path: str = "controller/scheduler/drl/outputs/model.pt"
        self.hidden_dims: List[int] = list(self.DEFAULT_HIDDEN_DIMS)
        self.dropout: float = 0.0
        # 输入维度（9 维特征拆分为 p/d/net/req 四组，总和即为 PDMatchingModel input_dim）
        self.p_feat_dim: int = 3      # [flops_rank, load, distance]
        self.d_feat_dim: int = 3      # [membw_rank, load, distance]
        self.net_feat_dim: int = 2    # [latency_rank, bandwidth_rank]
        self.req_feat_dim: int = 1    # [req_rank]
        # 曲线图保存目录（留空则与 model_path 同目录）
        self.plot_dir: Optional[str] = None

        # ---------- 训练开关 ----------
        self.train_mode: bool = False
        # 训练触发条件（双触发，任一满足 + buffer>=batch_size 即开始一次训练会话）
        self.train_interval: float = 60.0          # 时间兜底：距上次训练最小间隔（秒），低 QPS 时保证也能训练
        self.train_trigger_interval: int = 64      # 数据量触发：每收到 N 个新 reward 触发一次训练会话（主条件）
        self.train_steps_per_session: int = 10     # 每次训练会话做 K 步梯度更新（每步 backward+step）
        self.min_batch_size: int = 64              # 缓冲区最小样本数（时间兜底触发时额外检查）
        self.buffer_capacity: int = 10000
        # DQN 超参
        self.learning_rate: float = 1e-4
        self.gamma: float = 0.95
        self.target_update_freq: int = 100         # 每 N 步训练后同步 target 网络
        self.batch_size: int = 64
        # 探索
        self.epsilon: float = 0.3
        self.epsilon_min: float = 0.05
        self.epsilon_decay: float = 0.995

        # ---------- reward shaping ----------
        self.reward_mode: str = "linear"          # "linear" 或 "exp"
        self.ttft_slo_ms: float = 1500.0
        self.tpot_slo_ms: float = 50.0
        self.ttft_weight: float = 0.7
        self.tpot_weight: float = 0.3
        self.pending_timeout: float = 300.0        # (s,a) 等待 reward 超时（秒），超时丢弃

        # ---------- state 构建 ----------
        self.recent_request_window: int = 50       # 缓存最近 N 个请求做 rankdata

    # ---------- 所有字段名集合（用于 from_dict 过滤）----------
    _VALID_FIELDS = {
        'model_path', 'hidden_dims', 'dropout', 'p_feat_dim', 'd_feat_dim',
        'net_feat_dim', 'req_feat_dim', 'plot_dir',
        'train_mode', 'train_interval', 'train_trigger_interval',
        'train_steps_per_session', 'min_batch_size', 'buffer_capacity',
        'learning_rate', 'gamma', 'target_update_freq', 'batch_size',
        'epsilon', 'epsilon_min', 'epsilon_decay',
        'reward_mode', 'ttft_slo_ms', 'tpot_slo_ms', 'ttft_weight', 'tpot_weight',
        'pending_timeout', 'recent_request_window',
    }

    @classmethod
    def from_dict(cls, d) -> "DRLConfig":
        """从 dict 或 Config 对象构建 DRLConfig。

        兼容以下输入：
          - None / 空值 → 全部使用默认值
          - 普通 dict → 过滤无效字段后用默认值兜底
          - Config 对象（common.utils.config_loader.Config）→ 取 _data 后同 dict
          - 部分字段缺失 → 缺失字段用默认值
          - 字段值为 None → 跳过，用默认值
        """
        c = cls()
        if d is None:
            return c
        # 兼容 Config 对象（config_loader 会把 yaml dict 转成 Config）
        if hasattr(d, '_data'):
            d = d._data
        if not isinstance(d, dict) or not d:
            return c
        for k, v in d.items():
            if k in cls._VALID_FIELDS and v is not None:
                setattr(c, k, v)
        return c
