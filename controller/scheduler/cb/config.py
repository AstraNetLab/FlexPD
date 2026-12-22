"""CB 调度器配置。

CB 与 PPO 的区别：
  - 无 gamma / gae_lambda（单步问题不需要）
  - 无 episode_slo_coef / episode_goodput_coef / baseline_goodput
  - 用 update_threshold 代替 episode_length
"""
from dataclasses import dataclass


@dataclass
class CBConfig:
    # ==================== 网络结构 ====================
    global_dim: int = 12
    """全局状态维度。

    0-2:   请求特征 (input_rank, output_rank, region_rank)
    3-5:   prefill 池群统计 (p_load_mean, p_load_max, p_nic_mean)
    6-8:   decode 池群统计 (d_load_mean, d_load_max, d_nic_mean)
    9-11:  时间瓶颈占比均值 (alpha_p_mean, alpha_d_mean, alpha_n_mean)
    """

    term_dim: int = 7
    """每个候选对的原子特征维度。

    0: alpha_p * p_match   prefill 能力匹配
    1: alpha_d * d_match   decode 能力匹配
    2: alpha_n * n_match   网络能力匹配
    3: p_balance           prefill 负载均衡度
    4: d_balance           decode 负载均衡度
    5: n_lat               网络延迟质量
    6: n_bw                网络带宽质量
    """

    ctx_dim: int = 32
    """全局上下文嵌入维度。"""

    hidden_dim: int = 64
    """MLP 隐藏层维度。"""

    device: str = "cpu"
    """训练设备：'cpu' 或 'cuda'。"""

    # ==================== 训练超参数 ====================
    learning_rate: float = 1e-4
    """学习率。建议 1e-4 ~ 3e-4，太大会震荡。"""

    clip_eps: float = 0.1
    """PPO clip 范围。CB 复用 PPO 的 clip 机制，比纯策略梯度稳定。"""

    entropy_coef: float = 0.005
    """熵奖励系数。CB 里熵奖励是唯一的探索来源。"""

    value_coef: float = 0.5
    """Critic 损失权重。Critic 在 CB 里只作为 baseline 用。"""

    max_grad_norm: float = 0.5
    """梯度裁剪阈值。"""

    num_epochs: int = 4
    """每次更新对同一批数据训练几轮。"""

    batch_size: int = 32
    """小批量大小。"""

    # ==================== Buffer / 触发 ====================
    update_threshold: int = 200
    """攒够多少条"已填奖励"的 transition 触发一次更新。"""

    max_buffer_size: int = 2000
    """缓冲区最大容量。"""

    # ==================== 奖励参数 ====================
    ttft_slo: float = 6.0
    """TTFT SLO 阈值（秒）。"""

    tpot_slo_ms: float = 20.0
    """TPOT SLO 阈值（毫秒）。"""

    token_upper_bound: float = 2000.0
    """token 数归一化上限。"""

    w_ttft: float = 0.4
    """TTFT 达标奖励权重。"""

    w_tpot: float = 0.3
    """TPOT 达标奖励权重。"""

    w_token: float = 0.3
    """token 贡献奖励权重（只在 TTFT SLO 满足时计算）。"""

    # ==================== 模型同步（阶梯曲线用）====================
    sync_interval: int = 1
    """每多少次更新同步一次推理模型。

    = 1: 每次更新都同步，训练曲线平滑
    > 1: 每隔 N 次更新同步一次，推理性能曲线呈阶梯状
    """

    # ==================== 模式 ====================
    training_mode: bool = True
    """True: 边推理边训练；False: 纯推理。"""

    # ==================== 保存 ====================
    checkpoint_path: str = "checkpoints/cb/model.pt"
    """模型保存路径。"""

    save_every_updates: int = 10
    """每多少次更新保存一次模型。"""

    log_dir: str = "logs/cb"
    """日志和训练曲线的保存目录。"""

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in d.items() if k in fields}
        return cls(**kwargs)