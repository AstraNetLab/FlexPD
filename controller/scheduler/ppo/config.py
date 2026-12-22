"""PPO 调度器配置。

所有字段都有默认值，可通过 from_dict 从 YAML 覆盖。

================================================================================
本次修改说明（供审阅）
================================================================================
【已修改】
  - gamma: 0.99 -> 0.95

【修改理由】
  原 gamma=0.99 意味着约 100 步后的奖励仍有 37% 的影响。
  但在本任务中，单个请求对池子负载的影响是渐变的、弱的，跨请求依赖强度有限。
  用 0.99 会把 200 步外的噪声也纳入 advantage 计算，导致信用分配被稀释。
  改成 0.95 后，约 20 步内的奖励有效，20 步外衰减到 <36%，50 步外基本归零。
  这样既保留了跨请求依赖的学习信号，又不会让远处无关请求污染 advantage。
  同时，episode bonus 平均分摊到每一步后（见 algorithm.py 修改），
  不再依赖 GAE 的长距离传播来影响前面的 transition。

【未修改】
  - 其余所有超参数保持原值
================================================================================
"""
from dataclasses import dataclass


@dataclass
class PPOConfig:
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

    0: alpha_p * p_match   prefill 能力匹配（带时间占比）
    1: alpha_d * d_match   decode 能力匹配（带时间占比）
    2: alpha_n * n_match   网络能力匹配（带时间占比）
    3: p_balance           prefill 负载均衡度
    4: d_balance           decode 负载均衡度
    5: n_lat               网络延迟质量
    6: n_bw                网络带宽质量
    """

    ctx_dim: int = 32
    """全局上下文嵌入维度。全局状态经过编码器后变成 ctx_dim 维向量。"""

    hidden_dim: int = 64
    """MLP 隐藏层维度。"""

    device: str = "cpu"
    """训练设备：'cpu' 或 'cuda'。"""

    # ==================== PPO 训练超参数 ====================
    learning_rate: float = 1e-4
    """学习率。建议 1e-4 ~ 3e-4，太大会震荡。"""

    clip_eps: float = 0.1
    """PPO clip 范围。建议 0.1 ~ 0.2，越小更新越保守。"""

    gamma: float = 0.95
    """折扣因子。

    [本次修改] 从 0.99 改为 0.95。

    理由：本任务是弱耦合的多步决策，单个请求对后续影响有限。
    0.95 让约 20 步内的奖励有效，避免远处请求污染 advantage。
    episode bonus 平均分摊到每一步后，不再依赖 GAE 长距离传播。
    """

    gae_lambda: float = 0.95
    """GAE 参数。0.95 是常用值，平衡偏差与方差。"""

    entropy_coef: float = 0.005
    """熵奖励系数。

    [本次修改相关] 去掉了 ε-greedy 后（见 algorithm.py），
    熵奖励成为唯一的探索来源，需要保证它不被设得太小。
    0.005 是保守值，如果训练中 entropy 快速掉到 0，可调到 0.01。
    """

    value_coef: float = 0.5
    """Critic 损失权重。"""

    max_grad_norm: float = 0.5
    """梯度裁剪阈值，防止梯度爆炸。"""

    num_epochs: int = 4
    """每次 PPO 更新对同一批数据训练几轮。"""

    batch_size: int = 32
    """小批量大小。"""

    # ==================== Episode / Buffer ====================
    episode_length: int = 200
    """一个 episode 有多少步。

    每累计 episode_length 个已填奖励的 transition，触发一次 PPO 更新。
    """

    max_buffer_size: int = 2000
    """缓冲区最大容量。"""

    # ==================== 奖励参数 ====================
    ttft_slo: float = 6.0
    """TTFT SLO 阈值（秒）。"""

    tpot_slo_ms: float = 20.0
    """TPOT SLO 阈值（毫秒）。"""

    token_upper_bound: float = 2000.0
    """token 数归一化上限。token 数超过此值按此值计算。"""

    w_ttft: float = 0.4
    """TTFT 达标奖励权重。"""

    w_tpot: float = 0.3
    """TPOT 达标奖励权重。"""

    w_token: float = 0.3
    """token 贡献奖励权重（只在 TTFT SLO 满足时计算）。"""

    episode_slo_coef: float = 15.0
    """episode 级 SLO 奖励系数。"""

    episode_goodput_coef: float = 5.0
    """episode 级 goodput 奖励系数。"""

    baseline_goodput: float = 1500.0
    """baseline goodput，用于计算相对提升。

    [重要提示] 这个值必须根据你的系统实测调整。
    建议先跑一遍 round_robin 或启发式算法，取实测 goodput 的 0.9 倍。
    如果实测 goodput 远低于 1500，这个奖励项会永远为 0，白搭。
    如果实测 800，就改成 700。如果实测 2000，就改成 1800。
    """

    # ==================== 探索 ====================
    # [本次修改说明] 原 initial_epsilon / min_epsilon / epsilon_decay
    # 在算法中已不再使用。保留字段是为了兼容旧 YAML，避免报错。
    # 新版本中探索完全由 entropy_coef 和策略采样提供。
    initial_epsilon: float = 0.1
    """[已弃用] 原 ε-greedy 初始值。改为纯熵探索后不再使用。"""

    min_epsilon: float = 0.01
    """[已弃用] 原 ε-greedy 下限。"""

    epsilon_decay: float = 0.995
    """[已弃用] 原 ε-greedy 衰减率。"""

    # ==================== 模型同步（阶梯曲线用）====================
    sync_interval: int = 1
    """每多少个 episode 同步一次推理模型。

    = 1: 每 episode 同步，训练曲线平滑
    > 1: 每隔 N 个 episode 同步，推理模型性能曲线呈阶梯状
    """

    # ==================== 模式 ====================
    training_mode: bool = True
    """True: 边推理边训练；False: 纯推理（生产环境）。"""

    # ==================== 保存 ====================
    checkpoint_path: str = "checkpoints/ppo/model.pt"
    """模型保存路径。"""

    save_every_updates: int = 10
    """每多少次 PPO 更新保存一次模型。"""

    log_dir: str = "logs/ppo"
    """日志和训练曲线的保存目录。"""

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in d.items() if k in fields}
        return cls(**kwargs)