"""AWR 调度器配置。

================================================================================
字段说明
================================================================================
所有字段都有默认值，可通过 YAML 覆盖。
YAML 里只写需要覆盖的字段即可，其他用默认值。

命名约定：
  - 单下划线开头的字段是内部字段（如 _internal），不会出现在 YAML 里
  - 双下划线开头的字段是保留字段（如 __version__），不要修改

配置加载顺序：
  1. 用 AWRConfig() 创建默认配置
  2. 用 from_dict(yaml_dict) 覆盖
  3. 传给 configure(store, config) 注入
================================================================================
"""
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class AWRConfig:
    # ========================================================================
    # 模式
    # ========================================================================
    mode: str = "inference"
    """运行模式。

    可选值：
      "collect"   - 采集数据模式：多策略轮转采样，记录样本到磁盘，
                    达到 collect_max_samples 后自动保存。
      "inference" - 推理模式：加载离线训练好的模型，argmax 推理。

    使用建议：
      - 第一次运行：设为 "collect" 收集数据
      - 离线训练完成后：改成 "inference" 部署
      - 训练和推理可以分别用两份配置，互不影响
    """

    # ========================================================================
    # 网络结构
    # ========================================================================
    global_dim: int = 12
    """全局状态向量维度。

    含义：描述当前时刻系统整体情况，作为上下文输入打分网络。
    构成：
      [0]   input_rank        请求输入长度归一化
      [1]   output_rank       请求输出长度归一化
      [2]   region_rank       region 归一化
      [3]   p_load_mean       prefill 池 compute_load 均值
      [4]   p_load_max        prefill 池 compute_load 最大值
      [5]   p_nic_mean        prefill 池 nic_load 均值
      [6]   d_load_mean       decode 池 compute_load 均值
      [7]   d_load_max        decode 池 compute_load 最大值
      [8]   d_nic_mean        decode 池 nic_load 均值
      [9]   alpha_p_mean      所有候选的 alpha_p 均值
      [10]  alpha_d_mean      所有候选的 alpha_d 均值
      [11]  alpha_n_mean      所有候选的 alpha_n 均值

    修改注意：必须同步修改 features.py 中 extract_features() 的构造逻辑。
    """

    term_dim: int = 7
    """每个候选 (prefill, decode) 对的原子特征维度。

    含义：描述某个候选路由的多维质量，作为打分依据。
    构成：
      [0] alpha_p * p_match   prefill 能力匹配度（带时间占比）
      [1] alpha_d * d_match   decode 能力匹配度（带时间占比）
      [2] alpha_n * n_match   网络能力匹配度（带时间占比）
      [3] p_balance           prefill 池群负载均衡度
      [4] d_balance           decode 池群负载均衡度
      [5] n_lat               网络延迟质量
      [6] n_bw                网络带宽质量

    修改注意：必须同步修改 features.py 中 7 个原子特征的构造逻辑。
    """

    ctx_dim: int = 32
    """全局上下文嵌入维度。

    含义：全局状态经过编码器后压缩成 ctx_dim 维向量，
          再与候选的原子特征拼接，一起送入打分网络。
    推荐范围：16 ~ 64。
      - 太小：上下文信息表达不足，学不动
      - 太大：容易过拟合，训练慢
    """

    hidden_dim: int = 64
    """MLP 隐藏层维度。

    含义：所有全连接层的中间维度。
    推荐范围：32 ~ 128。
      - 太小：表达能力不足
      - 太大：训练慢，容易过拟合
    你的模型参数量约 1 万，CPU 训练完全够用。
    """

    device: str = "cpu"
    """训练/推理设备。

    可选值：
      "cpu"    - 使用 CPU
      "cuda"   - 使用第一块 GPU
      "cuda:0" - 显式指定 GPU
    由于模型很小，CPU 完全够用，且不占用 GPU 资源。
    """

    # ========================================================================
    # 训练超参数
    # ========================================================================
    learning_rate: float = 1e-4
    """Actor 学习率。

    作用范围：策略网络（ContextualScorer）的参数更新。
    推荐范围：5e-5 ~ 3e-4。
      - 太大：策略更新剧烈，训练震荡
      - 太小：收敛慢，长时间看不到提升
    因为 AWR 是监督学习，学习率比 PPO 可以更保守。
    """

    critic_learning_rate: float = 1e-3
    """Critic（V 网络）学习率。

    作用范围：价值网络（Critic）的参数更新。
    推荐范围：5e-4 ~ 3e-3。
    Critic 学得准是 AWR 的关键（因为 advantage 依赖它），
    所以 critic 学习率通常比 actor 大 5~10 倍，让它快速收敛。
    """

    max_grad_norm: float = 0.5
    """梯度裁剪的最大范数。

    含义：当梯度范数超过此值时按比例缩放，防止梯度爆炸。
    推荐范围：0.5 ~ 1.0。
    如果训练中经常出现 loss 突然变大，可以降到 0.3。
    """

    batch_size: int = 64
    """训练批量大小。

    含义：每次梯度更新使用的样本数。
    推荐范围：32 ~ 256。
      - 太小：梯度噪声大，训练不稳
      - 太大：内存压力大，且泛化可能变差
    因为 AWR 是监督学习，batch_size 可以稍大一些。
    """

    v_epochs: int = 20
    """V(s) 回归的训练轮数。

    含义：在训 Actor 之前，先单独训 V(s) 多少轮。
    推荐范围：10 ~ 50。
      - 太少：V(s) 不准，advantage 噪声大
      - 太多：浪费时间，且可能过拟合
    因为 AWR 的权重完全依赖 advantage = r - V(s)，
    所以 V(s) 一定要先训好。这一步做好，Actor 训练会非常顺。
    """

    pi_epochs: int = 50
    """AWR 策略学习的训练轮数。

    含义：在 V(s) 训好之后，加权交叉熵训练 Actor 多少轮。
    推荐范围：30 ~ 200。
      - 太少：模型没学好
      - 太多：可能过拟合到数据里的次优动作

    判断标准：看 loss 曲线是否已经平稳，
              以及验证集 SLO 是否不再提升。
    """

    beta: float = 0.5
    """AWR 温度参数。

    含义：权重 = exp(advantage / beta)。
      权重是 advantage 的指数函数，beta 控制"尖锐程度"。
    推荐范围：0.3 ~ 1.0。
      - 太小（0.1）：只关注最高 advantage 的样本，
                     容易过拟合到少数样本
      - 太大（2.0）：权重接近均匀，退化成普通行为克隆
      - 0.5：advantage 在 [-2, 2] 时，权重在 [0.018, 54]，效果较好

    调参建议：
      - 如果训练不收敛：增大到 1.0
      - 如果学不到好策略：减小到 0.3
    """

    w_clip: float = 20.0
    """权重裁剪上限。

    含义：把权重裁剪到 [1/w_clip, w_clip] 范围。
    推荐范围：10 ~ 100。
      - 太小（5）：极端 advantage 的样本贡献被压制，
                   学习信号变弱
      - 太大（100）：极端样本主导训练，容易不稳
      - 20：权重范围 [0.05, 20]，兼顾两方

    注意：这个值配合 beta 一起调。
          如果 beta 已经很小，w_clip 可以适当放大。
    """

    # ========================================================================
    # 奖励参数
    # ========================================================================
    ttft_slo: float = 6.0
    """TTFT SLO 阈值（秒）。

    含义：TTFT <= 6.0s 视为达标，奖励 r_ttft = 1，否则 0。
    应与客户端 benchmark 的 TTFT_SLO 保持一致。
    """

    tpot_slo_ms: float = 20.0
    """TPOT SLO 阈值（毫秒）。

    含义：TPOT <= 20.0ms 视为达标，奖励 r_tpot = 1，否则 0。
    应与客户端 benchmark 的 TPOT_SLO_MS 保持一致。
    """

    token_upper_bound: float = 2000.0
    """token 数归一化上限。

    含义：token 数超过此值时按此值计算，避免超大请求主导奖励。
    建议：设置为你数据集里 token 数的 90 分位数。
    """

    w_ttft: float = 0.4
    """TTFT 达标奖励权重。

    单步奖励 = w_ttft * r_ttft + w_tpot * r_tpot + w_token * r_token
    推荐范围：0.3 ~ 0.5。
    三个权重之和应 = 1.0。
    """

    w_tpot: float = 0.3
    """TPOT 达标奖励权重。

    推荐范围：0.2 ~ 0.4。
    """

    w_token: float = 0.3
    """token 贡献奖励权重（只在 TTFT SLO 满足时计算）。

    推荐范围：0.2 ~ 0.4。
    反映吞吐量目标。
    """

    # ========================================================================
    # 采集
    # ========================================================================
    collect_data_path: str = "data/awr/collected.pkl"
    """采集数据保存路径（基础路径）。

    实际按分片保存：每满 collect_max_samples 条写一个文件，命名为
    collected_0000.pkl、collected_0001.pkl、...，与本基础路径同目录。
    文件格式：pickle，内容是 List[Dict]，每个 Dict 是一条采样。
    离线训练时 --data 直接传本基础路径即可自动合并所有分片。
    """

    collect_max_samples: int = 100000
    """每个分片的样本数，同时也是内存峰值上限。

    含义：records 缓存积累到这么多条有效样本（有奖励的）就写盘并清空，
          然后继续采集下一批。保存后缓存立即释放，
          所以控制器进程的内存峰值 ≈ 单条记录大小 × 本值。
          单条记录约 12~13KB，即：
            50000  -> 约 620MB
            100000 -> 约 1.2GB
          机器内存紧张时调小本值即可（如 20000），不影响最终数据总量。
    """

    pending_ttl: float = 600.0
    """pending 记录存活时间（秒），用于控制失败请求的内存占用。

    含义：请求发出后若超过该时间仍没收到 reward 反馈
          （请求超时/失败、客户端异常等），其记录会被定期丢弃。
          客户端 REQUEST_TIMEOUT=120s，因此 600s 足够保守，
          正常返回的反馈不会被误删。
          设为 0 或负数表示不清理。
    """

    collectors: List[Dict] = field(default_factory=lambda: [
        {"name": "random_round_robin", "enabled": True, "repeat": 1},
        {"name": "min_compute_load", "enabled": True, "repeat": 1},
        {"name": "min_network_load", "enabled": True, "repeat": 1},
        {"name": "strongest_compute", "enabled": True, "repeat": 1},
        {"name": "heuristic", "enabled": False, "repeat": 1},
        {"name": "match_pd", "enabled": False, "repeat": 1},
        {"name": "pmatch_dbalance", "enabled": False, "repeat": 1},
        {"name": "dmatch_pbalance", "enabled": False, "repeat": 1},
        {"name": "balance_pd", "enabled": False, "repeat": 1},
        {"name": "match_net", "enabled": False, "repeat": 1},
    ])
    """采集器配置列表。

    每个元素是一个 Dict：
      - "name":    采集器名称（必须在 COLLECTOR_REGISTRY 中注册）
      - "enabled": 是否启用（True/False）
      - "repeat":  每轮重复执行几次（>= 1）

    轮转逻辑：
      所有采集器按列表顺序排列，形成一个循环队列。
      每处理一个请求，取队首的采集器选动作，然后把该采集器移到队尾。
      这样保证每个采集器被均匀使用。

    repeat 的含义：
      repeat=2 表示该采集器在循环队列里出现两次，
      相当于它的采样量是其他采集器的两倍。

    可用的采集器：
      "random_round_robin"  随机选一个候选（覆盖度最广）
      "min_compute_load"    分别选 compute_load 最小的 prefill 和 decode
      "min_network_load"    选 latency/bandwidth 最小的 (i, j)
      "strongest_compute"   分别选 flops 最大的 prefill 和 mem_bw 最大的 decode
      "heuristic"           pso_direct 完全移植（能力损失+负载方差加权 argmin）
      —— 以下为 term 偏好采集器（完全分开选：不算 alpha，P 侧只看 P 单侧项、 ——
      —— D 侧只看 D 单侧项，各自 argmax（并列随机）后合并）——
      "match_pd"            优先能力匹配：P 侧 p_match、D 侧 d_match
      "pmatch_dbalance"     优先 P 侧 p_match + D 侧 d_balance
      "dmatch_pbalance"     优先 D 侧 d_match + P 侧 p_balance
      "balance_pd"          优先 p_balance + d_balance（双侧负载均衡）
      "match_net"           优先 alpha_n*n_match（纯配对项，无法拆开，保持配对枚举 argmax）

    建议：
      - 手动逐策略采集时，一次只把一个采集器 enabled 设为 true
      - 随机轮询 repeat 可以设 2，因为它覆盖率最高
    """

    # ========================================================================
    # 模型
    # ========================================================================
    checkpoint_path: str = "checkpoints/awr/model.pt"
    """模型文件路径。

    采集模式：不使用（采集模式没有模型）
    推理模式：从这个路径加载训练好的模型
    离线训练：默认保存到这个路径

    保存内容：{"actor": state_dict, "critic": state_dict}
    """

    # ========================================================================
    # 日志
    # ========================================================================
    log_dir: str = "logs/awr"
    """日志目录。

    包含：
      - train.log        离线训练日志
      - v_loss.png       V(s) 训练曲线
      - pi_loss.png      AWR 策略 loss 曲线
      - weight_stats.png 权重分布曲线
    """

    @classmethod
    def from_dict(cls, d):
        """从字典构造配置。

        只提取匹配的字段，忽略多余的键。
        这样 YAML 里可以写注释、额外的元信息，不影响加载。
        """
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in d.items() if k in fields}
        return cls(**kwargs)