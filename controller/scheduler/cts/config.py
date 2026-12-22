"""CTS 配置。"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class CTSConfig:
    # ---- 算法选择 ----
    algorithm: str = "neural_ts"

    # ---- 模型结构 ----
    state_dim: int = 16
    # 注意：strategies 由 enabled_strategies 决定
    num_strategies: int = 6    # 会被实际 len(enabled_strategies) 覆盖

    # ---- 策略池（可配置）----
    enabled_strategies: List[str] = field(default_factory=lambda: [
        "min_network",
        "balanced",
        "min_load",
        "capability_match",
        "random",
    ])
    # 可选策略：min_load, max_compute, min_network,
    #          capability_match, balanced, max_kv, random

    # ---- Neural TS 超参 ----
    hidden: int = 32
    learning_rate: float = 1e-3
    buffer_size: int = 2000
    batch_size: int = 32
    update_every: int = 32
    l2_coef: float = 1e-4

    # ---- Tabular TS 超参 ----
    num_buckets: int = 256
    alpha_init: float = 1.0
    beta_init: float = 1.0

    # ---- 奖励 ----
    ttft_slo: float = 6.0
    min_samples_for_stats: int = 20
    sigmoid_scale: float = 1.0
    use_bucket_normalization: bool = True

    # ---- 桶统计模式 ----
    stats_update_mode: str = "fixed"
    stats_ema_alpha: float = 0.005

    # ---- 在线学习 ----
    online_learning: bool = True
    online_warmup_steps: int = 2000   # ★ 前 N 步纯随机探索
    sync_interval: int = 50           # 每 N 次 reward 更新同步部署模型

    # ---- 策略执行 ----
    topk_ratio: float = 0.1           # 阈值采样比例（当等值池不足时用）
    equal_pool_tolerance: float = 0.05  # ★ 等值池容忍度（相对最优）

    # ---- 持久化 ----
    save_path: str = "checkpoints/cts_state.pt"
    save_interval: int = 100

    # ---- 在线指标 ----
    metrics_path: str = "logs/cts/online_metrics.csv"
    details_path: str = "logs/cts/online_details.pkl"
    details_flush_every: int = 100
    metrics_flush_every: int = 10

    # ---- 设备 ----
    device: str = "cpu"

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})