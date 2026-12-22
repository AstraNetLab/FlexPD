"""Pointwise Scorer 一级调度器配置。"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class PointwiseConfig:
    # 模型权重路径（simulator_v5 训练产物，feature_version=6 / 11 维特征）
    checkpoint_path: str = ""
    # 推理设备：cpu / cuda
    device: str = "cpu"
    # 取模型打分排名前 k 个候选随机选择（=1 即贪心选最优），避免惊群
    topk: int = 1
    # 模型加载失败 / 推理异常时回退的算法
    fallback_algorithm: str = "pso_direct"

    # ---- 特征口径（必须与训练侧一致，改则 bump feature_version）----
    # KV bytes per token；默认 7B 模型，可从 models 包自动读取
    kv_bytes_per_token: int = 57344
    compress_factor: float = 1.0

    # ---- 调度日志 ----
    # 总开关；关闭时零开销（不构造日志对象）
    log_enabled: bool = False
    # 保存位置：相对路径相对进程工作目录，绝对路径直接用
    log_path: str = "logs/pointwise_schedule.jsonl"
    # 采样粒度：每 N 次调度**记录** 1 条（1 = 每条都记）
    log_every_n: int = 1
    # 落盘粒度：每积累 N 条记录才统一写文件并 flush（1 = 每条都落盘）
    # 推荐：log_every_n=1 + log_flush_every_n=64，一条不丢但 I/O 降到 1/64
    log_flush_every_n: int = 1
    # 时间兜底：距上次落盘超过该秒数时强制写盘（低负载下缓冲区不会久挂）
    log_flush_interval_s: float = 5.0
    # 单条记录里是否附带特征名（只在首行 meta 里写一次，避免逐条膨胀）
    log_feature_names: bool = True
    # 可选：只记录这些池对（空 = 不限制），例如 ["P1->D1", "P1->D2"]
    log_only_pairs: List[str] = field(default_factory=list)


# SchedulerService 通过 config 模块统一取配置类名；保留 PairwiseConfig 别名以兼容
# 旧的热切换代码路径。
CONFIG_CLASS = PointwiseConfig
PairwiseConfig = PointwiseConfig
