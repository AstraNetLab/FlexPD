"""Pairwise Scorer v3 一级调度器配置。"""
from dataclasses import dataclass


@dataclass
class PairwiseConfig:
    # 模型权重路径（simulator_v3 训练产物，DDQN / bandit / RankNet 都可）
    checkpoint_path: str = ""
    # 推理设备：cpu / cuda
    device: str = "cpu"
    # RequestRanker 滑窗大小，需与训练侧一致（simulator_v3 默认 500）
    request_rank_window: int = 500
    # KV bytes per token；默认 7B 模型，可从 models 包自动读取
    kv_bytes_per_token: int = 57344
    # compress_factor：KV 压缩系数（训练侧默认 1.0）
    compress_factor: float = 1.0
    # 取模型打分排名前 k 个配对随机选择（=1 即贪心选最优），避免惊群
    topk: int = 1
    # 模型加载失败 / 推理异常时回退的算法
    fallback_algorithm: str = "pso_direct"
