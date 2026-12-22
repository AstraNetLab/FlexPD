"""Pairwise Scorer 一级调度器配置（特征 v3：state 5 + pair 9）。"""
from dataclasses import dataclass


@dataclass
class PairwiseConfig:
    # 模型权重路径（.pt 文件），PSO 预训练 + DDQN 产物均可（结构相同）
    checkpoint_path: str = ""
    # 推理设备：cpu / cuda
    device: str = "cpu"
    # RequestRanker 滑窗大小，需与训练侧一致（simulator 默认 500）
    request_rank_window: int = 500
    # 取模型打分排名前 k 个配对随机选择（=1 即贪心选最优），避免惊群
    topk: int = 1
    # 模型加载失败 / 推理异常时回退的算法
    fallback_algorithm: str = "pso_direct"
