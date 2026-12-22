"""RL 特征与观察数据结构。

从 env/simulator.py 拆出的纯计算部分：观察/步进/完成记录，以及
请求规模分位、负载健康度、容量损失等特征工具。不持有任何仿真状态。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..env.topology import (
    DECODE_POOLS,
    DECODE_RANKS,
    POOL_COPY_SUFFIX,
    PREFILL_POOLS,
    PREFILL_RANKS,
    QWEN25_7B_KV_BYTES_PER_TOKEN,
    clamp,
)


# 请求规模分位的滑窗长度。PSO 默认 2000，但单 episode 只有 limit（约 1000）个请求，
# 2000 的窗口永远不会滑动；取 300 让窗口真正随流量组成滚动（与 PSO 在长流中的行为一致）。
REQUEST_RANK_WINDOW = 500

# 特征口径 v6：双塔模型，state 5 维 + pair 6 维。
# state = [prompt_norm, response_norm,                       # 请求规模上下文
#          p_health_mean, d_health_mean, net_health_mean]   # 全局负载健康度均值
# pair  = [p_match, n_match, d_match,                       # 1 - 三段容量损失
#          p_health, d_health, net_health]                  # 1 - 三段负载
# 其中 s(x)=x/(1+x)，用于把可 >1 的负载压到 [0,1) 且保持严格单调。
# state 后 3 维是「健康度均值」而非负载均值，全部越大越好：
#   p_health_mean = mean(1 - s(pool_load))，d_health_mean 同理；
#   net_health_mean = mean(1 - link_util)。
# pair 的 6 维同样全部越大越好，用于区分不同 (P, D) 候选。
STATE_DIM = 5
PAIR_DIM = 6
# 链路 RTT（主系统 NetworkState.latency / pcie_rtt_ms 的实测口径）
DEFAULT_LOCAL_RTT_MS = 0.05
# 跨机 RTT 按主系统 Prefill 网关实测 /health HTTP RTT（约 2ms）
DEFAULT_CROSS_RTT_MS = 2.0
# 数据集默认打乱种子（先全量打乱再取前 limit 条）
DEFAULT_SHUFFLE_SEED = 42


@dataclass
class CompletedRecord:
    """一个请求的完成记录，用于计算 bandit reward。"""
    request_id: str
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    slo_ttft_ms: float
    slo_tpot_ms: float
    slo_e2e_ms: float
    # goodput 口径：输入 prompt token 与输出 response token 都计入
    prompt_tokens: int = 0
    response_tokens: int = 0
    # 完成时刻（仿真毫秒），用于日志侧统计整轮实测 goodput
    completed_ms: float = 0.0


@dataclass
class Observation:
    """决策点观察。"""
    state: np.ndarray            # shape (5,)，请求规模 + 全局负载健康度均值
    pair_feats: np.ndarray       # shape (N, 6)，N 固定为活跃池槽位数 3×3=9
    mask: np.ndarray             # shape (N,)
    current_request: Optional[dict]   # 当前 arrival 请求原始 payload
    pair_names: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class StepResult:
    observation: Optional[Observation]
    completed: List[CompletedRecord]
    done: bool


def _saturate(value: float) -> float:
    """负载类特征的单调压缩 x/(1+x)。

    负载可 >1（过载），clamp 到 1.0 会抹平过载区差异；该映射严格单调且落在 [0,1)。
    """
    value = max(0.0, float(value))
    return value / (1.0 + value)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """PSO 的非对称容量损失：容量不足全额罚，容量过剩只罚一半。"""
    diff = float(capacity_rank) - float(request_rank)
    return 0.5 * diff if diff >= 0 else -diff


def _build_rank_map(values: Dict[str, float]) -> Dict[str, float]:
    """值归一化到 0.01~0.99（分母为当前存活池最大值），与主系统一致。"""
    max_v = max((max(float(v), 0.0) for v in values.values()), default=0.0)
    if max_v <= 0:
        return {name: 0.5 for name in values}
    return {name: clamp(v / max_v, 0.01, 0.99) for name, v in values.items()}


def kv_transfer_ms(tokens: int, bandwidth_mbps: float, compress_factor: float) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    bytes_ = max(1, tokens) * QWEN25_7B_KV_BYTES_PER_TOKEN * compress_factor
    return (bytes_ * 8.0) / (bandwidth_mbps * 1000.0)


# P_equiv_instances / D_equiv_instances：实例数 × 相对算力（来自 PREFILL_RANKS/DECODE_RANKS）
def compute_equiv_instances() -> Tuple[Dict[str, float], Dict[str, float]]:
    p_equiv = {name: 2.0 * PREFILL_RANKS[name] for name in PREFILL_POOLS}
    d_equiv = {name: 2.0 * DECODE_RANKS[name] for name in DECODE_POOLS}
    return p_equiv, d_equiv


P_EQUIV_INSTANCES, D_EQUIV_INSTANCES = compute_equiv_instances()
MAX_P_EQUIV = max(P_EQUIV_INSTANCES.values())
MAX_D_EQUIV = max(D_EQUIV_INSTANCES.values())
