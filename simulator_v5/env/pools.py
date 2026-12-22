"""拓扑常量：池规格、KV 字节数与默认数据集。

从 topology.py 拆出，供 topology / network 共同引用，避免循环依赖。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional

# KV 每 token 字节数：优先读仓库根目录 models/model_profiles.yaml（换模型自动生效），
# 取不到时回退到 Qwen2.5-7B 的实测值 57344。
_KV_PROFILE_MODEL = "Qwen2.5-7B-Instruct"
_KV_BYTES_FALLBACK = 57344


def _load_kv_bytes_per_token(model_name: str = _KV_PROFILE_MODEL,
                            fallback: int = _KV_BYTES_FALLBACK) -> int:
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from models import kv_bytes_per_token  # type: ignore
        value = int(round(float(kv_bytes_per_token(model_name))))
        return value if value > 0 else fallback
    except Exception:
        return fallback


QWEN25_7B_KV_BYTES_PER_TOKEN = _load_kv_bytes_per_token()

# 扩容副本的命名后缀（``P1_copy`` / ``P1_copy2`` 都还原为基础池 ``P1``）。
POOL_COPY_SUFFIX = "_copy"


def base_pool_name(name: str) -> str:
    """去掉扩容副本后缀，返回基础池名。"""
    if POOL_COPY_SUFFIX in name:
        return name.split(POOL_COPY_SUFFIX, 1)[0]
    return name


# 训练默认使用 Azure LLM Inference Trace（与 client benchmark 同源）。
# 数据集随 simulator 一起分发（simulator/dataset/），可整目录搬到训练机上直接跑。
_DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset" / "data"
_AZURE_DATASET = _DATASET_DIR / "AzureLLMInferenceTrace_conv_hot_1hour.csv"
_AZURE_DATASET_EXTERNAL = (
    Path(__file__).resolve().parents[2]
    / "temp" / "BurstGPT" / "data" / "azure_conv"
    / "AzureLLMInferenceTrace_conv_hot_1hour.csv"
)
_LEGACY_DATASET = _DATASET_DIR / "BurstGPT_1.csv"
if _AZURE_DATASET.exists():
    DEFAULT_DATASET = _AZURE_DATASET
elif _AZURE_DATASET_EXTERNAL.exists():
    DEFAULT_DATASET = _AZURE_DATASET_EXTERNAL
else:
    DEFAULT_DATASET = _LEGACY_DATASET


@dataclass(frozen=True)
class PrefillPoolSpec:
    """prefill 池规格。

    ``max_prompt_throughput`` 是**每实例**处理能力（tokens/s），与主系统
    ``config/run/gatewayP*.yaml`` 的写法一致；池级能力 = 该值 × ``instances``。
    ``flops`` 是单池算力（TFLOPS），只用于 rank 归一化。
    """

    name: str
    machine: str
    flops: float
    max_prompt_throughput: float
    instances: int = 2
    # 单实例算力速度系数：>1 表示更快（TTFT profile 同比缩小），<1 更慢。
    speed_factor: float = 1.0

    @property
    def pool_prompt_throughput(self) -> float:
        return float(self.max_prompt_throughput) * max(1, int(self.instances))

    def scaled(self, factor: float, instances: Optional[int] = None) -> "PrefillPoolSpec":
        """按算力倍数缩放（flops / 每实例吞吐 / 速度系数），可选覆盖实例数。"""
        factor = max(1e-6, float(factor))
        return replace(
            self,
            flops=float(self.flops) * factor,
            max_prompt_throughput=float(self.max_prompt_throughput) * factor,
            speed_factor=float(self.speed_factor) * factor,
            instances=int(self.instances) if instances is None else max(1, int(instances)),
        )


@dataclass(frozen=True)
class DecodePoolSpec:
    """decode 池规格。

    ``max_decode_req_num`` 是**每实例**并发上限（个），池级上限 = 该值 × ``instances``。
    ``mem_bandwidth`` 是单池显存带宽（GB/s），只用于 rank 归一化。
    """

    name: str
    machine: str
    mem_bandwidth: float
    max_decode_req_num: float
    instances: int = 2
    speed_factor: float = 1.0
    # 每实例**有效运行点**（L2 标定容量），实测标定值。
    # 只用于健康度 / 负载归一化，不参与准入；0 表示回退到 max_decode_req_num。
    # 与 max_decode_req_num（L1 理论上限）解耦，避免为改特征口径去动准入语义。
    calibrated_capacity: float = 0.0

    @property
    def effective_capacity(self) -> float:
        cap = float(self.calibrated_capacity or 0.0)
        return cap if cap > 0 else float(self.max_decode_req_num)

    @property
    def pool_decode_req_num(self) -> float:
        return float(self.max_decode_req_num) * max(1, int(self.instances))

    @property
    def pool_effective_capacity(self) -> float:
        return float(self.effective_capacity) * max(1, int(self.instances))

    def scaled(self, factor: float, instances: Optional[int] = None) -> "DecodePoolSpec":
        """按显存带宽倍数缩放；并发上限取决于 KV 容量，不随速度缩放。"""
        factor = max(1e-6, float(factor))
        return replace(
            self,
            mem_bandwidth=float(self.mem_bandwidth) * factor,
            speed_factor=float(self.speed_factor) * factor,
            instances=int(self.instances) if instances is None else max(1, int(instances)),
        )


# 池级常量的原始口径是"每池 2 实例"，这里统一换算成每实例值，与 config/run/
# gateway*.yaml 一一对应（如 P1 池级 25499.77 / 2 = 12749.885）。
PREFILL_POOLS: Dict[str, PrefillPoolSpec] = {
    "P1": PrefillPoolSpec("P1", "170", flops=209.6, max_prompt_throughput=12749.885),
    "P2": PrefillPoolSpec("P2", "169", flops=104.8, max_prompt_throughput=6374.9425),
    "P3": PrefillPoolSpec("P3", "167", flops=35.58, max_prompt_throughput=2823.3735),
    # P4：零样本泛化实验用的第 4 个 Prefill 池，规格复制 P1，与 P2 同机（169，
    # 复用已有 profile）。加入后 PAIRS 变成 4x4=16 组合，可构造 8/12 候选的未见拓扑。
    "P4": PrefillPoolSpec("P4", "169", flops=209.6, max_prompt_throughput=12749.885),
}

DECODE_POOLS: Dict[str, DecodePoolSpec] = {
    # calibrated_capacity：实测有效运行点（每实例）。100 步 QPS=10 采样：
    # 池级 P90 3/3/2、峰值 6/4/2，折合每实例 P90 ≈1.5/1.5/1.0，
    # 按 P90×1.5~2 取整得 2/2/1。它是 L2 标定值，与 L1 理论上限
    # （max_decode_req_num=128/64/16）分开，只影响健康度归一化。
    "D1": DecodePoolSpec("D1", "170", mem_bandwidth=3584.0, max_decode_req_num=128.0,
                         calibrated_capacity=2.0),
    "D2": DecodePoolSpec("D2", "169", mem_bandwidth=1792.0, max_decode_req_num=64.0,
                         calibrated_capacity=2.0),
    "D3": DecodePoolSpec("D3", "166", mem_bandwidth=936.0, max_decode_req_num=16.0,
                         calibrated_capacity=1.0),
    # D4：与 P4 同机（169），规格复制 D1
    "D4": DecodePoolSpec("D4", "169", mem_bandwidth=3584.0, max_decode_req_num=128.0,
                         calibrated_capacity=2.0),
}


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(max(float(value), lower), upper)


def build_rank_map(values: Dict[str, float]) -> Dict[str, float]:
    max_value = max((max(float(value), 0.0) for value in values.values()), default=0.0)
    if max_value <= 0:
        return {name: 0.5 for name in values}
    return {name: clamp(value / max_value, 0.01, 0.99) for name, value in values.items()}


PREFILL_RANKS = build_rank_map({name: spec.flops for name, spec in PREFILL_POOLS.items()})
DECODE_RANKS = build_rank_map({name: spec.mem_bandwidth for name, spec in DECODE_POOLS.items()})
