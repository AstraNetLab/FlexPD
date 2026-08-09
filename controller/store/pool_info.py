from dataclasses import dataclass
from enum import Enum

class PoolType(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"

@dataclass
class PoolInfo:
    pool_id: int
    pool_type: PoolType
    ip: str
    port: int
    instance_count: int          # 实例数量
    flops: float                 # FLOPS (TFLOPS)
    mem_bw: float                # 内存带宽 (GB/s)
    compute_load: float          # 算力负载状态 0~1
    nic_load: float              # 网卡负载状态 0~1
    model_name: str              # 模型型号
    region: int                  # 区域编号
    last_heartbeat: float        # 上次交互时间戳 (time.time())
    nic_bandwidth: float         # 网卡带宽 (Gbps)
