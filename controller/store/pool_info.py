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
    nic_bandwidth: float         # 当前可用网卡带宽 (Mbps，网关实时上报)
    machine_id: str = ""         # 机器标识（hostname），用于同机 P-D 判定

    # ---- 静态能力（注册时上报一次，之后不变） ----
    max_nic_bandwidth: float = 0.0      # 网卡标称最大带宽 (Mbps)
    max_prompt_throughput: float = 0.0  # prefill 池处理能力基准 (tokens/s)
    max_decode_req_num: int = 0         # decode 池并发能力基准 (个)
    pcie_tx_mbps: float = 0.0           # PCIe 上行带宽 (Mbps)
    pcie_rx_mbps: float = 0.0           # PCIe 下行带宽 (Mbps)

    # ---- 实时聚合指标（实例 → 网关 → 控制器） ----
    gpu_util: float = 0.0               # 池内实例 GPU 利用率均值 (0~100)
    gpu_mem_usage: float = 0.0          # 池内实例显存占用率均值 (0~100)
    pcie_available_mbps: float = 0.0    # PCIe 剩余可用带宽（网关实时上报，Mbps）
    pcie_rtt_ms: float = 0.05           # PCIe 同机往返时延（网关上报，ms）
