from dataclasses import dataclass

@dataclass
class PoolNetworkState:
    prefill_pool_id: int
    decode_pool_id: int
    bandwidth: float       # 当前可用带宽 (Mbps)：同机取 PCIe 剩余，跨机取 NIC 剩余
    latency: float         # 链路往返时延 (ms)
    max_bandwidth: float = 0.0  # 最大带宽 (Mbps)：同机取 PCIe 标称，跨机取 NIC 标称
    same_machine: bool = False    # P-D 是否同机（同机走 PCIe/NVLink，跨机走网卡）
    pcie_bandwidth: float = 0.0   # 同机时的 PCIe 可用带宽 (Mbps)
    pcie_rtt_ms: float = 0.0      # 同机时的 PCIe 往返时延 (ms)
