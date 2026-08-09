from dataclasses import dataclass

@dataclass
class PoolNetworkState:
    prefill_pool_id: int
    decode_pool_id: int
    bandwidth: float   # Gbps
    latency: float     # ms
