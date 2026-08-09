from dataclasses import dataclass

@dataclass
class DecodePoolInfo:
    decode_pool_id: int
    ip: str
    port: int
    latency: float = -1.0          # 毫秒，-1 表示不可达
