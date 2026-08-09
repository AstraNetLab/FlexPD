from dataclasses import dataclass

@dataclass
class InstanceInfo:
    instance_id: int
    ip: str
    port: int
    compute_load: float = 0.0      # 0~1
    nic_load: float = 0.0          # 0~1
    nic_bandwidth: float = 0.0     # Gbps
    last_heartbeat: float = 0.0    # timestamp
