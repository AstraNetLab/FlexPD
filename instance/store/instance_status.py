# gateway/instance/store/instance_status.py
from dataclasses import dataclass

@dataclass
class InstanceStatus:
    vllm_ip: str
    vllm_port: int
    compute_load: float = 0.0       # 0~1，负载指数
    nic_load: float = 0.0           # 0~1，网卡利用率
    nic_bandwidth: float = 0.0      # Mbps，当前可用带宽（或理论带宽）
    last_collect_time: float = 0.0  # 最近一次采集时间戳
    registered: bool = False        # 是否已注册到池代理
    instance_id: int = -1           # 池代理分配的实例 ID