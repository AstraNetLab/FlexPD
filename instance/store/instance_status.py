# gateway/instance/store/instance_status.py
from dataclasses import dataclass

@dataclass
class InstanceStatus:
    vllm_ip: str
    vllm_port: int
    prompt_tps: float = 0.0          # 输入吞吐量 (tokens/s)
    gen_tps: float = 0.0            # 输出吞吐量 (tokens/s)
    kv_cache_usage: float = 0.0     # KV 缓存利用率 (0~100)
    running_reqs: int = 0           # 正在运行的请求数
    waiting_reqs: int = 0          # 等待队列请求数
    gpu_util: float = 0.0           # GPU 利用率 (0~100)
    gpu_mem_usage: float = 0.0      # GPU 显存占用率 (0~100)
    last_collect_time: float = 0.0 # 最近一次采集时间戳
    registered: bool = False        # 是否已注册到池代理
    instance_id: int = -1           # 池代理分配的实例 ID
