from dataclasses import dataclass

@dataclass
class InstanceInfo:
    instance_id: int
    ip: str
    port: int
    prompt_tps: float = 0.0          # 输入吞吐量 (tokens/s)
    gen_tps: float = 0.0            # 输出吞吐量 (tokens/s)
    kv_cache_usage: float = 0.0     # KV 缓存利用率 (0~100)
    running_reqs: int = 0           # 正在运行的请求数
    waiting_reqs: int = 0          # 等待队列请求数
    gpu_util: float = 0.0           # GPU 利用率 (0~100)
    gpu_mem_usage: float = 0.0      # GPU 显存占用率 (0~100)
    last_heartbeat: float = 0.0    # timestamp
