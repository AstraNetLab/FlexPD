# instance/MetricService.py
import time
import threading
import random
import logging
from collections import deque
from typing import Optional, Tuple, Dict
import requests
from prometheus_client.parser import text_string_to_metric_families

class MetricCollector:
    """采集 vLLM 实例的吞吐量与运行态指标（支持 mock 模式）

    本模块仅负责感知：prompt/gen 吞吐量、KV 缓存利用率、running/waiting 请求数，
    以及 GPU 利用率/显存占用（pynvml，实时）。
    compute_load 与 NIC 指标已迁移至网关侧处理，此处不再感知。
    """

    def __init__(self, config):
        self.config = config
        self.mock_enabled = config.instance.mock_enabled
        self.vllm_ip = config.instance.vllm_ip
        self.vllm_port = config.instance.vllm_port
        self.vllm_timeout = config.vllm.timeout

        # vLLM 吞吐量/运行态监控（仅 real 模式）
        self.monitor = None
        if not self.mock_enabled:
            # 若 vllm_ip 为 0.0.0.0 则用 127.0.0.1 访问 Prometheus
            prometheus_host = self.vllm_ip
            if prometheus_host in ("0.0.0.0", "::"):
                prometheus_host = "127.0.0.1"
            self.monitor = ThroughputMonitor(
                host=f"{prometheus_host}:{self.vllm_port}",
                interval=config.vllm.sample_interval,
                window_size=config.vllm.window_size,
                timeout=config.vllm.timeout
            )
            self.monitor.start()

        # GPU 实时指标（pynvml 不可用时自动降级为 0）
        self._nvml = None
        self._nvml_handle = None
        self._gpu_index = int(config.instance.get("gpu_index", 0) or 0)
        self._init_nvml()

    def _init_nvml(self):
        """初始化 NVML；失败则 GPU 指标恒为 0"""
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self._gpu_index)
            logging.info(f"GPU 指标采集已启用 (index={self._gpu_index})")
        except Exception as e:
            self._nvml = None
            self._nvml_handle = None
            logging.warning(f"pynvml 不可用，GPU 指标上报 0: {e}")

    def _read_gpu(self) -> Dict[str, float]:
        """读取一次 GPU 利用率与显存占用；失败返回 0"""
        if not self._nvml or not self._nvml_handle:
            return {"gpu_util": 0.0, "gpu_mem_usage": 0.0}
        try:
            util = float(self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            mem_usage = float(mem.used) / float(mem.total) * 100.0 if mem.total else 0.0
            return {"gpu_util": util, "gpu_mem_usage": mem_usage}
        except Exception as e:
            logging.debug(f"GPU 指标读取失败: {e}")
            return {"gpu_util": 0.0, "gpu_mem_usage": 0.0}

    def collect(self) -> Dict[str, float]:
        """返回实例感知的原始指标，交由网关聚合计算 compute_load

        字段：
            prompt_tps:         输入吞吐量 (tokens/s)
            gen_tps:            输出吞吐量 (tokens/s)
            kv_cache_usage:     KV 缓存利用率 (0~100)
            running_reqs:        正在运行的请求数
            waiting_reqs:       等待队列请求数
            gpu_util:           GPU 利用率 (0~100)
            gpu_mem_usage:      GPU 显存占用率 (0~100)
        """
        gpu = self._read_gpu()
        if self.mock_enabled:
            return {
                "prompt_tps": random.uniform(0, 5000),
                "gen_tps": random.uniform(0, 2000),
                "kv_cache_usage": random.uniform(0, 100),
                "running_reqs": random.randint(0, 16),
                "waiting_reqs": random.randint(0, 8),
                "gpu_util": random.uniform(0, 100),
                "gpu_mem_usage": random.uniform(0, 100),
            }

        if not self.monitor:
            logging.debug("ThroughputMonitor 未启动，指标返回 0")
            return {
                "prompt_tps": 0.0, "gen_tps": 0.0,
                "kv_cache_usage": 0.0, "running_reqs": 0, "waiting_reqs": 0,
                "gpu_util": gpu["gpu_util"], "gpu_mem_usage": gpu["gpu_mem_usage"],
            }

        prompt_tps, gen_tps = self.monitor.get_throughput()
        running, waiting, kv_cache = self.monitor.get_runtime_metrics()
        return {
            "prompt_tps": prompt_tps,
            "gen_tps": gen_tps,
            "kv_cache_usage": kv_cache,
            "running_reqs": running,
            "waiting_reqs": waiting,
            "gpu_util": gpu["gpu_util"],
            "gpu_mem_usage": gpu["gpu_mem_usage"],
        }

    def stop(self):
        if self.monitor:
            self.monitor.stop()
        if self._nvml:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass


# ---------- vLLM 指标监控（吞吐量 + 运行态） ----------
def fetch_prometheus_metrics(host: str, timeout: float):
    """从 vLLM 的 /metrics 端点获取 Prometheus 指标"""
    # 0.0.0.0 在客户端无效，替换为 127.0.0.1
    if host.startswith("0.0.0.0:") or host.startswith("0.0.0.0/"):
        host = "127.0.0.1" + host[len("0.0.0.0"):]
    url = f"http://{host}/metrics"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    metrics_data = {}
    for family in text_string_to_metric_families(resp.text):
        metrics_data[family.name] = {
            'type': family.type,
            'samples': [
                {'name': sample.name, 'value': sample.value, 'labels': sample.labels}
                for sample in family.samples
            ]
        }
    return metrics_data


def _metric_value(metrics: Dict, names, default=0.0):
    """从 family->samples 结构中按名称列表依次取值，返回第一个有效值"""
    for name in names:
        fam = metrics.get(name)
        if fam and fam.get('samples'):
            try:
                return float(fam['samples'][0]['value'])
            except (ValueError, TypeError, IndexError):
                continue
    return default


class ThroughputMonitor:
    """后台线程拉取 vLLM Prometheus 指标，提供吞吐量与运行态查询"""

    def __init__(self, host: str, interval: float = 0.1, window_size: float = 2.0, timeout: float = 2.0):
        self.host = host
        self.interval = interval
        self.window_size = window_size
        self.timeout = timeout
        self._history = deque()             # (time, prompt_total, gen_total)
        self._runtime = (0, 0, 0.0)         # (running, waiting, kv_cache_percent)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)

    def _monitor_loop(self):
        fail_count = 0
        while self._running:
            try:
                metrics = fetch_prometheus_metrics(self.host, self.timeout)
                p_val = _metric_value(metrics, ("vllm:prompt_tokens", "vllm:prompt_tokens_total"))
                g_val = _metric_value(metrics, ("vllm:generation_tokens", "vllm:generation_tokens_total"))
                curr = time.time()

                # 运行态指标
                running = int(_metric_value(metrics, ("vllm:num_requests_running",), 0))
                waiting = int(_metric_value(metrics, ("vllm:num_requests_waiting",), 0))
                kv = _metric_value(metrics, ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"), 0.0)
                # vLLM 上报的是 0~1 的小数，转为百分比；若已大于 1 则视为百分比
                kv_percent = kv * 100.0 if kv <= 1.0 else kv

                with self._lock:
                    self._history.append((curr, p_val, g_val))
                    threshold = curr - self.window_size
                    while self._history and self._history[0][0] < threshold:
                        self._history.popleft()
                    self._runtime = (running, waiting, kv_percent)
                fail_count = 0
            except Exception as e:
                fail_count += 1
                if fail_count <= 3 or fail_count % 30 == 0:
                    logging.warning(f"ThroughputMonitor 采集失败({fail_count}): {e}")
            time.sleep(self.interval)

    def get_throughput(self) -> Tuple[float, float]:
        """返回 (prompt_tps, gen_tps)"""
        curr = time.time()
        with self._lock:
            threshold = curr - self.window_size
            while self._history and self._history[0][0] < threshold:
                self._history.popleft()
            if len(self._history) < 2:
                return 0.0, 0.0
            t0, p0, g0 = self._history[0]
            t1, p1, g1 = self._history[-1]
            dt = t1 - t0
            if dt <= 0:
                return 0.0, 0.0
            return (p1 - p0) / dt, (g1 - g0) / dt

    def get_runtime_metrics(self) -> Tuple[int, int, float]:
        """返回 (running_reqs, waiting_reqs, kv_cache_usage_percent)"""
        with self._lock:
            return self._runtime
