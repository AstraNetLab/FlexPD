# gateway/instance/MetricService.py
import time
import socket
import threading
import random
import logging
from collections import deque
from typing import Optional, Tuple, Dict
import psutil
import requests
from prometheus_client.parser import text_string_to_metric_families

class MetricCollector:
    """采集 vLLM 实例的算力和网络指标（支持 mock 模式）"""

    def __init__(self, config):
        self.config = config
        self.mock_enabled = config.instance.mock_enabled
        self.vllm_ip = config.instance.vllm_ip
        self.vllm_port = config.instance.vllm_port
        self.quiescent_throughput = config.vllm.quiescent_throughput
        self.vllm_timeout = config.vllm.timeout
        self.net_sample_interval = config.network.sample_interval
        self.mock_compute_min = config.instance.mock_compute_load_min
        self.mock_compute_max = config.instance.mock_compute_load_max
        self.mock_nic_min = config.instance.mock_nic_load_min
        self.mock_nic_max = config.instance.mock_nic_load_max
        self.mock_bw_min = config.instance.mock_nic_bandwidth_min
        self.mock_bw_max = config.instance.mock_nic_bandwidth_max

        # 网络相关
        self.iface = self._get_interface_from_ip(self.vllm_ip) if not self.mock_enabled else None
        self.max_bandwidth = self._get_max_bandwidth(self.iface) if not self.mock_enabled and self.iface else 0.0
        if not self.mock_enabled and not self.iface:
            logging.warning(f"无法根据 vllm_ip={self.vllm_ip} 找到网卡，网络指标将上报 0")

        # vLLM 吞吐量监控（仅 real 模式）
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

    @staticmethod
    def _get_interface_from_ip(target_ip: str):
        """根据 IP 查找网卡名；若 target_ip 为 0.0.0.0 则回退到第一个可用网卡"""
        interfaces = psutil.net_if_addrs()
        for iface_name, addrs in interfaces.items():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address == target_ip:
                    return iface_name
        # 回退：取第一个非 loopback、处于 UP 状态的网卡
        stats = psutil.net_if_stats()
        for iface_name, iface_stats in stats.items():
            if iface_stats.isup and iface_name != 'lo':
                return iface_name
        # 最后回退：取第一个有 IPv4 地址的网卡
        for iface_name, addrs in interfaces.items():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address != '127.0.0.1':
                    return iface_name
        return None

    @staticmethod
    def _get_max_bandwidth(iface: str) -> float:
        if not iface:
            return 0.0
        stats = psutil.net_if_stats()
        if iface in stats and stats[iface].isup:
            return float(stats[iface].speed)  # Mbps
        return 0.0

    def collect(self) -> Dict[str, float]:
        """返回 {compute_load, nic_load, nic_bandwidth}，负载值均在 0~1 之间，带宽为 Mbps"""
        if self.mock_enabled:
            compute = random.uniform(self.mock_compute_min, self.mock_compute_max)
            nic_load = random.uniform(self.mock_nic_min, self.mock_nic_max)
            nic_bw = random.uniform(self.mock_bw_min, self.mock_bw_max)
            return {
                "compute_load": compute,
                "nic_load": nic_load,
                "nic_bandwidth": nic_bw,
            }
        else:
            # 真实采集
            compute_load = self._get_compute_load()
            nic_load, nic_bw = self._get_network_metrics()
            return {
                "compute_load": compute_load,
                "nic_load": nic_load,
                "nic_bandwidth": nic_bw,
            }

    def _get_compute_load(self) -> float:
        """返回负载指数（0~1），若无法获取则返回 0.0"""
        if self.monitor:
            prompt_tps, gen_tps = self.monitor.get_throughput()
            current_tps = prompt_tps + gen_tps
            if self.quiescent_throughput > 0:
                return min(current_tps / self.quiescent_throughput, 1.0)
            else:
                return 0.0
        else:
            logging.debug("ThroughputMonitor 未启动，compute_load 返回 0")
            return 0.0

    def _get_network_metrics(self) -> Tuple[float, float]:
        """返回 (nic_load, nic_bandwidth_mbps)，失败返回 (0.0, 0.0)"""
        if not self.iface:
            return 0.0, 0.0
        try:
            old = psutil.net_io_counters(pernic=True).get(self.iface)
            if not old:
                logging.debug(f"无法读取网卡 {self.iface} 的 IO 计数")
                return 0.0, 0.0
            time.sleep(self.net_sample_interval)
            new = psutil.net_io_counters(pernic=True).get(self.iface)
            if not new:
                return 0.0, 0.0
            sent = new.bytes_sent - old.bytes_sent
            recv = new.bytes_recv - old.bytes_recv
            total_bps = (sent + recv) * 8 / self.net_sample_interval  # bps
            total_mbps = total_bps / 1_000_000
            if self.max_bandwidth > 0:
                nic_load = min(total_mbps / self.max_bandwidth, 1.0)
                nic_bandwidth = self.max_bandwidth - total_mbps  # 可用带宽
                nic_bandwidth = max(nic_bandwidth, 0.0)
            else:
                nic_load = 0.0
                nic_bandwidth = 0.0
            return nic_load, nic_bandwidth
        except Exception as e:
            logging.debug(f"采集网络指标异常: {e}")
            return 0.0, 0.0

    def stop(self):
        if self.monitor:
            self.monitor.stop()


# ---------- vLLM 吞吐量监控（参考提供的代码） ----------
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

class ThroughputMonitor:
    def __init__(self, host: str, interval: float = 0.1, window_size: float = 3.0, timeout: float = 2.0):
        self.host = host
        self.interval = interval
        self.window_size = window_size
        self.timeout = timeout
        self._history = deque()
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
                p_data = metrics.get('vllm:prompt_tokens', {}).get('samples', [])
                g_data = metrics.get('vllm:generation_tokens', {}).get('samples', [])
                p_val = p_data[0]['value'] if p_data else 0.0
                g_val = g_data[0]['value'] if g_data else 0.0
                curr = time.time()
                with self._lock:
                    self._history.append((curr, p_val, g_val))
                    threshold = curr - self.window_size
                    while self._history and self._history[0][0] < threshold:
                        self._history.popleft()
                fail_count = 0  # 成功采集后重置失败计数
            except Exception as e:
                fail_count += 1
                if fail_count <= 3 or fail_count % 30 == 0:
                    logging.warning(f"ThroughputMonitor 采集失败({fail_count}): {e}")
            time.sleep(self.interval)

    def get_throughput(self):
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