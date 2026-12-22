# common/utils/nic_sensor.py
"""
网关侧网卡指标感知（与 RTT 感知同级）。

NIC 相关指标（nic_load、nic_bandwidth）原本由实例模块采集后上报聚合，
现迁移至网关侧直接感知，避免实例逐级上报。

实现参考 test/perception_vllm.py：后台线程按采样窗口读取网卡 IO 计数差，
计算发送/接收/使用速率，并据此得到网卡利用率(0~1)与可用带宽(Mbps)。
网关状态上报任务通过 get() 读取最新值，无需逐次阻塞。
"""
import time
import socket
import threading
import logging
from typing import Optional, Tuple

import psutil


def select_interface(bind_ip: Optional[str], interface: Optional[str]) -> Optional[str]:
    """根据 IP 或名称选择网卡，均未指定则取第一块非回环 UP 网卡"""
    if interface:
        return interface
    if bind_ip:
        for name, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address == bind_ip:
                    return name
    for name, stats in psutil.net_if_stats().items():
        if stats.isup and name.lower() not in ("lo", "loopback"):
            return name
    return None


def nic_speed_mbps(interface: Optional[str]) -> float:
    """获取网卡标称速率（Mbps）"""
    if not interface:
        return 0.0
    stats = psutil.net_if_stats().get(interface)
    return float(stats.speed) if stats and stats.isup and stats.speed > 0 else 0.0


class NicSensor:
    """网关侧网卡指标感知器：后台线程持续采样，get() 读取最新结果"""

    def __init__(self, bind_ip: Optional[str] = None, interface: Optional[str] = None,
                 sample_interval: float = 0.05, max_bandwidth_hint: Optional[float] = None):
        self.sample_interval = max(0.01, sample_interval)
        self.iface = select_interface(bind_ip, interface)
        # 最大带宽优先级：配置文件手填 > 系统网卡标称速率
        # （容器/虚拟网卡下 psutil 常读不到 speed，此时需手填 max_bandwidth_mbps）
        detected = nic_speed_mbps(self.iface) if self.iface else 0.0
        if max_bandwidth_hint and float(max_bandwidth_hint) > 0:
            self.max_bandwidth = float(max_bandwidth_hint)
        else:
            self.max_bandwidth = detected
        if not self.iface:
            logging.warning(f"网关 NicSensor 未找到网卡(bind_ip={bind_ip}, interface={interface})，NIC 指标将上报 0")

        self._nic_load = 0.0       # 0~1 网卡利用率
        self._nic_bandwidth = 0.0  # Mbps 可用带宽
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)

    def _loop(self):
        while self._running:
            load, bw = self._sample_once()
            with self._lock:
                self._nic_load = load
                self._nic_bandwidth = bw
            # 采样本身已包含一次 sample_interval 的 sleep，无需额外等待
            if self._running:
                time.sleep(0)

    def _sample_once(self) -> Tuple[float, float]:
        """读取一次网卡速率，返回 (nic_load 0~1, nic_bandwidth Mbps)"""
        if not self.iface:
            # 保持采样节奏
            time.sleep(self.sample_interval)
            return 0.0, 0.0
        try:
            first = psutil.net_io_counters(pernic=True).get(self.iface)
            if first is None:
                time.sleep(self.sample_interval)
                return 0.0, 0.0
            start = time.monotonic()
            time.sleep(self.sample_interval)
            actual_window = max(0.01, time.monotonic() - start)
            second = psutil.net_io_counters(pernic=True).get(self.iface)
            if second is None:
                return 0.0, 0.0
            sent = max(0, second.bytes_sent - first.bytes_sent)
            recv = max(0, second.bytes_recv - first.bytes_recv)
            used_mbps = (sent + recv) * 8 / 1_000_000 / actual_window
            if self.max_bandwidth > 0:
                nic_load = min(used_mbps / self.max_bandwidth, 1.0)
                nic_bandwidth = max(0.0, self.max_bandwidth - used_mbps)
            else:
                nic_load = 0.0
                nic_bandwidth = 0.0
            return nic_load, nic_bandwidth
        except Exception as e:
            logging.debug(f"NicSensor 采样异常: {e}")
            return 0.0, 0.0

    def get(self) -> Tuple[float, float]:
        """返回最新的 (nic_load 0~1, nic_bandwidth Mbps)"""
        with self._lock:
            return self._nic_load, self._nic_bandwidth
