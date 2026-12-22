# common/utils/pcie_sensor.py
"""
网关侧 PCIe 链路指标感知（与 NicSensor 同级）。

通过 NVML 实时读取 GPU 的 PCIe 收发吞吐，计算剩余可用带宽。
用于同机 P-D 池对的 KV 传输带宽估计（同机走 PCIe/NVLink，不走网卡）。

语义与 NicSensor 对齐：
- max_bandwidth：PCIe 链路标称带宽（Mbps），优先用配置 hint，否则用 NVML 探测
- pcie_available_mbps：剩余可用带宽 = max_bandwidth - used，used = max(tx, rx)
- pcie_rtt_ms：同机 PCIe 往返时延（经验值，可配置覆盖）

注意 NVML 单位：nvmlDeviceGetPcieSpeed 返回的是 MB/s（MegaBytes/s），
需 ×8 转换为 Mbps。PDSchedule 旧实现直接当 Mbps 用会有 8 倍偏差，此处已修正。
"""
import time
import threading
import logging
from typing import Optional, Tuple

try:
    import pynvml
except Exception:  # pragma: no cover - 无 NVML 环境
    pynvml = None


DEFAULT_PCIE_RTT_MS = 0.05
DEFAULT_PCIE_BANDWIDTH_MBPS = 64000.0  # PCIe 4.0 x16 量级（Mbps），兜底用


class PcieSensor:
    """网关侧 PCIe 指标感知器：后台线程持续采样，get() 读取最新结果"""

    def __init__(self, gpu_index: int = 0, sample_interval: float = 0.05,
                 max_bandwidth_hint: Optional[float] = None,
                 rtt_ms: float = DEFAULT_PCIE_RTT_MS):
        self.gpu_index = int(gpu_index)
        self.sample_interval = max(0.01, sample_interval)
        self.rtt_ms = float(rtt_ms)

        self._nvml = None
        self._handle = None
        self._max_bandwidth = 0.0

        # 最大带宽优先级：配置 hint > NVML 探测 > 默认兜底
        if max_bandwidth_hint and float(max_bandwidth_hint) > 0:
            self._max_bandwidth = float(max_bandwidth_hint)
        else:
            self._max_bandwidth = self._detect_max_bandwidth()
            if self._max_bandwidth <= 0:
                self._max_bandwidth = DEFAULT_PCIE_BANDWIDTH_MBPS
                logging.info(
                    f"PcieSensor 未探测到 PCIe 最大带宽，使用默认值 {self._max_bandwidth} Mbps"
                )

        self._available = self._max_bandwidth  # 初始认为空闲
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        if not self._nvml or not self._handle:
            logging.warning(
                f"PcieSensor pynvml 不可用 (gpu_index={self.gpu_index})，"
                f"PCIe 可用带宽将恒为 {self._max_bandwidth} Mbps（静态兜底）"
            )

    # ------------------------------------------------------------------ NVML
    def _detect_max_bandwidth(self) -> float:
        """探测 PCIe 链路标称带宽（Mbps）。失败返回 0。"""
        if pynvml is None:
            return 0.0
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
            self._handle = handle
            # NVML PcieSpeed 单位是 MB/s，×8 转 Mbps
            try:
                speed_mbs = float(pynvml.nvmlDeviceGetPcieSpeed(handle))
            except Exception:
                speed_mbs = 0.0
            if speed_mbs <= 0:
                try:
                    speed_mbs = float(pynvml.nvmlDeviceGetPcieLinkMaxSpeed(handle))
                except Exception:
                    speed_mbs = 0.0
            return speed_mbs * 8.0 if speed_mbs > 0 else 0.0
        except Exception as e:
            logging.debug(f"PcieSensor NVML 探测失败: {e}")
            return 0.0

    def start(self):
        if self._running or not self._nvml:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)
        if self._nvml:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def _loop(self):
        while self._running:
            avail = self._sample_once()
            with self._lock:
                self._available = avail
            if self._running:
                time.sleep(0)

    def _sample_once(self) -> float:
        """读取一次 PCIe 吞吐，返回剩余可用带宽（Mbps）"""
        if not self._nvml or not self._handle:
            time.sleep(self.sample_interval)
            return self._max_bandwidth
        try:
            tx_kbps = float(
                self._nvml.nvmlDeviceGetPcieThroughput(
                    self._handle, self._nvml.NVML_PCIE_UTIL_TX_BYTES
                )
            )
            rx_kbps = float(
                self._nvml.nvmlDeviceGetPcieThroughput(
                    self._handle, self._nvml.NVML_PCIE_UTIL_RX_BYTES
                )
            )
            tx_mbps = tx_kbps * 8 / 1000.0
            rx_mbps = rx_kbps * 8 / 1000.0
            used = max(tx_mbps, rx_mbps)
            available = max(0.0, self._max_bandwidth - used)
            return available
        except Exception as e:
            logging.debug(f"PcieSensor 采样异常: {e}")
            time.sleep(self.sample_interval)
            return self._max_bandwidth

    def get(self) -> Tuple[float, float, float]:
        """返回 (pcie_available_mbps, pcie_rtt_ms, pcie_max_mbps)"""
        with self._lock:
            return self._available, self.rtt_ms, self._max_bandwidth
