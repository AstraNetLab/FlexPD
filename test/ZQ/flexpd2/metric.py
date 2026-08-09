#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
系统负载监控脚本（网络 + vLLM 算力）
功能：
  1. 监控指定网卡的理论总带宽、当前吞吐量、可用带宽百分比。
  2. 监控 vLLM 服务的静息吞吐量（配置）、当前吞吐量、负载指数（当前/静息）。
输出：以固定表格格式打印，每行带有时间戳日志前缀。
所有超参数集中在脚本顶部，便于修改。
"""

import psutil
import time
import sys
import socket
import threading
import requests
from collections import deque
from prometheus_client.parser import text_string_to_metric_families
from typing import Optional, Deque, Tuple

# ========================= 用户可调超参数 =========================
# ---------- 网络监控 ----------
NETWORK_TARGET_IP = "172.18.0.170"      # 本机 IP，用于确定监控的网卡
NETWORK_SAMPLE_INTERVAL = 0.1           # 网络采样间隔（秒），越小越实时

# ---------- vLLM 负载监控 ----------
VLLM_HOST = "172.18.0.170:8001"         # vLLM 服务地址（ip:port），设为 None 则禁用
QUIESCENT_THROUGHPUT = 12749.885            # 静息吞吐量（tokens/s），用于计算负载指数
VLLM_SAMPLE_INTERVAL = 0.1              # 向 vLLM 拉取指标的间隔（秒）
VLLM_WINDOW_SIZE = 3.0                  # 吞吐量统计滑动窗口（秒），越大越平滑

# ---------- 输出 ----------
OUTPUT_INTERVAL = 5.0                   # 整体信息输出间隔（秒）
# ================================================================


# --------------------- 网络感知模块 ---------------------
def get_interface_from_ip(target_ip):
    """根据 IP 地址反查网卡名称"""
    interfaces = psutil.net_if_addrs()
    for iface_name, addrs in interfaces.items():
        for addr in addrs:
            if addr.family == socket.AF_INET and addr.address == target_ip:
                return iface_name
    return None


def _calc_mbps(byte_delta, interval):
    """字节增量 → Mbps"""
    return (byte_delta * 8) / (1000000 * interval)


def get_max_bandwidth():
    """获取所有网卡的理论最大带宽（Mbps）"""
    stats = psutil.net_if_stats()
    max_bw = {}
    for name, info in stats.items():
        if info.isup and info.speed > 0:
            max_bw[name] = info.speed
    return max_bw


def get_interface_metrics(ip_address, interval=0.05):
    """
    单次采样指定 IP 对应网卡的带宽指标。
    返回字典：interface, max_mbps, total_mbps, available_mbps, usage_percent
    """
    iface = get_interface_from_ip(ip_address)
    if not iface:
        return None

    per_nic = psutil.net_io_counters(pernic=True)
    if iface not in per_nic:
        return None

    max_bw_dict = get_max_bandwidth()
    max_bw = max_bw_dict.get(iface, 0)

    old = per_nic[iface]
    time.sleep(interval)
    new = psutil.net_io_counters(pernic=True)[iface]

    sent = new.bytes_sent - old.bytes_sent
    recv = new.bytes_recv - old.bytes_recv
    tx = _calc_mbps(sent, interval)
    rx = _calc_mbps(recv, interval)
    total = tx + rx

    available = max(0, max_bw - total)
    usage = (total / max_bw * 100) if max_bw > 0 else 0.0

    return {
        "interface": iface,
        "max_mbps": round(max_bw, 2),
        "total_mbps": round(total, 2),
        "available_mbps": round(available, 2),
        "usage_percent": round(usage, 2),
    }


# --------------------- vLLM 负载监控模块 ---------------------
def fetch_prometheus_metrics(host):
    """拉取 vLLM /metrics 并解析为字典，异常直接抛出（不隐藏）"""
    url = f"http://{host}/metrics"
    resp = requests.get(url, timeout=2)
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
    """后台线程持续采样 vLLM 吞吐量，返回窗口内的平均 token/s"""

    def __init__(self, host: str, interval: float = 0.1, window_size: float = 3.0):
        self.host = host
        self.interval = interval
        self.window_size = window_size
        self._history: Deque[Tuple[float, float, float]] = deque()  # (time, prompt, gen)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _get_token_counts(self, metrics):
        """从指标中提取累积 prompt 和 generation token 数（修正键名）"""
        p_data = metrics.get('vllm:prompt_tokens', {}).get('samples', [])
        g_data = metrics.get('vllm:generation_tokens', {}).get('samples', [])
        p_val = p_data[0]['value'] if p_data else 0.0
        g_val = g_data[0]['value'] if g_data else 0.0
        return p_val, g_val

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
        while self._running:
            try:
                metrics = fetch_prometheus_metrics(self.host)
            except Exception as e:
                # 不静默，但避免刷屏，可打印一次（这里直接忽略，继续采样）
                time.sleep(self.interval)
                continue
            if metrics:
                p_val, g_val = self._get_token_counts(metrics)
                curr = time.time()
                with self._lock:
                    self._history.append((curr, p_val, g_val))
                    # 清理过期数据
                    threshold = curr - self.window_size
                    while self._history and self._history[0][0] < threshold:
                        self._history.popleft()
            time.sleep(self.interval)

    def get_throughput(self) -> Tuple[float, float]:
        """返回窗口内平均吞吐量 (prompt_tokens/s, generation_tokens/s)"""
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


# --------------------- 格式化输出 ---------------------
def log_msg(level, content):
    """生成带时间戳的日志前缀"""
    now = time.time()
    ts = time.strftime("%H:%M:%S", time.localtime(now)) + f".{int((now % 1) * 1000):03d}"
    return f"[{ts}] [{level}] - {content}"


def print_report(net_data, load_data):
    """
    以固定表格格式输出网络和负载信息。
    所有文本固定，仅替换数值，确保对齐。
    """
    lines = []

    # 分隔线
    lines.append("=" * 60)
    # 表头（固定）
    lines.append("| 类别        | 指标                     | 值               |")
    lines.append("-" * 60)

    # 网络部分（文本固定）
    if net_data:
        lines.append(f"| 网络        | 网卡                     | {net_data['interface']:<16} |")
        lines.append(f"|             | 理论总带宽 (Mbps)        | {net_data['max_mbps']:>16.2f} |")
        lines.append(f"|             | 当前吞吐量 (Mbps)        | {net_data['total_mbps']:>16.2f} |")
        # 可用带宽百分比 = 100 - 使用率
        avail_pct = 100 - net_data['usage_percent']
        lines.append(f"|             | 可用带宽百分比 (%)       | {avail_pct:>16.2f} |")
    else:
        lines.append("| 网络        | 状态                     | 获取失败            |")

    lines.append("-" * 60)

    # 负载部分
    if load_data:
        lines.append(f"| 算力负载    | 基线吞吐量 (tokens/s)    | {load_data['quiescent']:>16.2f} |")
        lines.append(f"|             | 当前吞吐量 (tokens/s)    | {load_data['current']:>16.2f} |")
        lines.append(f"|             | 负载指数                 | {load_data['load_index']:>16.4f} |")
    else:
        lines.append("| 算力负载    | 状态                     | 未启用或获取失败    |")

    lines.append("=" * 60)

    # 打印每一行，加上时间戳和INFO级别
    for line in lines:
        print(log_msg("INFO", line))


# --------------------- 主循环 ---------------------
def main():
    # 初始化网络（无状态）
    print(log_msg("INFO", f"网络监控目标 IP：{NETWORK_TARGET_IP}，采样间隔：{NETWORK_SAMPLE_INTERVAL}s"))

    # 初始化负载监控（如果启用）
    monitor = None
    if VLLM_HOST:
        monitor = ThroughputMonitor(VLLM_HOST, interval=VLLM_SAMPLE_INTERVAL, window_size=VLLM_WINDOW_SIZE)
        monitor.start()
        print(log_msg("INFO", f"vLLM 负载监控已启动，目标：{VLLM_HOST}，窗口：{VLLM_WINDOW_SIZE}s"))
    else:
        print(log_msg("INFO", "vLLM 负载监控已禁用（VLLM_HOST 为空）"))

    print(log_msg("INFO", f"输出间隔：{OUTPUT_INTERVAL}s，按 Ctrl+C 停止"))
    print()

    try:
        while True:
            # 1. 获取网络数据
            net_data = get_interface_metrics(NETWORK_TARGET_IP, interval=NETWORK_SAMPLE_INTERVAL)

            # 2. 获取负载数据
            load_data = None
            if monitor:
                p_tps, g_tps = monitor.get_throughput()
                current_tps = p_tps + g_tps
                if QUIESCENT_THROUGHPUT > 0:
                    load_idx = current_tps / QUIESCENT_THROUGHPUT
                else:
                    load_idx = 0.0
                load_data = {
                    "quiescent": QUIESCENT_THROUGHPUT,
                    "current": current_tps,
                    "load_index": load_idx,
                }

            # 3. 输出报告
            print_report(net_data, load_data)

            # 4. 等待下一次输出
            time.sleep(OUTPUT_INTERVAL)

    except KeyboardInterrupt:
        print("\n" + log_msg("INFO", "用户中断，正在停止..."))
    finally:
        if monitor:
            monitor.stop()
            print(log_msg("INFO", "负载监控已停止"))


if __name__ == "__main__":
    main()
