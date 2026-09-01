#!/usr/bin/env python3
"""
vLLM 资源感知与绘图工具（独立版）

本脚本通过 Prometheus 获取 vLLM 指标，结合本地网卡统计，输出 CSV 数据及可视化图表。
所有可调参数均以全局变量形式定义在文件顶部，无需命令行传参。
"""

import csv
import math
import socket
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import psutil
import matplotlib.pyplot as plt

# ==================== 全局配置参数（可直接修改） ====================
VLLM_HOST = "172.18.0.170"          # vLLM Prometheus 服务地址
VLLM_PORT = 9022                    # vLLM Prometheus 服务端口

BIND_IP = "172.18.0.170"            # 指定本地 IP 用于自动选择网卡
INTERFACE = "eno5"                  # 直接指定网卡名称，优先级高于 BIND_IP

DURATION = 600.0                    # 总观测时长（秒）
INTERVAL = 0.1                      # 数据记录/打印间隔（秒）
METRIC_INTERVAL = 0.1               # Prometheus 拉取间隔（秒）
THROUGHPUT_WINDOW = 2.0             # 吞吐量计算的滑动窗口大小（秒）
NETWORK_WINDOW = 0.05               # 网卡速率采样窗口（秒）

MAX_PROMPT_THROUGHPUT = 10000       # 用于归一化 Prompt 负载的参考吞吐量（0 表示禁用）
MAX_DECODE_REQ_NUM = 128            # 用于归一化请求负载的最大并发请求数

OUTPUT_DIR = "results"              # 输出目录（CSV 和 PNG 存放位置）
# ================================================================


@dataclass
class Sample:
    """单个采样点的所有指标"""
    elapsed_s: float                # 已运行秒数
    timestamp: float                # 绝对时间戳

    prompt_tps: float               # Prompt token 吞吐量（滑动窗口平均）
    generation_tps: float           # Generation token 吞吐量
    total_tps: float                # 总吞吐量

    prompt_load: float              # 归一化 Prompt 负载（基于 MAX_PROMPT_THROUGHPUT）
    running_reqs: int               # 当前正在运行的请求数
    waiting_reqs: int               # 等待队列中的请求数
    effective_reqs: int             # running + waiting
    request_load: float             # 归一化请求负载（基于 MAX_DECODE_REQ_NUM）

    kv_cache_usage_percent: float   # KV Cache 使用百分比（来自 vLLM）

    # 网卡相关
    nic_tx_mbps: float              # 发送速率 (Mbps)
    nic_rx_mbps: float              # 接收速率 (Mbps)
    nic_used_mbps: float            # 总使用带宽 (TX+RX)
    nic_available_mbps: float       # 剩余可用带宽
    nic_usage_percent: float        # 带宽使用率 (%)


def fetch_prometheus_text(url: str, timeout: float = 2.0) -> str:
    """从 vLLM 的 /metrics 端点获取原始文本"""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_prometheus(text: str) -> Dict[str, float]:
    """解析 Prometheus 文本格式，返回指标名->数值的字典"""
    values: Dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 提取指标名（遇到 {、空格、制表符即结束）
        name_end = len(line)
        for marker in ("{", " ", "\t"):
            pos = line.find(marker)
            if pos >= 0:
                name_end = min(name_end, pos)
        name = line[:name_end]
        # 提取数值（最后一个空白分隔的字段）
        remainder = line[name_end:]
        value_text = remainder.rsplit(None, 1)[-1] if remainder.strip() else ""
        try:
            values.setdefault(name, float(value_text))
        except ValueError:
            continue
    return values


def metric_value(metrics: Dict[str, float], names: Iterable[str], default: float = 0.0) -> float:
    """从 metrics 字典中按名称列表依次取值，返回第一个有效值"""
    for name in names:
        if name in metrics and math.isfinite(metrics[name]):
            return metrics[name]
    return default


def counter(metrics: Dict[str, float], names: Iterable[str]) -> float:
    """同 metric_value，简写"""
    return metric_value(metrics, names, 0.0)


def select_interface(bind_ip: Optional[str], interface: Optional[str]) -> Optional[str]:
    """根据 IP 或名称选择网卡，若未指定则自动选择第一块非回环 UP 网卡"""
    if interface:
        return interface
    if bind_ip:
        for name, addrs in psutil.net_if_addrs().items():
            for addr in addrs:
                if addr.family == socket.AF_INET and addr.address == bind_ip:
                    return name
    # 自动选择
    for name, stats in psutil.net_if_stats().items():
        if stats.isup and name.lower() not in {"lo", "loopback"}:
            return name
    return None


def nic_speed_mbps(interface: Optional[str]) -> float:
    """获取网卡标称速率（Mbps）"""
    if not interface:
        return 0.0
    stats = psutil.net_if_stats().get(interface)
    return float(stats.speed) if stats and stats.isup and stats.speed > 0 else 0.0


def read_nic(interface: Optional[str], window_s: float) -> Tuple[float, float, float, float, float]:
    """
    读取网卡当前速率
    返回: (tx_mbps, rx_mbps, used_mbps, available_mbps, usage_percent)
    """
    if not interface:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    first = psutil.net_io_counters(pernic=True).get(interface)
    if first is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    start = time.monotonic()
    time.sleep(max(0.01, window_s))
    actual_window = max(0.01, time.monotonic() - start)

    second = psutil.net_io_counters(pernic=True).get(interface)
    if second is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    tx = max(0, second.bytes_sent - first.bytes_sent) * 8 / 1_000_000 / actual_window
    rx = max(0, second.bytes_recv - first.bytes_recv) * 8 / 1_000_000 / actual_window
    used = tx + rx
    max_speed = nic_speed_mbps(interface)
    available = max(0.0, max_speed - used) if max_speed > 0 else 0.0
    usage = used / max_speed * 100.0 if max_speed > 0 else 0.0
    return tx, rx, used, available, usage


def run() -> Tuple[List[Sample], str]:
    """
    主采集循环，返回样本列表及使用的网卡名称
    """
    if DURATION <= 0 or INTERVAL <= 0 or METRIC_INTERVAL <= 0:
        raise ValueError("duration, interval and metric-interval must be positive")

    interface = select_interface(BIND_IP, INTERFACE)
    metrics_url = f"http://{VLLM_HOST}:{VLLM_PORT}/metrics"

    # 存储 (时间, prompt累计, generation累计) 用于滑动窗口吞吐量计算
    history: Deque[Tuple[float, float, float]] = deque()
    samples: List[Sample] = []

    started = time.monotonic()
    next_report = started
    next_metric = started
    last_metric_at = started
    last_metrics: Dict[str, float] = {}

    print(f"监控地址: {metrics_url}")
    print(f"网卡: {interface or '未找到'}")
    print(f"总时长: {DURATION:.1f}s, 记录间隔: {INTERVAL:.1f}s")

    while True:
        now = time.monotonic()
        elapsed = now - started
        if elapsed >= DURATION:
            break

        # 按 METRIC_INTERVAL 拉取最新指标
        if now >= next_metric:
            try:
                raw = fetch_prometheus_text(metrics_url)
                last_metrics = parse_prometheus(raw)
                last_metric_at = time.monotonic()

                prompt_total = counter(last_metrics, ("vllm:prompt_tokens_total", "vllm:prompt_tokens"))
                generation_total = counter(last_metrics, ("vllm:generation_tokens_total", "vllm:generation_tokens"))
                history.append((last_metric_at, prompt_total, generation_total))
            except Exception as exc:
                print(f"Prometheus 拉取失败: {exc}")
            next_metric += METRIC_INTERVAL

        # 按 INTERVAL 记录样本
        if now < next_report:
            time.sleep(min(next_report - now, METRIC_INTERVAL, 0.05))
            continue

        # 计算吞吐量（滑动窗口）
        prompt_total = history[-1][1] if history else 0.0
        generation_total = history[-1][2] if history else 0.0

        threshold = last_metric_at - THROUGHPUT_WINDOW
        while history and history[0][0] < threshold:
            history.popleft()

        if len(history) >= 2:
            first_time, first_prompt, first_gen = history[0]
            last_time, last_prompt, last_gen = history[-1]
            delta = max(1e-9, last_time - first_time)
            prompt_tps = max(0.0, (last_prompt - first_prompt) / delta)
            generation_tps = max(0.0, (last_gen - first_gen) / delta)
        else:
            prompt_tps = generation_tps = 0.0

        # 请求数
        running = int(counter(last_metrics, ("vllm:num_requests_running",)))
        waiting = int(counter(last_metrics, ("vllm:num_requests_waiting",)))
        effective = max(0, running) + max(0, waiting)
        request_load = min(1.0, effective / max(1, MAX_DECODE_REQ_NUM))

        # KV Cache 使用率
        cache = counter(last_metrics, ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"))
        cache_percent = cache * 100.0 if cache <= 1.0 else cache

        # 网卡
        tx, rx, used, available, usage = read_nic(interface, NETWORK_WINDOW)

        sample = Sample(
            elapsed_s=elapsed,
            timestamp=time.time(),
            prompt_tps=prompt_tps,
            generation_tps=generation_tps,
            total_tps=prompt_tps + generation_tps,
            prompt_load=(
                min(1.0, prompt_tps / MAX_PROMPT_THROUGHPUT)
                if MAX_PROMPT_THROUGHPUT > 0 else 0.0
            ),
            running_reqs=running,
            waiting_reqs=waiting,
            effective_reqs=effective,
            request_load=request_load,
            kv_cache_usage_percent=cache_percent,
            nic_tx_mbps=tx,
            nic_rx_mbps=rx,
            nic_used_mbps=used,
            nic_available_mbps=available,
            nic_usage_percent=usage,
        )
        samples.append(sample)

        print(
            f"t={elapsed:6.1f}s  prompt={prompt_tps:8.1f}  gen={generation_tps:8.1f}  "
            f"running={running:3d}  waiting={waiting:3d}  req_load={request_load:5.2f}  "
            f"net={used:8.1f}Mbps"
        )

        next_report += INTERVAL

    return samples, interface or "unavailable"


def write_csv(samples: List[Sample], output_dir: Path) -> Path:
    """将样本数据写入 CSV 文件"""
    path = output_dir / "vllm_perception.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(samples[0]).keys()) if samples else list(Sample.__annotations__.keys()))
        writer.writeheader()
        writer.writerows(asdict(s) for s in samples)
    return path


def plot_samples(samples: List[Sample], output_dir: Path, interface: str) -> List[Path]:
    """
    为每个指标单独生成一个 PNG 图，全部保存在 output_dir/plots/ 下。
    每个图只包含一条曲线，自动调整 Y 轴范围。
    返回生成的文件路径列表。
    """
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 定义需要绘制的字段（排除 elapsed_s 和 timestamp）
    # 字段名 -> (显示名称, y轴标签)
    field_map = {
        "prompt_tps": ("Prompt Throughput", "Tokens/s"),
        "generation_tps": ("Generation Throughput", "Tokens/s"),
        "total_tps": ("Total Throughput", "Tokens/s"),
        "prompt_load": ("Prompt Load (normalized)", "Load (0-1)"),
        "running_reqs": ("Running Requests", "Requests"),
        "waiting_reqs": ("Waiting Requests", "Requests"),
        "effective_reqs": ("Effective Requests (running+waiting)", "Requests"),
        "request_load": ("Normalized Request Load", "Load (0-1)"),
        "kv_cache_usage_percent": ("KV Cache Usage", "Percent (%)"),
        "nic_tx_mbps": ("NIC TX Rate", "Mbps"),
        "nic_rx_mbps": ("NIC RX Rate", "Mbps"),
        "nic_used_mbps": ("NIC Total Used Bandwidth", "Mbps"),
        "nic_available_mbps": ("NIC Available Bandwidth", "Mbps"),
        "nic_usage_percent": ("NIC Usage", "Percent (%)"),
    }

    times = [s.elapsed_s for s in samples]
    generated_files = []

    for field, (title, ylabel) in field_map.items():
        values = [getattr(s, field) for s in samples]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(times, values, linewidth=1.5)
        ax.set_xlabel("Elapsed time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} | NIC: {interface}")
        ax.grid(True, alpha=0.3)
        # 自适应 y 轴范围（添加一点边距）
        ax.relim()
        ax.autoscale_view()
        # 若数据全为常数0，则y范围设为[-0.1, 0.1]避免显示异常
        ymin, ymax = ax.get_ylim()
        if ymin == ymax:
            ax.set_ylim(ymin - 0.1, ymax + 0.1)

        fig.tight_layout()
        file_path = plots_dir / f"{field}.png"
        fig.savefig(file_path, dpi=120)
        plt.close(fig)
        generated_files.append(file_path)

    return generated_files


def main() -> None:
    """主入口"""
    output_dir = Path(OUTPUT_DIR).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples, interface = run()

    csv_path = write_csv(samples, output_dir)
    plot_paths = plot_samples(samples, output_dir, interface)

    print(f"采样点数: {len(samples)}")
    print(f"CSV 文件: {csv_path}")
    print(f"已生成 {len(plot_paths)} 个独立图表，保存在: {output_dir / 'plots'}/")


if __name__ == "__main__":
    main()