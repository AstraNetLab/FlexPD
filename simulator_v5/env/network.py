"""链路模型：同机/跨机带宽、RTT 与 KV 传输时间。

只依赖 pools 中的池规格，不反向依赖 topology，避免循环导入。
"""
from __future__ import annotations

from .pools import (
    DECODE_POOLS,
    PREFILL_POOLS,
    QWEN25_7B_KV_BYTES_PER_TOKEN,
    base_pool_name,
)


def is_local_pair(prefill_name: str, decode_name: str) -> bool:
    """同名基础池共享机器：扩容副本（``P1_copy``）按基础池机器判定。"""
    return (
        PREFILL_POOLS[base_pool_name(prefill_name)].machine
        == DECODE_POOLS[base_pool_name(decode_name)].machine
    )


def link_bandwidth_mbps(
    prefill_name: str,
    decode_name: str,
    local_bandwidth_mbps: float,
    cross_bandwidth_mbps: float,
) -> float:
    return local_bandwidth_mbps if is_local_pair(prefill_name, decode_name) else cross_bandwidth_mbps


def link_rtt_ms(prefill_name: str, decode_name: str) -> float:
    # 同机走 PCIe（~0.05ms），跨机按主系统实测口径取 2ms（网关 /health HTTP RTT）
    return 0.05 if is_local_pair(prefill_name, decode_name) else 2.0


def transfer_time_ms(token_length: int, bandwidth_mbps: float, compress_factor: float) -> float:
    safe_bandwidth = max(0.0, float(bandwidth_mbps))
    if safe_bandwidth <= 0:
        return float("inf")
    transfer_bytes = max(0, int(token_length)) * QWEN25_7B_KV_BYTES_PER_TOKEN * compress_factor
    return (transfer_bytes * 8.0) / (safe_bandwidth * 1000.0)


def network_time_ms(
    token_length: int,
    prefill_name: str,
    decode_name: str,
    local_bandwidth_mbps: float,
    cross_bandwidth_mbps: float,
    compress_factor: float,
) -> float:
    bandwidth = link_bandwidth_mbps(prefill_name, decode_name, local_bandwidth_mbps, cross_bandwidth_mbps)
    return link_rtt_ms(prefill_name, decode_name) + transfer_time_ms(token_length, bandwidth, compress_factor)
