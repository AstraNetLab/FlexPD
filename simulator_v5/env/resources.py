"""机器级网络资源模型：网卡 processor-sharing / work-conserving 调度计算。

只做纯数学推进，不持有事件堆；仿真器负责把完成时刻写成事件。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def ps_tick(flows: Optional[Dict], last_t: Optional[float], now_ms: float, cap: float) -> float:
    """把 processor-sharing 资源从上次结算推进到 now，按并发流数均分带宽。

    返回新的结算时刻；``flows`` 为空或时间未前进时保持原时刻语义。
    """
    if not flows:
        return now_ms
    if last_t is None:
        return now_ms
    dt = now_ms - last_t
    if dt <= 0:
        return last_t
    share = dt * cap / len(flows)
    for flow in flows.values():
        flow["remaining"] = max(0.0, flow["remaining"] - share)
    return now_ms


def ps_finish_times(flows: Dict, now_ms: float, cap: float) -> List[Tuple[str, float]]:
    """按 processor sharing 解析式计算各活跃传输的完成时刻（并写回 flow["finish"]）。"""
    if not flows:
        return []
    items = sorted(flows.items(), key=lambda kv: kv[1]["remaining"])
    n = len(items)
    t = now_ms
    prev = 0.0
    finishes: List[Tuple[str, float]] = []
    for idx, (rid, flow) in enumerate(items):
        t += max(0.0, flow["remaining"] - prev) * (n - idx) / cap
        prev = flow["remaining"]
        flow["finish"] = t
        finishes.append((rid, t))
    return finishes


def wc_finish(flows: List[dict], cap: float, start_ms: float, bytes_: float) -> float:
    """work-conserving：按当前在途传输数均分带宽，逐段推进求新传输完成时刻。

    只用于计算新传输的完成时间，不改动其他传输已排定的事件，避免事件重排风暴。
    """
    active = [f for f in flows if f["end"] > start_ms]
    t = start_ms
    remaining = float(bytes_)
    while True:
        share = cap / (len(active) + 1)
        if not active:
            return t + remaining / max(share, 1e-9)
        nxt = min(f["end"] for f in active)
        dt = max(0.0, nxt - t)
        need = remaining / share
        if need <= dt:
            return t + need
        remaining -= share * dt
        t = nxt
        active = [f for f in active if f["end"] > t]
        if remaining <= 1e-9:
            return t
