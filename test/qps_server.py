#!/usr/bin/env python3
"""
QPS 验证服务端（增强版）
- 控制台打印频率：STATS_INTERVAL
- 图片生成频率：PLOT_WINDOW（每过 PLOT_WINDOW 秒生成一张新图，展示过去 PLOT_WINDOW 秒的数据）
- 接收 QPS 与转发 QPS 分别统计
- 图片标签均为英文
用法：
    python3 qps_server_enhanced.py [--host HOST] [--port PORT]
"""

import asyncio
import json
import time
import argparse
import random
import os
from datetime import datetime
from collections import deque
from typing import Deque

from aiohttp import web, ClientTimeout
import aiohttp

# ==================== 宏配置（直接修改此处） ====================
STATS_INTERVAL = 10          # 控制台打印统计信息的间隔（秒）
PLOT_WINDOW = 60             # 绘图时间窗口（秒），同时也是图片生成间隔
OUTPUT_DIR = "./qps_plots"   # 图片保存目录
FORWARD_DELAY_MIN = 0.01     # 模拟转发最小延迟（秒）
FORWARD_DELAY_MAX = 0.05     # 模拟转发最大延迟（秒）
WINDOW_SIZE = 10             # QPS 统计滑动窗口（秒），用于计算当前瞬时 QPS
SIMULATED_DECODE_IP = "127.0.0.1"
SIMULATED_DECODE_PORT = 50053  # 模拟 decode 服务端口

# ============================================================

# 全局统计
recv_timestamps: Deque[float] = deque()   # 接收请求时间戳
fwd_timestamps: Deque[float] = deque()    # 转发请求时间戳
total_recv = 0
total_fwd = 0
start_time = time.time()
lock = asyncio.Lock()

# 图片生成相关
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️ matplotlib 未安装，将不会生成图片。请安装: pip install matplotlib")

# ---------- 路由处理器 ----------
async def route_handler(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except:
        pass
    response = {
        "target_prefill_ip": request.host,
        "target_prefill_port": request.port or 50052,
        "target_decode_ip": SIMULATED_DECODE_IP,
        "target_decode_port": SIMULATED_DECODE_PORT,
        "task_id": random.randint(1, 1000000),
        "status": "success"
    }
    return web.json_response(response)

async def chat_completions_handler(request: web.Request) -> web.StreamResponse:
    await record_recv()
    asyncio.create_task(simulate_forward())

    try:
        data = await request.json()
        stream = data.get("stream", True)
        max_tokens = data.get("max_tokens", 50)
    except:
        stream = True
        max_tokens = 50

    if not stream:
        content = "Simulated non-stream response. " * (max_tokens // 5 + 1)
        content = content[:max_tokens * 4]
        response = {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"total_tokens": max_tokens}
        }
        return web.json_response(response)

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )
    await resp.prepare(request)

    token_count = 0
    total_tokens = max(1, int(max_tokens * 0.8))
    while token_count < total_tokens:
        chunk = {
            "choices": [
                {
                    "delta": {"content": f" token{token_count} "},
                    "index": 0,
                    "finish_reason": None if token_count < total_tokens - 1 else "stop"
                }
            ]
        }
        await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        token_count += 1
        await asyncio.sleep(0.01)

    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp

async def completions_handler(request: web.Request) -> web.Response:
    await record_recv()
    asyncio.create_task(simulate_forward())

    try:
        data = await request.json()
        max_tokens = data.get("max_tokens", 50)
    except:
        max_tokens = 50

    content = "Simulated completion. " * (max_tokens // 5 + 1)
    content = content[:max_tokens * 4]
    response = {
        "choices": [{"index": 0, "text": content, "finish_reason": "length"}],
        "usage": {"total_tokens": max_tokens}
    }
    await asyncio.sleep(0.001)
    return web.json_response(response)

# ---------- 统计记录 ----------
async def record_recv():
    global total_recv
    now = time.time()
    async with lock:
        recv_timestamps.append(now)
        total_recv += 1
        cutoff = now - WINDOW_SIZE
        while recv_timestamps and recv_timestamps[0] < cutoff:
            recv_timestamps.popleft()

async def simulate_forward():
    delay = random.uniform(FORWARD_DELAY_MIN, FORWARD_DELAY_MAX)
    await asyncio.sleep(delay)
    now = time.time()
    async with lock:
        fwd_timestamps.append(now)
        global total_fwd
        total_fwd += 1
        cutoff = now - WINDOW_SIZE
        while fwd_timestamps and fwd_timestamps[0] < cutoff:
            fwd_timestamps.popleft()

# ---------- QPS 计算 ----------
def get_current_qps(ts_deque: Deque[float]) -> float:
    now = time.time()
    cutoff = now - WINDOW_SIZE
    # 返回窗口内数量/窗口大小
    return len(ts_deque) / WINDOW_SIZE if WINDOW_SIZE > 0 else 0.0

def get_avg_qps(total: int) -> float:
    elapsed = time.time() - start_time
    return total / elapsed if elapsed > 0 else 0.0

# ---------- 控制台打印循环（按 STATS_INTERVAL） ----------
async def console_print_loop():
    """按 STATS_INTERVAL 打印统计信息"""
    while True:
        await asyncio.sleep(STATS_INTERVAL)
        async with lock:
            recv_qps = get_current_qps(recv_timestamps)
            fwd_qps = get_current_qps(fwd_timestamps)
            avg_recv = get_avg_qps(total_recv)
            avg_fwd = get_avg_qps(total_fwd)
            total_recv_copy = total_recv
            total_fwd_copy = total_fwd

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"[{timestamp_str}] Recv: total={total_recv_copy:6d}, avg={avg_recv:6.2f}, curr={recv_qps:6.2f} | "
              f"Fwd: total={total_fwd_copy:6d}, avg={avg_fwd:6.2f}, curr={fwd_qps:6.2f}")

# ---------- 图片生成循环（按 PLOT_WINDOW） ----------
async def plot_loop():
    """每过 PLOT_WINDOW 秒生成一张 QPS 曲线图，展示过去 PLOT_WINDOW 秒的数据"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    while True:
        await asyncio.sleep(PLOT_WINDOW)
        if not HAS_MATPLOTLIB:
            continue
        await generate_plot()

async def generate_plot():
    """生成 QPS 曲线图（最近 PLOT_WINDOW 秒）"""
    async with lock:
        now = time.time()
        cutoff = now - PLOT_WINDOW
        recv_ts = [t for t in recv_timestamps if t >= cutoff]
        fwd_ts = [t for t in fwd_timestamps if t >= cutoff]

        if not recv_ts and not fwd_ts:
            return

        # 按 1 秒间隔采样，计算每秒请求数
        start = cutoff
        end = now
        step = 1.0
        times = []
        recv_qps_list = []
        fwd_qps_list = []

        t = start
        while t <= end:
            times.append(t - start)
            recv_count = sum(1 for ts in recv_ts if t <= ts < t + step)
            fwd_count = sum(1 for ts in fwd_ts if t <= ts < t + step)
            recv_qps_list.append(recv_count / step)
            fwd_qps_list.append(fwd_count / step)
            t += step

        if not times:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(times, recv_qps_list, label='Receive QPS', color='blue', linewidth=2)
        ax.plot(times, fwd_qps_list, label='Forward QPS', color='orange', linewidth=2, linestyle='--')
        ax.set_xlabel('Time (seconds ago)', fontsize=12)
        ax.set_ylabel('Requests per second (QPS)', fontsize=12)
        ax.set_title(f'QPS over last {PLOT_WINDOW} seconds', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(0, PLOT_WINDOW)
        ax.set_ylim(bottom=0)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"qps_{timestamp_str}.png"
        filepath = os.path.join(OUTPUT_DIR, fname)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ 图片已保存: {filepath}")

# ---------- 创建应用 ----------
def create_app():
    app = web.Application()
    app.router.add_post("/v1/route", route_handler)
    app.router.add_post("/v1/chat/completions", chat_completions_handler)
    app.router.add_post("/v1/completions", completions_handler)
    app.router.add_get("/health", lambda r: web.Response(text="OK"))
    return app

# ---------- 启动 ----------
async def main():
    parser = argparse.ArgumentParser(description="QPS验证服务端（增强版）")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=50052, help="监听端口")
    args = parser.parse_args()

    app = create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=args.host, port=args.port)

    print(f"QPS验证服务启动在 {args.host}:{args.port}")
    print(f"统计窗口(WINDOW_SIZE): {WINDOW_SIZE}s")
    print(f"控制台打印间隔(STATS_INTERVAL): {STATS_INTERVAL}s")
    print(f"绘图窗口与间隔(PLOT_WINDOW): {PLOT_WINDOW}s")
    print(f"图片输出目录: {OUTPUT_DIR}")
    print("等待客户端请求...")

    # 分别启动两个循环
    asyncio.create_task(console_print_loop())
    asyncio.create_task(plot_loop())

    await site.start()
    await asyncio.Event().wait()

if __name__ == "__main__":
    asyncio.run(main())