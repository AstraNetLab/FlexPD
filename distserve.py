"""
distserve.py —— 独立的 DistServe 风格统一调度入口（单脚本）。
================================================================

设计目标：
  不依赖控制器 / Prefill 网关 / Decode 网关这套“两级调度”体系，而是在一个进程里
  统一管理所有 prefill 与 decode 实例：
    1. 接收用户的 OpenAI 风格请求（/v1/chat/completions 或 /v1/completions）。
    2. Prefill：对实例做 JSQ（只看在途 prompt token 数，不看基准值/能力值），
       选 token 队列最小的实例，发送预填充请求并取回 kv_transfer_params。
    3. Decode ：选 generation throughput (gen_tps) 最低（最空闲）的实例，
       转发正式生成请求并把流式响应原样返回给用户。

为什么单独成脚本：
  DistServe 语义上是“统一管理所有实例”，不存在控制器选池 + 网关选实例的分层，
  因此不能挂靠在现有两级调度系统上；这里直接面向 vLLM 实例做 P/D 协同。

转发细节：
  - 复用 common/utils/forward.py 的 forward_request，与主系统网关的流式/错误处理一致。
  - Prefill 请求强制 max_tokens=1、stream=False，并带上 kv_transfer_params 骨架，
    由 FlexPD 的 prefill vLLM 在响应里回填真实 KV 句柄。
  - Decode 请求把 prefill 响应里的 kv_transfer_params 透传给 decode vLLM，
    由 decode 实例拉取 KV 后继续生成；本脚本不介入 KV 数据面。
  - 实例的 gen_tps 由本脚本自己轮询每个 decode 实例的 /metrics 计算，
    不依赖网关心跳或实例 agent；prefill /metrics 仅用于存活探测。

运行：
  python distserve.py                       # 用下方全局配置
  python distserve.py --host 0.0.0.0 --port 8088
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import aiohttp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

# 确保以 `python distserve.py` 运行时也能 import common.* （common/utils/forward 等共用工具）
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.utils.forward import forward_request  # noqa: E402  与主系统网关一致的转发行为


# =====================================================================
#                          全局配置区
#  下方实例地址需与 config/run/instance*.yaml 的 vllm_ip / vllm_port 保持一致。
#  每台 vLLM 实例由 (ip, port, 名称) 描述；名称仅用于日志 / status 展示。
# =====================================================================

# 本脚本对外监听地址（用户请求打到这里）
SERVER_HOST = os.environ.get("SERVE_HOST", "0.0.0.0")
SERVER_PORT = int(os.environ.get("SERVE_PORT", "8088"))

# prefill 实例列表（vLLM 真实推理地址）
PREFILL_INSTANCES: List[tuple] = [
    ("172.18.0.166", 9001, "P3-1"),
    ("172.18.0.166", 9002, "P3-2"),
    ("172.18.0.169", 9011, "P1-1"),
    ("172.18.0.169", 9012, "P1-2"),
    ("172.18.0.170", 9021, "P2-1"),
    ("172.18.0.170", 9022, "P2-2"),
]

# decode 实例列表（vLLM 真实推理地址）
DECODE_INSTANCES: List[tuple] = [
    ("172.18.0.167", 9003, "D3-1"),
    ("172.18.0.167", 9004, "D3-2"),
    ("172.18.0.169", 9013, "D1-1"),
    ("172.18.0.169", 9014, "D1-2"),
    ("172.18.0.170", 9023, "D2-1"),
    ("172.18.0.170", 9024, "D2-2"),
]

# /metrics 轮询参数
METRICS_POLL_INTERVAL = 1.0   # 秒：轮询周期
METRICS_WINDOW = 3.0          # 秒：gen_tps 滑动窗口长度
METRICS_TIMEOUT = 2.0         # 秒：单次 /metrics 请求超时
HEALTH_TIMEOUT = 5.0          # 秒：超过该时间未成功采集则标记实例不可用

# 转发相关
REQUEST_TIMEOUT = 6 * 60 * 60  # 秒：单次 P/D 转发总超时（与主系统一致）
CHUNK_SIZE = 1024

# gen_tps 指标候选名（不同 vLLM 版本可能用 _total 后缀）
GEN_TOKEN_METRICS = ("vllm:generation_tokens", "vllm:generation_tokens_total")
METRICS_PATH = "/metrics"

_log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO),
    format="[%(asctime)s] %(levelname)s - %(message)s",
)
logger = logging.getLogger("distserve")


# =====================================================================
#                          调度状态
# =====================================================================

class InstanceState:
    """单个 vLLM 实例的运行时视图。"""

    __slots__ = (
        "key", "ip", "port", "name",
        "inflight_tokens", "gen_tps", "active",
        "alive", "last_seen", "_gen_samples",
    )

    def __init__(self, key: str, ip: str, port: int, name: str):
        self.key = key
        self.ip = ip
        self.port = port
        self.name = name
        # prefill：在途 prompt token 总数（已派发但 prefill 尚未返回的请求之和）
        self.inflight_tokens: int = 0
        # decode：最近一次计算的 generation throughput (tokens/s)，None 表示尚无数据
        self.gen_tps: Optional[float] = None
        # decode：当前已派发但尚未结束的请求数（gen_tps 冷启动时的兜底并列依据）
        self.active: int = 0
        # 存活：最近 HEALTH_TIMEOUT 内 /metrics 采集成功
        self.alive: bool = False
        self.last_seen: float = 0.0
        # decode：滑动窗口样本 [(timestamp, cumulative_gen_tokens)]
        self._gen_samples: deque = deque()


class ClusterState:
    """统一管理 prefill / decode 全部实例的调度状态与指标轮询。"""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.prefill: Dict[str, InstanceState] = {}
        self.decode: Dict[str, InstanceState] = {}
        self._p_rr = 0  # prefill 并列时的轮询游标
        self._d_rr = 0  # decode 并列时的轮询游标
        for ip, port, name in PREFILL_INSTANCES:
            self.prefill[f"{ip}:{port}"] = InstanceState(f"{ip}:{port}", ip, port, name)
        for ip, port, name in DECODE_INSTANCES:
            self.decode[f"{ip}:{port}"] = InstanceState(f"{ip}:{port}", ip, port, name)
        self._metrics_task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    # ---------- 启动 / 停止 ----------
    async def start(self) -> None:
        self._stop.clear()
        self._metrics_task = asyncio.create_task(self._metrics_loop(), name="distserve-metrics")

    async def stop(self) -> None:
        self._stop.set()
        if self._metrics_task is not None:
            self._metrics_task.cancel()
            try:
                await self._metrics_task
            except asyncio.CancelledError:
                pass

    # ---------- Prefill：JSQ（只看在途 token 数） ----------
    async def pick_prefill(self) -> Optional[InstanceState]:
        async with self.lock:
            alive = [s for s in self.prefill.values() if s.alive]
            if not alive:
                return None
            best = min(s.inflight_tokens for s in alive)
            cands = [s for s in alive if s.inflight_tokens == best]
            self._p_rr = (self._p_rr + 1) % len(cands)
            return cands[self._p_rr]

    async def add_prefill_tokens(self, key: str, tokens: int) -> None:
        async with self.lock:
            inst = self.prefill.get(key)
            if inst is not None:
                inst.inflight_tokens += max(0, int(tokens))

    async def sub_prefill_tokens(self, key: str, tokens: int) -> None:
        async with self.lock:
            inst = self.prefill.get(key)
            if inst is not None:
                inst.inflight_tokens = max(0, inst.inflight_tokens - max(0, int(tokens)))

    # ---------- Decode：最小 generation throughput ----------
    async def pick_decode(self) -> Optional[InstanceState]:
        async with self.lock:
            alive = [s for s in self.decode.values() if s.alive]
            if not alive:
                return None
            # 有 gen_tps 数据的实例优先按 gen_tps 升序；没有数据的退化为按 active 升序
            scored = []
            for s in alive:
                tps = s.gen_tps if s.gen_tps is not None else float("inf")
                scored.append((tps, s.active, s))
            scored.sort(key=lambda x: (x[0], x[1]))
            best_tps, best_active = scored[0][0], scored[0][1]
            cands = [x[2] for x in scored if x[0] == best_tps and x[1] == best_active]
            self._d_rr = (self._d_rr + 1) % len(cands)
            return cands[self._d_rr]

    async def incr_decode_active(self, key: str) -> None:
        async with self.lock:
            inst = self.decode.get(key)
            if inst is not None:
                inst.active += 1

    async def decr_decode_active(self, key: str) -> None:
        async with self.lock:
            inst = self.decode.get(key)
            if inst is not None:
                inst.active = max(0, inst.active - 1)

    # ---------- 指标轮询 ----------
    async def _metrics_loop(self) -> None:
        """后台轮询所有实例的 /metrics：更新存活状态与 decode gen_tps。"""
        while not self._stop.is_set():
            now = time.monotonic()
            async with self.lock:
                targets = list(self.prefill.values()) + list(self.decode.values())
            results = await asyncio.gather(
                *[self._scrape_one(s) for s in targets],
                return_exceptions=True,
            )
            async with self.lock:
                t = time.monotonic()
                for inst in targets:
                    inst.alive = (t - inst.last_seen) <= HEALTH_TIMEOUT
            await asyncio.sleep(max(0.0, METRICS_POLL_INTERVAL - (time.monotonic() - now)))

    async def _scrape_one(self, inst: InstanceState) -> None:
        url = f"http://{inst.ip}:{inst.port}{METRICS_PATH}"
        try:
            timeout = aiohttp.ClientTimeout(total=METRICS_TIMEOUT)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        return
                    text = await resp.text()
        except Exception:  # noqa: BLE001 - 采集失败不中断轮询，仅不刷新 last_seen
            return
        # 采集成功：刷新存活时间
        async with self.lock:
            inst.last_seen = time.monotonic()
        # 只有 decode 实例需要计算 gen_tps
        if inst.key in self.decode:
            total = _sum_metric(text, GEN_TOKEN_METRICS)
            if total is None:
                return
            now = time.monotonic()
            async with self.lock:
                inst._gen_samples.append((now, total))
                # 裁剪滑动窗口
                while inst._gen_samples and now - inst._gen_samples[0][0] > METRICS_WINDOW:
                    inst._gen_samples.popleft()
                if len(inst._gen_samples) >= 2:
                    t0, v0 = inst._gen_samples[0]
                    t1, v1 = inst._gen_samples[-1]
                    dt = t1 - t0
                    inst.gen_tps = max(0.0, (v1 - v0) / dt) if dt > 0 else 0.0

    # ---------- 状态快照（/status 展示） ----------
    async def snapshot(self) -> dict:
        async with self.lock:
            return {
                "prefill": [
                    {
                        "name": s.name, "address": f"{s.ip}:{s.port}",
                        "alive": s.alive, "inflight_tokens": s.inflight_tokens,
                    }
                    for s in self.prefill.values()
                ],
                "decode": [
                    {
                        "name": s.name, "address": f"{s.ip}:{s.port}",
                        "alive": s.alive, "gen_tps": s.gen_tps, "active": s.active,
                    }
                    for s in self.decode.values()
                ],
            }


# =====================================================================
#                          指标解析辅助
# =====================================================================

_METRIC_LINE_RE = re.compile(r"^([A-Za-z_:][\w:]*)(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")


def _sum_metric(text: str, names) -> Optional[float]:
    """解析 Prometheus 文本格式，对给定指标名的所有样本求和（兼容带 label 的行）。"""
    total = 0.0
    found = False
    for line in text.splitlines():
        m = _METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, value = m.group(1), m.group(2)
        if name in names:
            try:
                total += float(value)
                found = True
            except ValueError:
                continue
    return total if found else None


# =====================================================================
#                          请求处理辅助
# =====================================================================

def estimate_prompt_tokens(payload: Dict[str, Any]) -> int:
    """估算 prompt token 数，仅用于 Prefill JSQ 的负载权重（与实际分词不必逐 token 精确）。"""
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        total = 0
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                total += sum(len(str(part)) for part in content)
        return max(1, total // 3)
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return max(1, len(prompt) // 3)
    if isinstance(prompt, list):
        return max(1, sum(len(str(p)) for p in prompt) // 3)
    return 1


def modify_for_prefill(payload: Dict[str, Any]) -> Dict[str, Any]:
    """构造 prefill 请求体：只生成 1 个 token 触发预填充，并带上 kv_transfer_params 骨架。

    与主系统 prefill 网关保持一致；FlexPD prefill vLLM 会在响应中回填真实 KV 句柄。
    """
    body = dict(payload)
    body["max_tokens"] = 1
    body["stream"] = False
    body["kv_transfer_params"] = {
        "kvtransfer_mode": 1,
        "skip_prefill": False,
        "target_ip": "",
        "target_port": 0,
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_host": None,
        "remote_port": None,
        "remote_token_length": 0,
        "remote_layer_num": 0,
    }
    return body


def build_forward_headers(raw_headers, request: Request, req_id: str) -> Dict[str, str]:
    """从原始请求头构造透传给 vLLM 的 headers，剔除路由/长度相关头。"""
    headers: Dict[str, str] = {}
    drop = {
        "content-length", "content-type", "host", "connection",
        "x-task-id",
    }
    for key, value in raw_headers.items():
        kl = key.lower()
        if kl in drop:
            continue
        # 主系统里由控制器注入的选路头在这里没有意义，避免污染下游
        if kl.startswith("x-prefill-") or kl.startswith("x-decode-"):
            continue
        headers[key] = value
    headers["x-request-id"] = req_id
    if "x-user-ip" not in headers:
        client = request.client
        headers["x-user-ip"] = client.host if client else "unknown"
    return headers


# =====================================================================
#                          FastAPI 应用
# =====================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    state = ClusterState()
    app.state.cluster = state
    await state.start()
    logger.info(
        "DistServe started: prefill=%d, decode=%d, listen=%s:%s",
        len(state.prefill), len(state.decode), SERVER_HOST, SERVER_PORT,
    )
    try:
        yield
    finally:
        await state.stop()
        logger.info("DistServe stopped")


app = FastAPI(title="DistServe Unified Scheduler", lifespan=lifespan)


def _endpoint_type(request: Request) -> str:
    path = request.url.path
    if path.endswith("/completions") and not path.endswith("/chat/completions"):
        return "completions"
    return "chat/completions"


@app.post("/v1/chat/completions")
@app.post("/v1/completions")
async def handle_request(request: Request):
    """统一入口：JSQ 选 prefill → 预填充取 KV → 最小 gen_tps 选 decode → 流式返回。"""
    body_bytes = await request.body()
    if not body_bytes:
        raise HTTPException(status_code=400, detail="Empty request body")
    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    cluster: ClusterState = request.app.state.cluster
    endpoint = _endpoint_type(request)
    req_id = f"ds-{int(time.time() * 1000) % 1000000}-{id(request) % 10000}"
    forward_headers = build_forward_headers(dict(request.headers), request, req_id)
    prompt_tokens = estimate_prompt_tokens(payload)

    # ---------- 1) Prefill：JSQ 选 token 队列最小的实例 ----------
    p_inst = await cluster.pick_prefill()
    if p_inst is None:
        raise HTTPException(status_code=503, detail="No alive prefill instance")
    await cluster.add_prefill_tokens(p_inst.key, prompt_tokens)
    prefill_ok = False
    kv_params: Optional[dict] = None
    try:
        prefill_url = f"http://{p_inst.ip}:{p_inst.port}/v1/{endpoint}"
        prefill_payload = modify_for_prefill(payload)
        logger.info(
            "[%s] prefill -> %s (%s tokens) queue=%d",
            req_id, p_inst.name, prompt_tokens, p_inst.inflight_tokens,
        )
        # prefill 非流式：forward_request 只 yield 一次完整响应
        prefill_chunk: Optional[bytes] = None
        async for chunk in forward_request(
            prefill_url, prefill_payload, use_chunked=False, extra_headers=forward_headers
        ):
            prefill_chunk = chunk
            break
        if prefill_chunk:
            try:
                data = json.loads(prefill_chunk.decode("utf-8"))
                kv_params = data.get("kv_transfer_params")
            except json.JSONDecodeError:
                kv_params = None
        prefill_ok = True
    finally:
        # 无论成功/异常/取消，都要归还 prefill token 权重，避免账本泄漏
        await cluster.sub_prefill_tokens(p_inst.key, prompt_tokens)

    if not prefill_ok:
        # forward_request 已抛出 HTTPException（会被 FastAPI 捕获）；走到这里是兜底
        raise HTTPException(status_code=502, detail="Prefill forward failed")
    if not kv_params:
        logger.warning("[%s] prefill response missing kv_transfer_params", req_id)

    # ---------- 2) Decode：选 gen_tps 最低的实例（prefill 完成后选，取最新指标） ----------
    d_inst = await cluster.pick_decode()
    if d_inst is None:
        raise HTTPException(status_code=503, detail="No alive decode instance")
    await cluster.incr_decode_active(d_inst.key)
    decode_url = f"http://{d_inst.ip}:{d_inst.port}/v1/{endpoint}"
    decode_payload = dict(payload)
    if kv_params:
        decode_payload["kv_transfer_params"] = kv_params
    logger.info(
        "[%s] decode -> %s gen_tps=%s active=%d",
        req_id, d_inst.name, d_inst.gen_tps, d_inst.active,
    )

    stream_requested = bool(payload.get("stream", True))

    async def _decode_stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in forward_request(
                decode_url, decode_payload,
                use_chunked=stream_requested, extra_headers=forward_headers,
            ):
                yield chunk
        finally:
            # 正常结束 / 异常 / 客户端断流都释放 active 计数
            await cluster.decr_decode_active(d_inst.key)

    return StreamingResponse(
        _decode_stream(),
        media_type="application/json",
    )


@app.get("/status")
async def status(request: Request):
    cluster: ClusterState = request.app.state.cluster
    return await cluster.snapshot()


@app.get("/health")
async def health(request: Request):
    cluster: ClusterState = request.app.state.cluster
    snap = await cluster.snapshot()
    alive_p = any(s["alive"] for s in snap["prefill"])
    alive_d = any(s["alive"] for s in snap["decode"])
    return JSONResponse(
        status_code=200 if (alive_p and alive_d) else 503,
        content={"prefill_alive": alive_p, "decode_alive": alive_d},
    )


# =====================================================================
#                          入口
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Standalone DistServe unified scheduler")
    parser.add_argument("--host", default=SERVER_HOST, help="Listen host")
    parser.add_argument("--port", type=int, default=SERVER_PORT, help="Listen port")
    parser.add_argument("--log-level", default=_log_level, help="Logging level")
    args = parser.parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper(), logging.INFO))
    logger.info(
        "Launching DistServe on %s:%d (prefill=%d, decode=%d)",
        args.host, args.port, len(PREFILL_INSTANCES), len(DECODE_INSTANCES),
    )
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
