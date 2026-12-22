# gateway/instance/GatewayService.py
import asyncio
import time
import json
import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from instance.StoreService import Store
from instance.MetricService import MetricCollector
from instance.CommService import (
    register_with_pool, deregister_with_pool, report_status_to_pool
)
from instance.store.instance_status import InstanceStatus

# 通过环境变量 LOG_LEVEL 控制日志级别，默认 INFO；设为 DEBUG 可看采集细节
_log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, _log_level, logging.INFO),
                    format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    config = app.state.config
    instance_cfg = config.instance
    target_cfg = config.target_pool
    heartbeat_cfg = config.heartbeat

    # 1. 存储
    store = Store()
    app.state.store = store

    # 2. 决定注册时使用的 IP 和端口（mock 模式用自己的，否则用 vLLM 的）
    mock_enabled = instance_cfg.mock_enabled
    if mock_enabled:
        reg_ip = instance_cfg.host
        reg_port = instance_cfg.port
        vllm_ip = instance_cfg.host
        vllm_port = instance_cfg.port
    else:
        reg_ip = instance_cfg.vllm_ip
        reg_port = instance_cfg.vllm_port
        vllm_ip = instance_cfg.vllm_ip
        vllm_port = instance_cfg.vllm_port

    # 3. 初始化状态
    status = InstanceStatus(
        vllm_ip=vllm_ip,
        vllm_port=vllm_port,
        registered=False,
        instance_id=-1
    )
    await store.set_status(status)

    # 4. 指标采集器
    collector = MetricCollector(config)
    app.state.collector = collector

    # 5. 池代理 URL
    pool_url = f"http://{target_cfg.host}:{target_cfg.port}"

    # 6. 注册到池代理（循环直到成功）
    registered = False
    while not registered:
        instance_id = await register_with_pool(pool_url, reg_ip, reg_port)
        if instance_id is not None:
            await store.set_instance_id(instance_id)
            registered = True
            logger.info(f"Registered to pool with instance_id={instance_id}")
        else:
            logger.error(f"Registration failed, retrying in {heartbeat_cfg.register_retry_interval}s...")
            await asyncio.sleep(heartbeat_cfg.register_retry_interval)

    # 7. 采集任务（定期更新指标）
    collect_interval = heartbeat_cfg.collect_interval

    async def collect_task():
        while True:
            await asyncio.sleep(collect_interval)
            metrics = collector.collect()
            await store.update_load(
                prompt_tps=metrics['prompt_tps'],
                gen_tps=metrics['gen_tps'],
                kv_cache_usage=metrics['kv_cache_usage'],
                running_reqs=metrics['running_reqs'],
                waiting_reqs=metrics['waiting_reqs'],
                gpu_util=metrics.get('gpu_util', 0.0),
                gpu_mem_usage=metrics.get('gpu_mem_usage', 0.0),
            )
            logger.debug(f"Collected metrics: {metrics}")

    app.state.collect_task = asyncio.create_task(collect_task())

    # 8. 上报任务（定期上报状态）
    report_interval = heartbeat_cfg.report_interval
    deregister_retry = heartbeat_cfg.deregister_retry
    fail_count = 0

    async def report_task():
        nonlocal fail_count
        while True:
            await asyncio.sleep(report_interval)
            current_status = await store.get_status()
            if not current_status or not current_status.registered:
                continue
            # 获取最新指标（直接从存储读），上报原始指标给网关聚合
            ok = await report_status_to_pool(
                pool_url=pool_url,
                instance_id=current_status.instance_id,
                ip=reg_ip,
                port=reg_port,
                prompt_tps=current_status.prompt_tps,
                gen_tps=current_status.gen_tps,
                kv_cache_usage=current_status.kv_cache_usage,
                running_reqs=current_status.running_reqs,
                waiting_reqs=current_status.waiting_reqs,
                gpu_util=current_status.gpu_util,
                gpu_mem_usage=current_status.gpu_mem_usage,
            )
            if ok:
                fail_count = 0
            else:
                fail_count += 1
                logger.warning(f"Report failed, fail_count={fail_count}")
                if fail_count >= deregister_retry:
                    logger.error("Too many failures, re-registering...")
                    # 尝试重新注册
                    new_id = await register_with_pool(pool_url, reg_ip, reg_port)
                    if new_id is not None:
                        await store.set_instance_id(new_id)
                        fail_count = 0
                        logger.info(f"Re-registered with new instance_id={new_id}")
                    else:
                        logger.error("Re-registration failed, will retry later")

    app.state.report_task = asyncio.create_task(report_task())

    yield

    # 清理
    logger.info("Shutting down, deregistering...")
    current_status = await store.get_status()
    if current_status and current_status.registered:
        await deregister_with_pool(pool_url, current_status.instance_id, reg_ip, reg_port)
    app.state.collect_task.cancel()
    app.state.report_task.cancel()
    collector.stop()
    logger.info("Instance manager stopped")

app = FastAPI(title="FlexPD Instance Manager", lifespan=lifespan)

# ---------- Mock 端点（仅用于测试） ----------
def generate_mock_response(prompt: str, max_tokens: int = 100):
    """生成模拟的 OpenAI 风格响应"""
    mock_text = f"This is a mock response for: '{prompt[:50]}...' (tokens={max_tokens})"
    return {
        "id": "cmpl-mock",
        "object": "text_completion" if "completion" in str(prompt) else "chat.completion",
        "created": int(time.time()),
        "model": "mock-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": mock_text},
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt) // 2,
            "completion_tokens": len(mock_text) // 2,
            "total_tokens": (len(prompt) + len(mock_text)) // 2
        }
    }

@app.post("/v1/completions")
async def mock_completions(request: Request):
    if not request.app.state.config.instance.mock_enabled:
        raise HTTPException(status_code=404, detail="Mock endpoint not enabled")
    data = await request.json()
    prompt = data.get("prompt", "")
    max_tokens = data.get("max_tokens", 100)
    response = generate_mock_response(prompt, max_tokens)
    return JSONResponse(response)

@app.post("/v1/chat/completions")
async def mock_chat_completions(request: Request):
    if not request.app.state.config.instance.mock_enabled:
        raise HTTPException(status_code=404, detail="Mock endpoint not enabled")
    data = await request.json()
    messages = data.get("messages", [])
    prompt = " ".join([m.get("content", "") for m in messages])
    max_tokens = data.get("max_tokens", 100)
    response = generate_mock_response(prompt, max_tokens)
    return JSONResponse(response)

@app.get("/health")
async def health():
    return {"status": "ok"}