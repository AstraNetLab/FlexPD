import sys
from contextlib import asynccontextmanager

from fastapi import HTTPException, Request, FastAPI
from fastapi.responses import StreamingResponse

from fastapi import APIRouter

from proxy.forward import forward_request

from settings.settings import ControllerConfig


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(
    title="FlexPD UserGateway",
    lifespan=lifespan,
)

async def handle_completion_request(raw_request: Request, endpoint_type: str):
    try:
        # # 提取发送者IP（代理1的IP）
        # sender_ip = raw_request.client.host if raw_request.client else "unknown"
        # sender_port = raw_request.client.port if raw_request.client else "unknown"
        # 转请求格式
        payload = await raw_request.json()
        if payload.get('rag', None) or payload.get('RAG', None):
            # 启用知识注入分支
            target = app.state.CacheRoute
        else:
            # 进入FlexPD分支
            target = app.state.PDSched
        target_url = f"http://{target}/v1/{endpoint_type}"
        return StreamingResponse(forward_request(
            url=target_url,
            data=payload,
            use_chunked=True,             # chat/completions 一般是流式
        ), media_type="application/json")
    except Exception:
        exc_info = sys.exc_info()
        print("Error occurred in handle_completion_request")
        print(exc_info)


@app.post("/v1/completions")
async def create_completion(raw_request: Request):
    """处理 /v1/completions 端点"""
    return await handle_completion_request(raw_request, "completions")


@app.post("/v1/chat/completions")
async def create_chat_completion(raw_request: Request):
    """处理 /v1/chat/completions 端点"""
    return await handle_completion_request(raw_request, "chat/completions")


