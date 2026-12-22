# ============================================================
# user_gateway.py
# 用户侧代理 - 接收请求，查询调度器，转发至目标vLLM实例
# 依赖: common/utils/forward.py, common/schemas/identifier.py,
#       common/schemas/identifier_config.py, gateway/user/CommService.py
# ============================================================

import sys
import os
import json
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import Optional, Tuple

from fastapi import HTTPException, Request, FastAPI
from fastapi.responses import StreamingResponse

from common.utils.forward import forward_request
from common.utils.token_utils import estimate_input_len
from common.schemas.identifier import InferenceIdentifier
from common.schemas.identifier_config import MODEL_MAP, TTFT_MAP, TPOT_MAP
from gateway.user.CommService import query_next_hop as _query_next_hop

# ---------- 日志配置 ----------
_log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO),
    format='[%(asctime)s.%(msecs)03d] [%(levelname)s] - %(message)s',
    datefmt='%H:%M:%S'
)


# ---------- FastAPI 应用 ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 初始化会话 ID 计数器（32位无符号整数范围 0 ~ 0xFFFFFFFF）
    app.state.session_counter = 0
    # 添加异步锁，保证高并发下 session_id 的线程安全
    app.state.session_lock = asyncio.Lock()

    logging.info("UserGateway started with session counter initialized to 0")
    yield
    logging.info("UserGateway shutting down")


app = FastAPI(
    title="FlexPD UserGateway",
    lifespan=lifespan,
)


# ---------- 辅助函数：从请求中提取或构建标识（异步） ----------
async def get_or_build_identifier(
        request: Request,
        config,
        endpoint_type: str,  # "chat/completions" 或 "completions"
        user_ip: Optional[str] = None,
) -> Tuple[str, str]:
    """
    从请求头中提取标识和用户IP，若缺失则自动构建。
    session_id 在构建时自动递增（0 -> 0xFFFFFFFF -> 0 循环）。

    参数:
        request       : FastAPI Request 对象
        config        : 配置对象（从 app.state.config 传入）
        endpoint_type : 端点类型，用于确定 task_type
        user_ip       : 若请求头无 User-IP，使用此值（通常为代理自身IP）

    返回:
        (identifier_hex, actual_user_ip)
    """
    # 1. 尝试从请求头提取标识
    identifier_hex = request.headers.get("X-Identifier")
    actual_user_ip = request.headers.get("X-User-IP")

    # 从请求头解析 region（可选，指定则覆盖原 IP 推断逻辑）
    header_region = request.headers.get("X-Region")
    region: Optional[int] = None
    if header_region:
        try:
            region = int(header_region)
            if not (0 <= region <= 15):
                logging.warning(f"Invalid X-Region={header_region}, fallback to IP-based")
                region = None
        except ValueError:
            logging.warning(f"Non-integer X-Region={header_region}, fallback to IP-based")
            region = None

    # 2. 若标识缺失，从请求体中提取参数并构建
    if not identifier_hex:
        logging.warning("Request missing Identifier header, building from request body")

        # 读取请求体（需缓存，因为后续转发还要用）
        body = None
        try:
            body = await request.body()
        except Exception:
            pass

        # 默认值
        model_name = None
        messages = []
        max_tokens = None
        task_type = "chat/completions" if endpoint_type == "chat/completions" else "completions"

        if body:
            try:
                data = json.loads(body)
                # 提取模型名
                model_name = data.get("model")
                # 提取消息
                messages = data.get("messages", [])
                # 提取 max_tokens（作为 expected_len）
                max_tokens = data.get("max_tokens")
                # 对于 /v1/completions，可能使用 prompt 字段而非 messages
                if endpoint_type == "completions" and not messages:
                    prompt = data.get("prompt")
                    if prompt:
                        messages = [{"role": "user", "content": prompt}]
            except Exception:
                pass

        # 确定用户IP
        if not actual_user_ip:
            actual_user_ip = user_ip or config.proxy.default_user_ip

        # 计算 input_len
        input_len = estimate_input_len(messages, method="chars_div_2")

        # expected_len = max_tokens（若未设置则为 0）
        expected_len = max_tokens if max_tokens is not None else 0

        # ----- 关键：安全获取并递增 session_id -----
        async with request.app.state.session_lock:
            current_sid = request.app.state.session_counter
            request.app.state.session_counter = (current_sid + 1) & 0xFFFFFFFF
        # --------------------------------------------

        # 构建标识
        ident = InferenceIdentifier.from_semantic(
            model_name=model_name or "DeepSeek-R1-Distill-Qwen-7B",
            task_type=task_type,
            input_len=max(input_len, 1),
            expected_len=expected_len,  # 0 表示未设置：标识置 output_set=0，下游用默认输出 token 数
            user_ip=actual_user_ip,
            session_id=current_sid,
            region=region,
            model_map=MODEL_MAP,
            ttft_map=TTFT_MAP,
            tpot_map=TPOT_MAP,
        )
        identifier_hex = ident.to_display_string(with_colon=True)
        logging.info(
            f"Built identifier: model={model_name}, task={task_type}, "
            f"input_len={input_len}, expected_len={expected_len}, "
            f"region={region if region is not None else '(from IP)'}, "
            f"session_id=0x{current_sid:08X}"
        )

    # 3. 若用户IP仍缺失，使用默认值
    if not actual_user_ip:
        actual_user_ip = user_ip or config.proxy.default_user_ip
        logging.warning(f"Missing User-IP header, using default: {actual_user_ip}")

    return identifier_hex, actual_user_ip


# ---------- 查询调度器（封装，从配置中获取URL） ----------
async def query_next_hop(identifier_hex: str, user_ip: str, config) -> Tuple[str, int, str, int, int]:
    """从配置中获取 scheduler_url 并查询目标地址。
    返回 (prefill_ip, prefill_port, decode_ip, decode_port, task_id)
    """
    scheduler_ip = config.scheduler.host
    scheduler_port = config.scheduler.port
    scheduler_url = f"http://{scheduler_ip}:{scheduler_port}/v1/route"
    timeout = getattr(config.scheduler, 'timeout', 10)
    return await _query_next_hop(identifier_hex, user_ip, scheduler_url, timeout)


# ---------- 请求处理 ----------
async def handle_completion_request(raw_request: Request, endpoint_type: str):
    """处理 /v1/completions 和 /v1/chat/completions 请求"""
    try:
        # 1. 读取请求体（需要缓存，因为后续流式转发需使用）
        body_bytes = await raw_request.body()
        if not body_bytes:
            raise HTTPException(status_code=400, detail="Empty request body")

        # 2. 获取配置
        config = raw_request.app.state.config

        # 3. 提取或构建标识和用户IP（异步，可能涉及session_id递增）
        identifier_hex, user_ip = await get_or_build_identifier(
            raw_request,
            config,
            endpoint_type,
            user_ip=raw_request.client.host if raw_request.client else None,
        )

        # 4. 向调度器查询目标地址
        target_ip, target_port, decode_ip, decode_port, task_id = await query_next_hop(
            identifier_hex, user_ip, config
        )
        target_url = f"http://{target_ip}:{target_port}/v1/{endpoint_type}"
        logging.info(f"Routing to {target_url} (identifier: {identifier_hex[:16]}...)")

        # 5. 构造透传请求头
        extra_headers = {
            "X-Identifier": identifier_hex,
            "X-User-IP": user_ip,
        }
        # 将控制器返回的 prefill/decode 地址和 task_id 放入请求头，
        # 供 prefill 网关直接使用，避免二次查询控制器
        if decode_ip and decode_port:
            extra_headers["X-Decode-IP"] = str(decode_ip)
            extra_headers["X-Decode-Port"] = str(decode_port)
        if target_ip and target_port:
            extra_headers["X-Prefill-IP"] = str(target_ip)
            extra_headers["X-Prefill-Port"] = str(target_port)
        if task_id is not None:
            extra_headers["X-Task-Id"] = str(task_id)
        # X-Region 仅在 UserGateway 本地构建标识符时使用（覆盖 loc1 逻辑），
        # 绝不透传到下游 pool gateway / vLLM。显式移除，防止误加入。
        extra_headers.pop("X-Region", None)

        # 6. 解析请求体为JSON（用于forward_request）
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

        # 7. 转发请求（流式）
        return StreamingResponse(
            forward_request(
                url=target_url,
                data=payload,
                use_chunked=True,
                extra_headers=extra_headers,
            ),
            media_type="application/json",
        )

    except HTTPException:
        raise
    except Exception:
        exc_info = sys.exc_info()
        logging.error(f"Unexpected error: {exc_info}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------- 端点路由 ----------
@app.post("/v1/completions")
async def create_completion(raw_request: Request):
    """处理 /v1/completions 端点"""
    return await handle_completion_request(raw_request, "completions")


@app.post("/v1/chat/completions")
async def create_chat_completion(raw_request: Request):
    """处理 /v1/chat/completions 端点"""
    return await handle_completion_request(raw_request, "chat/completions")


# ---------- 健康检查 ----------
@app.get("/health")
async def health():
    return {"status": "ok"}