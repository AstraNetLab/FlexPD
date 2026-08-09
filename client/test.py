# ============================================================
# vllm_client.py
# vLLM 推理客户端（带智算标识头）
# 依赖: identifier.py, identifier_config.py, token_utils.py
# ============================================================

import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, AsyncGenerator

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from common.schemas.identifier import InferenceIdentifier
from common.schemas.identifier_config import MODEL_MAP, TTFT_MAP, TPOT_MAP
from common.utils.forward import forward_request
from common.utils.token_utils import estimate_input_len


async def call_vllm(
    vllm_url: str,
    model_name: str,
    messages: List[Dict[str, str]],
    user_ip: str,
    session_id: int,
    task_type: str = "chat/completions",  # "chat/completions" 或 "completions"
    max_tokens: Optional[int] = None,
    input_len: Optional[int] = None,
    ttft_ms: int = 1500,
    tpot_ms: int = 40,
    stream: bool = True,
    temperature: float = 0.7,
    extra_headers: Optional[Dict[str, str]] = None,
) -> AsyncGenerator[bytes, None]:
    """
    向 vLLM 发送 OpenAI 格式的推理请求，并自动携带智算标识头。

    参数:
        vllm_url      : vLLM 实例完整 URL
        model_name    : 模型名称，需与 MODEL_MAP 匹配
        messages      : OpenAI 消息列表
        user_ip       : 用户 IPv4 地址
        session_id    : 会话 ID，由调用方管理
        task_type     : 任务类型，"chat/completions" 或 "completions"
        max_tokens    : 输出最大 token 数（对应 expected_len），不传则 expected_len = 0
        input_len     : 输入 token 数，若不传则通过 estimate_input_len 自动估算
        ttft_ms       : TTFT 延迟约束(ms)，默认 1500
        tpot_ms       : TPOT 延迟约束(ms)，默认 40
        stream        : 是否流式输出，默认 True
        temperature   : 采样温度
        extra_headers : 额外需要透传的 HTTP 头

    返回:
        AsyncGenerator[bytes, None] : 响应数据流
    """
    # 1. 估算 input_len（若未提供）
    if input_len is None:
        input_len = estimate_input_len(messages, method="chars_div_2")

    # 2. expected_len = max_tokens（未设置则为 0）
    expected_len = max_tokens if max_tokens is not None else 0

    # 3. 构建智算标识
    ident = InferenceIdentifier.from_semantic(
        model_name=model_name,
        task_type=task_type,
        input_len=max(input_len, 1),
        expected_len=expected_len,
        user_ip=user_ip,
        session_id=session_id,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        model_map=MODEL_MAP,
        ttft_map=TTFT_MAP,
        tpot_map=TPOT_MAP,
    )

    # 4. 生成标识字符串（带冒号，IPv6 风格）
    identifier_hex = ident.to_display_string(with_colon=True)

    # 5. 构造 OpenAI 请求体
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": stream,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    # 6. 构造自定义请求头
    headers = {
        "X-User-IP": user_ip,
        "X-Identifier": identifier_hex,
    }
    if extra_headers:
        headers.update(extra_headers)

    # 7. 调用底层转发函数
    async for chunk in forward_request(
        url=vllm_url,
        data=payload,
        use_chunked=stream,
        extra_headers=headers,
    ):
        yield chunk


# ============================================================
# 使用示例
# ============================================================
async def main():
    logging.basicConfig(level=logging.INFO)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "介绍一下北京"},
    ]

    # 不传 max_tokens 时，expected_len = 0
    async for chunk in call_vllm(
        vllm_url="http://127.0.0.1:8080/v1/chat/completions",
        model_name="DeepSeek-R1-Distill-Qwen-7B",
        messages=messages,
        user_ip="127.0.0.1",
        session_id=0xABCD1234,
        task_type="chat/completions",
        # max_tokens 不传，expected_len 为 0
        stream=True,
    ):
        print(chunk.decode("utf-8"), end="")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())