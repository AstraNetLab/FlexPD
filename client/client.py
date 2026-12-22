"""
vLLM 客户端后端（带智算标识功能）
提供 Web UI 界面，支持 chat/completions 模式、流式传输和生成参数配置
移除了 RAG 功能，精简指标为 TTFT、TPOT 和 Token 数
"""

import os
import json
import time
import logging
import random
import aiohttp
from typing import Optional, AsyncGenerator, Tuple, Dict, Any, List
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

# ---------- 智算标识相关导入和常量 ----------
from dataclasses import dataclass
from typing import Optional, Dict

# ---------- 智算标识映射表 ----------
MODEL_MAP = {
    "DeepSeek-R1-Distill-Qwen-7B": (0x01, 0x02),
    # 可在此添加其他模型
}
TTFT_MAP = {1500: 0, 2000: 1, 2500: 2, 3000: 3}   # 示例，实际可扩展
TPOT_MAP = {40: 0, 60: 1, 80: 2, 100: 3}

# ---------- 智算标识类（精简版） ----------
@dataclass
class InferenceIdentifier:
    """
    智算推理标识 (128位, 13段式布局, v3)
    位布局 (MSB -> LSB):
    [24] prefix       : 0x200400 (固定)
    [ 8] type_code    : 0x07 (固定)
    [ 8] model_series : 模型系列
    [ 8] model_version: 模型版本
    [26] func_req     : 1bit task + 1bit out_set + 11bit input_idx + 13bit output_idx
    [ 4] ttft_level   : TTFT等级
    [ 4] tpot_level   : TPOT等级
    [ 4] loc1         : 一级定位符 (0-15)
    [ 6] loc2         : 二级定位符 (0-63)
    [32] session_id   : 会话ID
    [ 4] reserved     : 保留字段 (默认0)

    token 编码：input 8 token/档（1~16384，误差 ±8）；output 1 token/档（1~8192，精确）
    out_set=1 表示用户显式设定了 max_tokens；=0 时下游用默认输出 token 数。
    """
    model_series: int
    model_version: int
    task_bit: int          # 0=chat, 1=completion
    output_set: int = 0    # 1=用户设定了输出长度, 0=未设定
    input_idx: int = 0     # 0-2047
    output_idx: int = 0    # 0-8191
    ttft_level: int = 0    # 0-15
    tpot_level: int = 0    # 0-15
    loc1: int = 0          # 0-15
    loc2: int = 0          # 0-63
    session_id: int = 0    # 32-bit
    reserved: int = 0      # 4-bit
    prefix: int = 0x200400
    type_code: int = 0x07

    def __post_init__(self):
        if self.prefix != 0x200400 or self.type_code != 0x07:
            raise ValueError("Invalid header")
        bounds = [
            (self.model_series, 0xFF), (self.model_version, 0xFF),
            (self.task_bit, 1), (self.output_set, 1),
            (self.input_idx, 2047), (self.output_idx, 8191),
            (self.ttft_level, 15), (self.tpot_level, 15),
            (self.loc1, 15), (self.loc2, 63),
            (self.session_id, 0xFFFFFFFF), (self.reserved, 0xF),
        ]
        for val, maxv in bounds:
            if not (0 <= val <= maxv):
                raise ValueError(f"Value {val} out of range [0, {maxv}]")

    # ---------- 内部辅助: 打包/解包 ----------
    def _pack_int(self) -> int:
        # func_req = 1 task + 1 out_set + 11 input_idx + 13 output_idx = 26 bit
        func_req = ((self.task_bit << 25)
                    | (self.output_set << 24)
                    | (self.input_idx << 13)
                    | self.output_idx)
        parts = [
            (self.prefix, 24), (self.type_code, 8),
            (self.model_series, 8), (self.model_version, 8),
            (func_req, 26),
            (self.ttft_level, 4), (self.tpot_level, 4),
            (self.loc1, 4), (self.loc2, 6),
            (self.session_id, 32),
            (self.reserved, 4),
        ]
        val = 0
        for v, bits in parts:
            val = (val << bits) | (v & ((1 << bits) - 1))
        return val

    def _pack_bytes(self) -> bytes:
        return self._pack_int().to_bytes(16, byteorder='big')

    @classmethod
    def _from_int(cls, value: int) -> "InferenceIdentifier":
        off = 0
        prefix = (value >> (128 - 24)) & 0xFFFFFF
        off += 24
        type_code = (value >> (128 - off - 8)) & 0xFF
        off += 8
        model_series = (value >> (128 - off - 8)) & 0xFF
        off += 8
        model_version = (value >> (128 - off - 8)) & 0xFF
        off += 8
        func_req = (value >> (128 - off - 26)) & 0x3FFFFFF
        off += 26
        ttft_level = (value >> (128 - off - 4)) & 0xF
        off += 4
        tpot_level = (value >> (128 - off - 4)) & 0xF
        off += 4
        loc1 = (value >> (128 - off - 4)) & 0xF
        off += 4
        loc2 = (value >> (128 - off - 6)) & 0x3F
        off += 6
        session_id = (value >> (128 - off - 32)) & 0xFFFFFFFF
        off += 32
        reserved = (value >> (128 - off - 4)) & 0xF
        return cls(
            prefix=prefix, type_code=type_code,
            model_series=model_series, model_version=model_version,
            task_bit=(func_req >> 25) & 0x1,
            output_set=(func_req >> 24) & 0x1,
            input_idx=(func_req >> 13) & 0x7FF,
            output_idx=func_req & 0x1FFF,
            ttft_level=ttft_level, tpot_level=tpot_level,
            loc1=loc1, loc2=loc2,
            session_id=session_id, reserved=reserved
        )

    @classmethod
    def _from_bytes(cls, data: bytes) -> "InferenceIdentifier":
        if len(data) != 16:
            raise ValueError("Must be exactly 16 bytes")
        return cls._from_int(int.from_bytes(data, byteorder='big'))

    # ============================================================
    # 核心公开方法 (仅此三个)
    # ============================================================

    @classmethod
    def from_display_string(cls, s: str) -> "InferenceIdentifier":
        """从显示字符串解析回标识类实例（支持带冒号或不带冒号）"""
        clean = s.replace(':', '')
        if len(clean) != 32:
            raise ValueError(f"Expected 32 hex chars, got {len(clean)}")
        return cls._from_bytes(bytes.fromhex(clean))

    def to_display_string(self, with_colon: bool = True) -> str:
        """生成标识的显示字符串（带冒号IPv6风格或不带）"""
        hex_str = self._pack_bytes().hex()
        if not with_colon:
            return hex_str
        return ':'.join(hex_str[i:i+4] for i in range(0, 32, 4))

    @classmethod
    def from_semantic(
        cls,
        model_name: str,
        task_type: str,          # "chat/completions" 或 "completions"
        input_len: int,
        expected_len: int,
        user_ip: str,            # IPv4
        session_id: int,
        ttft_ms: int = 1500,
        tpot_ms: int = 40,
        model_map: Optional[Dict[str, tuple]] = None,
        ttft_map: Optional[Dict[int, int]] = None,
        tpot_map: Optional[Dict[int, int]] = None,
    ) -> "InferenceIdentifier":
        model_map = model_map or MODEL_MAP
        ttft_map = ttft_map or TTFT_MAP
        tpot_map = tpot_map or TPOT_MAP

        if model_name not in model_map:
            raise ValueError(f"Unknown model: {model_name}")
        series, version = model_map[model_name]

        task_bit = 0 if task_type == "chat/completions" else 1
        # 8 token/档（1~16384，误差 ±8）
        input_idx = min(max(input_len - 1, 0) // 8, 2047) if input_len > 0 else 0
        # 1 token/档（1~8192，精确）；expected_len<=0 表示用户未设定输出长度
        output_set = 1 if expected_len and expected_len > 0 else 0
        output_idx = min(max(expected_len, 1) - 1, 8191) if output_set else 0
        ttft_level = ttft_map.get(ttft_ms, 0)
        tpot_level = tpot_map.get(tpot_ms, 0)

        parts = list(map(int, user_ip.split('.')))
        ip_int = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]
        loc1 = (ip_int >> 16) & 0x0F   # 4 bit
        loc2 = (ip_int >> 10) & 0x3F   # 6 bit

        return cls(
            model_series=series,
            model_version=version,
            task_bit=task_bit,
            output_set=output_set,
            input_idx=input_idx,
            output_idx=output_idx,
            ttft_level=ttft_level,
            tpot_level=tpot_level,
            loc1=loc1,
            loc2=loc2,
            session_id=session_id,
            reserved=0
        )

    # ---------- token 数反解 ----------
    def decode_input_tokens(self) -> int:
        """input_idx → 真实 token 数（区间上界，误差 ±8）"""
        return self.input_idx * 8 + 8

    def decode_output_tokens(self) -> int:
        """output_idx → token 数（精确，仅当 output_set=1 时有意义）"""
        return self.output_idx + 1

    def effective_output_tokens(self, default_tokens: int = 256) -> int:
        """调度计算实际使用的输出 token 数：用户设定则反解，否则用默认值"""
        return self.decode_output_tokens() if self.output_set else int(default_tokens)

# ---------- 日志配置 ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vllm-client")

# ---------- 全局配置 ----------
AIOHTTP_TIMEOUT = 60.0  # 下游请求超时时间（秒）
# 加载一次 tokenizer（GLOBAL）
try:
    from transformers import AutoTokenizer
    _tokenizer = AutoTokenizer.from_pretrained("/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", trust_remote_code=True)
except Exception as e:
    logger.warning("AutoTokenizer.from_pretrained failed due to %s", str(e))
    _tokenizer = None

# ---------- 提供的转发函数 ----------
async def forward_request(
    url: str,
    data: dict,
    use_chunked: bool = True,
    extra_headers: Optional[dict] = None
) -> AsyncGenerator[bytes, None]:
    """
    将请求以 HTTP POST 方式转发到下游（例如 vLLM 实例），并以异步流的形式返回响应内容。
    """
    timeout = aiohttp.ClientTimeout(total=AIOHTTP_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"
        }
        if extra_headers:
            headers.update(extra_headers)

        try:
            async with session.post(url=url, json=data, headers=headers) as response:
                if 200 <= response.status < 300 or 400 <= response.status < 500:
                    if use_chunked:
                        async for chunk_bytes in response.content.iter_chunked(1024):
                            yield chunk_bytes
                    else:
                        content = await response.read()
                        yield content
                else:
                    error_content = await response.text()
                    try:
                        error_content = json.loads(error_content)
                    except json.JSONDecodeError:
                        pass
                    logger.error("Request failed with status %s: %s", response.status, error_content)
                    raise HTTPException(
                        status_code=response.status,
                        detail=f"Request failed with status {response.status}: {error_content}",
                    )
        except aiohttp.ClientError as e:
            logger.error("ClientError occurred: %s", str(e))
            raise HTTPException(
                status_code=502,
                detail="Bad Gateway: Error communicating with upstream server.",
            ) from e
        except Exception as e:
            logger.error("Unexpected error: %s", str(e))
            raise HTTPException(status_code=500, detail=str(e)) from e

# ---------- Token 估算函数 ----------
def count_tokens(text: str) -> int:
    """快速计算字符串的 token 数量（复用全局 tokenizer）"""
    if _tokenizer:
        tokens = _tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    else:
        return max(1, len(text) // 4)

def estimate_input_tokens(messages: List[Dict[str, str]]) -> int:
    """估算消息列表的总 token 数（只对 content 求和）"""
    total = 0
    for msg in messages:
        total += count_tokens(msg.get("content", ""))
    return total

# ---------- 性能指标计算函数 ----------
def calculate_metrics(
    start_time: float,
    first_token_time: Optional[float],
    end_time: float,
    input_tokens: int,
    output_tokens: int,
) -> Dict[str, Any]:
    """计算 TTFT, TPOT（单位 ms）并返回 token 数"""
    total_time = end_time - start_time
    ttft = (first_token_time - start_time) if first_token_time else total_time
    output_time = (end_time - first_token_time) if first_token_time else total_time
    tpot = output_time / output_tokens if output_tokens > 0 else 0.0

    return {
        "ttft_ms": round(ttft * 1000, 2),
        "tpot_ms": round(tpot * 1000, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }

# ---------- FastAPI 应用 ----------
app = FastAPI(title="vLLM Client")
static_dir = Path(__file__).parent
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 对话历史存储
conversations: Dict[str, List[Dict]] = {}

def get_history(user_id: str) -> List[Dict]:
    if user_id not in conversations:
        conversations[user_id] = []
    return conversations[user_id]

def add_message(user_id: str, role: str, content: str):
    history = get_history(user_id)
    history.append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().isoformat()
    })
    if len(history) > 50:
        history.pop(0)

def clear_history(user_id: str):
    if user_id in conversations:
        conversations[user_id] = []

# ---------- 路由 ----------
@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_path = static_dir / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    else:
        return HTMLResponse("<h1>Index.html not found</h1>", status_code=404)

@app.post("/api/chat")
async def chat(request: Request):
    """
    聊天接口，接收消息和配置，转发给 vLLM
    支持智算标识功能
    """
    body = await request.json()
    message = body.get("message", "").strip()
    user_id = body.get("user_id", "default")
    config = body.get("config", {})

    if not message:
        raise HTTPException(status_code=400, detail="消息不能为空")

    # ----- 提取配置 -----
    vllm_url = config.get("vllm_url", "").rstrip('/')
    model = config.get("model", "")
    mode = config.get("mode", "chat")          # "chat" 或 "completions"
    stream = config.get("stream", False)

    # 智算标识相关配置
    enable_identifier = config.get("enable_identifier", False)
    user_ip = config.get("user_ip", "127.0.0.1")
    ttft_ms = config.get("ttft_ms", 1500)
    tpot_ms = config.get("tpot_ms", 40)
    session_id = config.get("session_id")
    if session_id is None:
        session_id = random.randint(0, 0xFFFFFFFF)
    else:
        session_id = int(session_id) & 0xFFFFFFFF

    # 生成参数
    temperature = config.get("temperature", 0.7) if config.get("temperature_enabled", False) else 0.7
    top_p = config.get("top_p", 1.0) if config.get("top_p_enabled", False) else 1.0
    max_tokens = config.get("max_tokens", 64) if config.get("max_tokens_enabled", False) else None

    # ----- 构建下游请求 payload -----
    if mode == "chat":
        downstream_url = f"{vllm_url}/v1/chat/completions"
        messages = [{"role": "user", "content": message}]
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream"] = True
        task_type = "chat/completions"
    else:  # completions
        downstream_url = f"{vllm_url}/v1/completions"
        payload = {
            "model": model,
            "prompt": message,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # completions 模式不支持 stream 字段，忽略
        task_type = "completions"

    # 添加 top_p 如果启用
    if config.get("top_p_enabled", False):
        payload["top_p"] = top_p

    # ----- 计算输入 token 数 -----
    if mode == "chat":
        input_tokens = estimate_input_tokens(messages)
    else:
        input_tokens = count_tokens(message)

    # ----- 构建自定义请求头（智算标识） -----
    extra_headers = {}
    if enable_identifier:
        try:
            ident = InferenceIdentifier.from_semantic(
                model_name=model,
                task_type=task_type,
                input_len=input_tokens,
                expected_len=max_tokens or 0,
                user_ip=user_ip,
                session_id=session_id,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
            )
            identifier_hex = ident.to_display_string(with_colon=True)
            extra_headers["X-User-IP"] = user_ip
            extra_headers["X-Identifier"] = identifier_hex
        except Exception as e:
            logger.error(f"生成智算标识失败: {e}")
            # 失败时继续，不带标识头

    # 记录用户消息
    add_message(user_id, "user", message)

    start_time = time.time()
    first_token_time = None
    output_tokens = 0

    # ----- 流式响应 -----
    if stream:
        async def generate():
            nonlocal first_token_time, output_tokens
            full_content = ""
            usage = None

            try:
                async for chunk_bytes in forward_request(
                    url=downstream_url,
                    data=payload,
                    use_chunked=True,
                    extra_headers=extra_headers
                ):
                    if first_token_time is None:
                        first_token_time = time.time()

                    chunk_str = chunk_bytes.decode("utf-8", errors="ignore")
                    for line in chunk_str.splitlines():
                        if line.startswith("data:"):
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                continue
                            try:
                                data_obj = json.loads(data_str)
                                if mode == "chat":
                                    if "choices" in data_obj and data_obj["choices"]:
                                        delta = data_obj["choices"][0].get("delta", {})
                                        content_piece = delta.get("content", "")
                                        if content_piece:
                                            full_content += content_piece
                                            yield f"data: {json.dumps({'type': 'chunk', 'content': content_piece})}\n\n"
                                else:
                                    if "choices" in data_obj and data_obj["choices"]:
                                        text_piece = data_obj["choices"][0].get("text", "")
                                        if text_piece:
                                            full_content += text_piece
                                            yield f"data: {json.dumps({'type': 'chunk', 'content': text_piece})}\n\n"
                                if "usage" in data_obj:
                                    usage = data_obj["usage"]
                            except json.JSONDecodeError:
                                pass

                # 获取 token 数
                if usage:
                    input_tokens = usage.get("prompt_tokens", input_tokens)
                    output_tokens = usage.get("completion_tokens", 0)
                else:
                    output_tokens = count_tokens(full_content)

                end_time = time.time()
                metrics = calculate_metrics(
                    start_time=start_time,
                    first_token_time=first_token_time,
                    end_time=end_time,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
                if full_content:
                    add_message(user_id, "assistant", full_content)

                yield f"data: {json.dumps({'type': 'metrics', 'metrics': metrics})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            except Exception as e:
                logger.error(f"Streaming error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )

    # ----- 非流式 -----
    else:
        full_response_bytes = b""
        async for chunk in forward_request(
            url=downstream_url,
            data=payload,
            use_chunked=False,
            extra_headers=extra_headers
        ):
            full_response_bytes = chunk

        end_time = time.time()
        response_text = full_response_bytes.decode("utf-8", errors="ignore")

        try:
            resp_json = json.loads(response_text)
            if mode == "chat":
                response_content = resp_json["choices"][0]["message"]["content"]
            else:
                response_content = resp_json["choices"][0]["text"]
            usage = resp_json.get("usage", {})
            input_tokens = usage.get("prompt_tokens", input_tokens)
            output_tokens = usage.get("completion_tokens", 0)
        except Exception as e:
            logger.error(f"Parse response error: {e}")
            response_content = response_text
            output_tokens = count_tokens(response_content)

        metrics = calculate_metrics(
            start_time=start_time,
            first_token_time=None,
            end_time=end_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        add_message(user_id, "assistant", response_content)

        return JSONResponse(content={
            "response": response_content,
            "metrics": metrics,
            "streaming": False
        })

@app.get("/api/history")
async def get_history_api(user_id: str = "default"):
    history = get_history(user_id)
    return JSONResponse(content={"history": history})

@app.post("/api/clear_history")
async def clear_history_api(request: Request):
    body = await request.json()
    user_id = body.get("user_id", "default")
    clear_history(user_id)
    return JSONResponse(content={"success": True})

# ---------- 启动入口 ----------
if __name__ == "__main__":
    import uvicorn
    print("=== vLLM Client Web UI ===")
    print("访问地址: http://127.0.0.1:5050")
    uvicorn.run(app, host="127.0.0.1", port=5050)