# ============================================================
# stress_test.py
# FlexPD 压力测试脚本
# 基于 client/test.py，支持两种模式：自建标识 / 不建标识
# 测量 TTFT、TPOT、总生成时间、输出 token 数
# ============================================================

import asyncio
import aiohttp
import time
import json
import random
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from common.schemas.identifier import InferenceIdentifier
from common.schemas.identifier_config import MODEL_MAP, TTFT_MAP, TPOT_MAP
from common.utils.token_utils import estimate_input_len


# ============================================================
# 全局配置（直接修改这里的参数）
# ============================================================

# --- 目标网关 ---
GATEWAY_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL_NAME = "DeepSeek-R1-Distill-Qwen-7B"

# --- 测试模式 ---
# "with_identifier"    : 自己构建标识头携带发送（每次 session_id 不同，标识不同）
# "without_identifier" : 不构建标识，交给用户侧网关
MODE = "with_identifier"

# --- 请求配置 ---
NUM_REQUESTS = 50          # 总请求数
MAX_CONCURRENCY = 10        # 最大并发数
STREAM = True              # 是否流式（TTFT/TPOT 精确测量需要流式）
TEMPERATURE = 0.7          # 采样温度
MAX_TOKENS_MIN = 50        # max_tokens 最小值
MAX_TOKENS_MAX = 300       # max_tokens 最大值

# --- Prompt 生成配置（字符数，中文约 2 字符/token）---
SYSTEM_PROMPT = "You are a helpful assistant."
PROMPT_MIN_LEN = 10        # prompt 最小字符数
PROMPT_MAX_LEN = 500       # prompt 最大字符数

# --- 标识配置（仅 MODE="with_identifier" 时使用）---
USER_IP = "127.0.0.1"
TTFT_MS = 1500             # 标识中的 TTFT 约束
TPOT_MS = 40               # 标识中的 TPOT 约束

# --- 日志配置 ---
LOG_LEVEL = logging.INFO   # 设为 logging.DEBUG 可看更多细节


# ============================================================
# Prompt 随机生成
# ============================================================

PROMPT_TOPICS = [
    "北京", "上海", "人工智能", "量子计算", "气候变化",
    "区块链", "5G技术", "太空探索", "基因编辑", "新能源",
    "中国历史", "哲学思考", "经济学原理", "心理学", "文学创作",
    "机器学习", "深度学习", "操作系统", "数据库", "网络安全",
    "大数据", "云计算", "物联网", "自动驾驶", "机器人",
    "唐诗宋词", "儒家思想", "市场经济", "国际贸易", "环境保护",
]

PROMPT_TEMPLATES = [
    "请详细介绍一下{topic}。",
    "关于{topic}，请从多个角度进行深入分析。",
    "请解释{topic}的核心概念和实际应用。",
    "请写一段关于{topic}的详细描述。",
    "{topic}的发展历史和未来趋势是什么？请详细说明。",
    "请比较{topic}与其他相关概念的异同。",
    "为什么{topic}很重要？请给出具体的理由。",
    "请举例说明{topic}在现实生活中的应用。",
]


def generate_prompt() -> str:
    """随机生成指定长度范围的 prompt"""
    target_len = random.randint(PROMPT_MIN_LEN, PROMPT_MAX_LEN)
    topic = random.choice(PROMPT_TOPICS)
    template = random.choice(PROMPT_TEMPLATES).format(topic=topic)
    # 若目标长度较大，追加相关问题使 prompt 更自然
    while len(template) < target_len:
        extra = random.choice(PROMPT_TOPICS)
        template += f" 另外，也请谈谈{extra}与{topic}之间的联系。"
    return template[:target_len]


def generate_messages() -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": generate_prompt()},
    ]


# ============================================================
# 单个请求的发送与测量
# ============================================================

async def send_one_request(
    session: aiohttp.ClientSession,
    request_id: int,
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    """发送一个请求并测量 TTFT / TPOT"""
    async with semaphore:
        messages = generate_messages()
        max_tokens = random.randint(MAX_TOKENS_MIN, MAX_TOKENS_MAX)
        prompt_len = len(messages[1]["content"])

        payload: Dict[str, Any] = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": STREAM,
            "temperature": TEMPERATURE,
            "max_tokens": max_tokens,
        }

        headers: Dict[str, str] = {
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'dummy')}",
        }

        if MODE == "with_identifier":
            # 每次请求使用随机 session_id，确保标识不完全相同
            session_id = random.randint(1, 0xFFFFFFFF)
            input_len = estimate_input_len(messages, method="chars_div_2")
            ident = InferenceIdentifier.from_semantic(
                model_name=MODEL_NAME,
                task_type="chat/completions",
                input_len=max(input_len, 1),
                expected_len=max_tokens,
                user_ip=USER_IP,
                session_id=session_id,
                ttft_ms=TTFT_MS,
                tpot_ms=TPOT_MS,
                model_map=MODEL_MAP,
                ttft_map=TTFT_MAP,
                tpot_map=TPOT_MAP,
            )
            identifier_hex = ident.to_display_string(with_colon=True)
            headers["X-User-IP"] = USER_IP
            headers["X-Identifier"] = identifier_hex

        result: Dict[str, Any] = {
            "request_id": request_id,
            "mode": MODE,
            "prompt_len": prompt_len,
            "max_tokens": max_tokens,
            "status": "pending",
            "ttft_ms": None,
            "tpot_ms": None,
            "total_time_ms": None,
            "output_tokens": 0,
            "error": None,
        }

        start_time = time.perf_counter()
        first_token_time: Any = None
        last_token_time: Any = None
        token_count = 0

        try:
            async with session.post(GATEWAY_URL, json=payload, headers=headers) as response:
                if response.status != 200:
                    body = await response.text()
                    result["status"] = "error"
                    result["error"] = f"HTTP {response.status}: {body[:200]}"
                    return result

                if STREAM:
                    # 流式模式：解析 SSE 数据，逐 token 记录时间
                    buffer = ""
                    async for raw_chunk in response.content:
                        buffer += raw_chunk.decode("utf-8", errors="replace")
                        while "\n" in buffer:
                            line, buffer = buffer.split("\n", 1)
                            line = line.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                continue
                            try:
                                data = json.loads(data_str)
                                choices = data.get("choices", [])
                                if choices:
                                    delta = choices[0].get("delta", {})
                                    content = delta.get("content", "")
                                    if content:
                                        now = time.perf_counter()
                                        if first_token_time is None:
                                            first_token_time = now
                                        last_token_time = now
                                        token_count += 1
                            except json.JSONDecodeError:
                                pass
                else:
                    # 非流式模式：一次性读取，粗略估算
                    body = await response.read()
                    last_token_time = time.perf_counter()
                    try:
                        data = json.loads(body)
                        choices = data.get("choices", [])
                        if choices:
                            msg = choices[0].get("message", {})
                            content = msg.get("content", "")
                            token_count = max(1, len(content) // 2)
                            first_token_time = start_time
                    except json.JSONDecodeError:
                        pass

            end_time = time.perf_counter()

            if first_token_time is not None:
                result["ttft_ms"] = (first_token_time - start_time) * 1000
                result["total_time_ms"] = (end_time - start_time) * 1000
                result["output_tokens"] = token_count
                if token_count > 1 and last_token_time is not None:
                    result["tpot_ms"] = (last_token_time - first_token_time) / (token_count - 1) * 1000
                result["status"] = "success"
            else:
                result["status"] = "error"
                result["error"] = "No tokens received"

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        return result


# ============================================================
# 主函数
# ============================================================

async def main():
    logging.basicConfig(level=LOG_LEVEL, format="[%(asctime)s] %(levelname)s - %(message)s")
    logger = logging.getLogger("stress_test")

    logger.info("=" * 60)
    logger.info("FlexPD Stress Test")
    logger.info("=" * 60)
    logger.info(f"Mode:        {MODE}")
    logger.info(f"Gateway:     {GATEWAY_URL}")
    logger.info(f"Requests:    {NUM_REQUESTS}")
    logger.info(f"Concurrency: {MAX_CONCURRENCY}")
    logger.info(f"Stream:      {STREAM}")
    logger.info(f"Max tokens:  {MAX_TOKENS_MIN}~{MAX_TOKENS_MAX}")
    logger.info(f"Prompt len:  {PROMPT_MIN_LEN}~{PROMPT_MAX_LEN} chars")
    logger.info("=" * 60)

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENCY)

    wall_start = time.perf_counter()

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [send_one_request(session, i, semaphore) for i in range(NUM_REQUESTS)]
        results = await asyncio.gather(*tasks)

    wall_end = time.perf_counter()
    wall_time = wall_end - wall_start

    # ---- 统计 ----
    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] != "success"]

    logger.info("")
    logger.info("=" * 60)
    logger.info("Per-Request Summary")
    logger.info("=" * 60)
    header = f"{'ID':>4} {'Status':>7} {'Prompt':>6} {'Tokens':>6} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'Total(ms)':>10}"
    logger.info(header)
    logger.info("-" * len(header))
    for r in results:
        status = "OK" if r["status"] == "success" else "FAIL"
        ttft = f"{r['ttft_ms']:.1f}" if r["ttft_ms"] is not None else "-"
        tpot = f"{r['tpot_ms']:.1f}" if r["tpot_ms"] is not None else "-"
        total = f"{r['total_time_ms']:.1f}" if r["total_time_ms"] is not None else "-"
        logger.info(f"{r['request_id']:>4} {status:>7} {r['prompt_len']:>6} {r['output_tokens']:>6} {ttft:>10} {tpot:>10} {total:>10}")

    logger.info("")
    logger.info("=" * 60)
    logger.info("Aggregate Statistics")
    logger.info("=" * 60)
    logger.info(f"Total requests:  {len(results)}")
    logger.info(f"Success:         {len(success)}")
    logger.info(f"Failed:          {len(failed)}")
    logger.info(f"Wall time:       {wall_time:.2f}s")
    if success:
        throughput = len(success) / wall_time if wall_time > 0 else 0
        logger.info(f"Throughput:      {throughput:.2f} req/s")

    if success:
        ttfts = [r["ttft_ms"] for r in success if r["ttft_ms"] is not None]
        tpots = [r["tpot_ms"] for r in success if r["tpot_ms"] is not None]
        totals = [r["total_time_ms"] for r in success if r["total_time_ms"] is not None]
        tokens = [r["output_tokens"] for r in success]

        def stats_line(name, vals):
            if not vals:
                return f"  {name}: no data"
            return (f"  {name:<16} min={min(vals):>8.1f}  max={max(vals):>8.1f}  "
                    f"avg={sum(vals)/len(vals):>8.1f}  p50={sorted(vals)[len(vals)//2]:>8.1f}")

        logger.info("")
        logger.info("--- TTFT (ms) ---")
        logger.info(stats_line("TTFT", ttfts))
        if tpots:
            logger.info("")
            logger.info("--- TPOT (ms) ---")
            logger.info(stats_line("TPOT", tpots))
        logger.info("")
        logger.info("--- Total Time (ms) ---")
        logger.info(stats_line("Total", totals))
        logger.info("")
        logger.info("--- Output Tokens ---")
        logger.info(stats_line("Tokens", [float(t) for t in tokens]))

    if failed:
        logger.info("")
        logger.info("--- Failed Requests ---")
        for r in failed:
            logger.info(f"  #{r['request_id']}: {r['error']}")

    logger.info("")
    logger.info("=" * 60)
    logger.info("Done.")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
