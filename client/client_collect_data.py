#!/usr/bin/env python3
"""
Direct benchmark with per-stage timing and token length filtering.
Supports both STREAM mode (TTFT/TPOT) and E2E mode (full response latency).

[Data / PPO / AWR] 已集成训练反馈：
  - 每次请求完成后回传完整客户端结果给控制器
  - 回传字段：ttft、tpot、真实 token 数、当前 QPS、
              query_id（请求编号）、round_id（全局批次编号）、
              prompt_num（这批总数）、
              status、stage_*、num_output_tokens、error
  - 生产环境把 CONFIG["ENABLE_REWARD_FEEDBACK"] 设为 False

[画图开关]
  - CONFIG["ENABLE_PLOTS"] = True  -> 生成 SLO/goodput/CDF 图
  - CONFIG["ENABLE_PLOTS"] = False -> 跳过所有画图

Usage:
  python3 client_collect.py
"""

import asyncio
import random
import time
import json
import csv
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import aiohttp
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from common.schemas.identifier import InferenceIdentifier
from common.schemas.identifier_config import MODEL_MAP, TTFT_MAP, TPOT_MAP

# ==================== Configuration ====================
CONFIG = {
    "CONTROLLER_HOST": "127.0.0.1",
    "CONTROLLER_PORT": 50052,

    "MODEL": "DeepSeek-R1-Distill-Qwen-7B",
    "TOKENIZER_PATH": "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "SHAREGPT_JSON": "/workspace/llm-stack/BurstGPT/example/preprocess_data/shareGPT.json",

    "TRACE_PATH_STREAM": "/workspace/llm-stack/BurstGPT/data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv",
    "TRACE_PATH_E2E": "/workspace/llm-stack/BurstGPT/data/azure_code/AzureLLMInferenceTrace_code_hot_1hour.csv",

    "TRACE_OFFSET": 0,

    "MIN_INPUT_TOKENS": 1,
    "MAX_INPUT_TOKENS": 99999,
    "MIN_OUTPUT_TOKENS": 1,
    "MAX_OUTPUT_TOKENS": 99999,

    "MIN_QPS": 6.0,
    "MAX_QPS": 6.0,
    "QPS_STEP": 1.0,
    "PROMPT_NUM": 10000,
    "NUM_RUNS": 30,
    "REQUEST_TIMEOUT": 120.0,

    "TTFT_SLO": 6.0,
    "TPOT_SLO_MS": 20.0,
    "E2E_SLO": 25.0,

    "E2E_MODE": False,
    "SAVE_RAW_DATA": False,

    "ENABLE_REWARD_FEEDBACK": True,
    "FEEDBACK_TIMEOUT": 10.0,

    "ENABLE_PLOTS": True,

    "OUTPUT_DIR": "test_data",
}


# ==================== JSON 清洗 ====================
def _sanitize_for_json(obj):
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return str(obj)


# ==================== 反馈函数 ====================
async def _send_reward_feedback(
    session: aiohttp.ClientSession,
    user_ip: str,
    ttft: Optional[float],
    tpot: Optional[float],
    trace_input_tokens: Optional[int] = None,
    trace_output_tokens: Optional[int] = None,
    current_qps: Optional[float] = None,
    extra_meta: Optional[dict] = None,
    client_result: Optional[dict] = None,
    query_id: Optional[int] = None,          # ★ 新增
    round_id: Optional[int] = None,          # ★ 新增
    prompt_num: Optional[int] = None,        # ★ 新增
) -> bool:
    """把 TTFT/TPOT、trace 细节、完整客户端结果、请求/批次信息回传给控制器。

    新增字段：
        query_id:  这次 run 内的请求编号（0 ~ prompt_num-1）
        round_id:  全局批次编号（跨 QPS、跨 run，从 1 开始递增）
        prompt_num: 这批的请求总数
    """
    url = "http://{}:{}/v1/drl/reward".format(
        CONFIG['CONTROLLER_HOST'], CONFIG['CONTROLLER_PORT']
    )

    sanitized_result = None
    if client_result is not None:
        sanitized_result = _sanitize_for_json(client_result)

    payload = {
        "user_ip": user_ip,
        "ttft": float(ttft) if ttft is not None else 999.0,
        "tpot": float(tpot) if tpot is not None else 999.0,
        "trace_input_tokens": int(trace_input_tokens) if trace_input_tokens is not None else None,
        "trace_output_tokens": int(trace_output_tokens) if trace_output_tokens is not None else None,
        "current_qps": float(current_qps) if current_qps is not None else None,
        "extra_meta": extra_meta if extra_meta is not None else None,
        "client_result": sanitized_result,
        # ★ 新增三个字段
        "query_id": int(query_id) if query_id is not None else None,
        "round_id": int(round_id) if round_id is not None else None,
        "prompt_num": int(prompt_num) if prompt_num is not None else None,
    }
    try:
        async with session.post(
            url, json=payload,
            timeout=aiohttp.ClientTimeout(total=CONFIG["FEEDBACK_TIMEOUT"]),
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


async def _send_with_feedback(session, **kwargs):
    """包装 send_one_request_timed，请求完成后回传完整反馈。

    query_id / round_id / prompt_num 是回传专用字段，
    需要 pop 出来，不传给底层的 send_one_request_timed。
    """
    # ★ 先 pop 出回传专用字段
    query_id = kwargs.pop("query_id", None)
    round_id = kwargs.pop("round_id", None)
    prompt_num = kwargs.pop("prompt_num", None)

    result = await send_one_request_timed(session=session, **kwargs)

    if CONFIG["ENABLE_REWARD_FEEDBACK"]:
        if not kwargs.get("e2e_mode", False):
            try:
                trace_in = kwargs.get("input_len")
                trace_out = kwargs.get("max_tokens")
                qps_val = kwargs.get("current_qps")

                extra_meta = {
                    "region": kwargs.get("region"),
                }

                await _send_reward_feedback(
                    session=session,
                    user_ip=kwargs["user_ip"],
                    ttft=result.get("ttft_s"),
                    tpot=result.get("tpot_ms"),
                    trace_input_tokens=trace_in,
                    trace_output_tokens=trace_out,
                    current_qps=qps_val,
                    extra_meta=extra_meta,
                    client_result=result,
                    query_id=query_id,          # ★ 传递
                    round_id=round_id,          # ★ 传递
                    prompt_num=prompt_num,      # ★ 传递
                )
            except Exception:
                pass
    return result


# ==================== Data Loading with Filtering ====================
def load_trace(trace_path, offset=0, prompt_num=None, scale=1.0,
               min_input=0, max_input=100000, min_output=0, max_output=100000):
    df = pd.read_csv(trace_path)
    df.columns = df.columns.str.strip()
    if {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}.issubset(df.columns):
        df = df.rename(columns={
            "TIMESTAMP": "Timestamp",
            "ContextTokens": "Request tokens",
            "GeneratedTokens": "Response tokens",
        })
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["Timestamp", "Request tokens", "Response tokens"]).copy()
        df = df.sort_values("Timestamp").reset_index(drop=True)
        start_time = df["Timestamp"].iloc[0]
        df["Timestamp"] = (df["Timestamp"] - start_time).dt.total_seconds()
    else:
        raise ValueError("Unsupported format")
    df["Request tokens"] = pd.to_numeric(df["Request tokens"], errors="coerce").clip(lower=1).astype(int)
    df["Response tokens"] = pd.to_numeric(df["Response tokens"], errors="coerce").clip(lower=1).astype(int)
    df = df.dropna().sort_values("Timestamp").reset_index(drop=True)

    if offset > 0:
        if offset >= len(df):
            print("offset({}) exceeds total rows({}), starting from 0".format(offset, len(df)))
            offset = 0
        else:
            df = df.iloc[offset:].reset_index(drop=True)
            print("Skipped first {} records, remaining {}".format(offset, len(df)))

    original_len = len(df)
    df = df[
        (df["Request tokens"] >= min_input) &
        (df["Request tokens"] <= max_input) &
        (df["Response tokens"] >= min_output) &
        (df["Response tokens"] <= max_output)
        ]
    filtered_len = len(df)
    if filtered_len < original_len:
        print("Filtered by token length: {} -> {} records kept".format(original_len, filtered_len))
        print("   (input: {}-{}, output: {}-{})".format(min_input, max_input, min_output, max_output))

    if filtered_len == 0:
        raise ValueError("No records match the token length filter. Please widen the range.")

    df["Timestamp"] = df["Timestamp"] / scale

    if prompt_num and prompt_num > 0:
        df = df.head(prompt_num)

    df = df.reset_index(drop=True)
    print("Trace loaded: {} records (offset={}, filtered)".format(len(df), offset))
    return df


def load_prompt_pool(sharegpt_json_path):
    with open(sharegpt_json_path, "r") as f:
        data = json.load(f)
    inputs = []
    for idx, item in data.items():
        inputs.append((item["prompt"], item["len_prompt"], item["len_output"]))
    inputs.sort(key=lambda x: (x[1], x[2]))
    print("Prompt pool loaded: {} entries".format(len(inputs)))
    return inputs


def get_next_request(trace, query_id, prompt_pool, qps, query_time):
    if query_id < len(trace):
        target_in_tokens = int(trace.at[query_id, "Request tokens"])
        target_out_tokens = int(trace.at[query_id, "Response tokens"])
    else:
        target_in_tokens = int(trace.at[query_id % len(trace), "Request tokens"])
        target_out_tokens = int(trace.at[query_id % len(trace), "Response tokens"])

    best_idx = 0
    best_diff = float("inf")
    for i, (_, in_len, out_len) in enumerate(prompt_pool):
        diff = abs(in_len - target_in_tokens) + abs(out_len - target_out_tokens)
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    prompt_text = prompt_pool[best_idx][0]

    query_time += 1.0 / qps
    return prompt_text, target_in_tokens, target_out_tokens, query_time


# ==================== Unique IP Generator ====================
import time as _time

_process_start_ts = int(_time.time())
_request_counter = 0


def generate_user_ip():
    global _request_counter
    _request_counter += 1
    c = _request_counter
    return "10.{}.{}.{}".format(c & 0xFF, _process_start_ts & 0xFF, (c >> 8) & 0xFF)


# ==================== Identifier Builder ====================
def build_identifier(
        model: str,
        input_len: int,
        output_len: int,
        user_ip: str,
        session_id: int,
        region: int = 4,
) -> str:
    ident = InferenceIdentifier.from_semantic(
        model_name=model,
        task_type="chat/completions",
        input_len=max(input_len, 1),
        expected_len=output_len,
        user_ip=user_ip,
        session_id=session_id,
        region=region,
        model_map=MODEL_MAP,
        ttft_map=TTFT_MAP,
        tpot_map=TPOT_MAP,
    )
    return ident.to_display_string(with_colon=True)


# ==================== Core: Send with Per-Stage Timing ====================
async def query_controller_timed(session, identifier_hex: str, user_ip: str, timeout: float = 10.0) -> Tuple[dict, float]:
    controller_url = "http://{}:{}/v1/route".format(
        CONFIG['CONTROLLER_HOST'], CONFIG['CONTROLLER_PORT']
    )
    payload = {
        "identifier": identifier_hex,
        "user_ip": user_ip,
    }
    t0 = time.time()
    try:
        async with session.post(controller_url, json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError("Controller error {}: {}".format(resp.status, error_text))
            result = await resp.json()
            elapsed = time.time() - t0
            return result, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        raise RuntimeError("Controller query failed: {}".format(e)) from e


async def send_one_request_timed(
        session,
        model: str,
        prompt: str,
        max_tokens: int,
        input_len: int,
        absolute_offset: float,
        user_ip: str,
        tokenizer,
        timeout: float = 120.0,
        region: int = 4,
        e2e_mode: bool = False,
        current_qps: Optional[float] = None,
) -> dict:
    await asyncio.sleep(absolute_offset)

    t_start = time.time()

    t_build_start = time.time()
    session_id = int(time.time() * 1000) % 0xFFFFFFFF
    try:
        identifier_hex = build_identifier(
            model=model,
            input_len=input_len,
            output_len=max_tokens,
            user_ip=user_ip,
            session_id=session_id,
            region=region,
        )
    except Exception as e:
        return {
            "status": "build_error",
            "ttft_s": None,
            "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": time.time() - t_build_start,
            "stage_controller_s": None,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": "Build identifier: {}".format(e),
            "user_ip": user_ip,
            "identifier": None,
        }
    t_build_end = time.time()
    stage_build_s = t_build_end - t_build_start

    t_controller_start = time.time()
    try:
        route_result, controller_elapsed = await query_controller_timed(session, identifier_hex, user_ip)
        t_controller_end = time.time()
        stage_controller_s = t_controller_end - t_controller_start
    except Exception as e:
        return {
            "status": "controller_error",
            "ttft_s": None,
            "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": time.time() - t_controller_start,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": "Controller: {}".format(e),
            "user_ip": user_ip,
            "identifier": identifier_hex,
        }

    prefill_ip = route_result.get("target_prefill_ip")
    prefill_port = route_result.get("target_prefill_port")
    if not prefill_ip or not prefill_port:
        return {
            "status": "no_route",
            "ttft_s": None,
            "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": "No route: {}".format(route_result),
            "user_ip": user_ip,
            "identifier": identifier_hex,
        }

    unique_prefix = "[{}_{}] ".format(int(time.time() * 1000000), random.randint(1000, 9999))
    modified_prompt = unique_prefix + prompt

    if e2e_mode:
        url = "http://{}:{}/v1/completions".format(prefill_ip, prefill_port)
        payload = {
            "model": model,
            "prompt": modified_prompt,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "stream": False,
        }
    else:
        url = "http://{}:{}/v1/chat/completions".format(prefill_ip, prefill_port)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": modified_prompt}],
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
        }

    headers = {
        "X-Identifier": identifier_hex,
        "X-User-IP": user_ip,
    }
    decode_ip = route_result.get("target_decode_ip")
    decode_port = route_result.get("target_decode_port")
    if decode_ip and decode_port:
        headers["X-Decode-IP"] = str(decode_ip)
        headers["X-Decode-Port"] = str(decode_port)
    task_id = route_result.get("task_id")
    if task_id is not None:
        headers["X-Task-Id"] = str(task_id)

    t_prefill_start = time.time()
    full_response_text = ""
    num_output_tokens = 0
    status = "success"
    error_msg = None
    ttft_s = None
    tpot_ms = None
    e2e_s = None
    first_chunk_time = None

    try:
        if e2e_mode:
            async with session.post(
                    url, json=payload, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error",
                        "ttft_s": None, "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": stage_build_s,
                        "stage_controller_s": stage_controller_s,
                        "stage_prefill_s": t_prefill_end - t_prefill_start,
                        "stage_other_s": None,
                        "input_tokens": input_len,
                        "output_tokens": 0,
                        "error": "Prefill HTTP {}: {}".format(resp.status, error_text[:100]),
                        "user_ip": user_ip,
                        "identifier": identifier_hex,
                    }
                response_json = await resp.json()
                if "choices" in response_json and len(response_json["choices"]) > 0:
                    full_response_text = response_json["choices"][0].get("text", "")
                else:
                    full_response_text = ""
            t_prefill_end = time.time()
            total_time = t_prefill_end - t_start
            e2e_s = total_time
            ttft_s = None
            tpot_ms = None
            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))
        else:
            async with session.post(
                    url, json=payload, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error",
                        "ttft_s": None, "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": stage_build_s,
                        "stage_controller_s": stage_controller_s,
                        "stage_prefill_s": t_prefill_end - t_prefill_start,
                        "stage_other_s": None,
                        "input_tokens": input_len,
                        "output_tokens": 0,
                        "error": "Prefill HTTP {}: {}".format(resp.status, error_text[:100]),
                        "user_ip": user_ip,
                        "identifier": identifier_hex,
                    }
                buffer = b""
                first_chunk_received = False
                async for chunk in resp.content.iter_any():
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.strip()
                        if line.startswith(b"data: "):
                            data = line[6:]
                            if data == b"[DONE]":
                                break
                            try:
                                chunk_data = json.loads(data.decode("utf-8"))
                                delta_content = (
                                    chunk_data.get("choices", [{}])[0]
                                    .get("delta", {})
                                    .get("content", "")
                                )
                                if delta_content and not first_chunk_received:
                                    first_chunk_time = time.time() - t_start
                                    first_chunk_received = True
                                full_response_text += delta_content
                            except json.JSONDecodeError:
                                continue
            t_prefill_end = time.time()
            total_time = t_prefill_end - t_start
            e2e_s = total_time
            ttft_s = first_chunk_time if first_chunk_time is not None else None
            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))
            if num_output_tokens > 1 and ttft_s is not None:
                tpot_ms = ((total_time - ttft_s) / (num_output_tokens - 1)) * 1000.0
            else:
                tpot_ms = None

        stage_prefill_s = t_prefill_end - t_prefill_start
        if not e2e_mode and ttft_s is not None:
            stage_other_s = max(0, ttft_s - stage_build_s - stage_controller_s - stage_prefill_s)
        else:
            stage_other_s = None

        return {
            "status": status,
            "ttft_s": ttft_s, "tpot_ms": tpot_ms, "e2e_s": e2e_s,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": stage_prefill_s,
            "stage_other_s": stage_other_s,
            "input_tokens": input_len,
            "output_tokens": num_output_tokens,
            "error": error_msg,
            "user_ip": user_ip,
            "identifier": identifier_hex,
        }

    except asyncio.TimeoutError:
        t_prefill_end = time.time()
        return {
            "status": "timeout",
            "ttft_s": None, "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": "timeout",
            "user_ip": user_ip,
            "identifier": identifier_hex,
        }
    except Exception as e:
        t_prefill_end = time.time()
        return {
            "status": "exception",
            "ttft_s": None, "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": str(e),
            "user_ip": user_ip,
            "identifier": identifier_hex,
        }


# ==================== One Round ====================
async def run_one_round_timed(
        model,
        trace,
        prompt_pool,
        qps,
        num_requests,
        tokenizer,
        timeout,
        region,
        e2e_mode,
        round_id: int = 0,             # ★ 新增：全局批次编号
):
    async with aiohttp.ClientSession() as session:
        tasks = []
        query_time = 0.0

        for i in range(num_requests):
            prompt_text, in_tokens, out_tokens, query_time = get_next_request(
                trace=trace,
                query_id=i,
                prompt_pool=prompt_pool,
                qps=qps,
                query_time=query_time,
            )
            user_ip = generate_user_ip()

            task = asyncio.create_task(
                _send_with_feedback(
                    session=session,
                    model=model,
                    prompt=prompt_text,
                    max_tokens=out_tokens,
                    input_len=in_tokens,
                    absolute_offset=query_time,
                    user_ip=user_ip,
                    tokenizer=tokenizer,
                    timeout=timeout,
                    region=region,
                    e2e_mode=e2e_mode,
                    current_qps=qps,
                    # ★ 新增三个回传字段
                    query_id=i,
                    round_id=round_id,
                    prompt_num=num_requests,
                )
            )
            tasks.append(task)

        round_start = time.time()
        results = await asyncio.gather(*tasks)
        round_duration = time.time() - round_start

    return results, round_duration


# ==================== Metrics ====================
def calculate_metrics(results, ttft_slo, tpot_slo_ms, e2e_slo, round_duration_s, qps, e2e_mode):
    success = [r for r in results if r["status"] == "success"]
    success_count = len(success)

    ttfts = [r["ttft_s"] for r in success if r.get("ttft_s") is not None]
    tpots_ms = [r["tpot_ms"] for r in success if r.get("tpot_ms") is not None]
    e2es = [r["e2e_s"] for r in success if r.get("e2e_s") is not None]

    stage_build = [r["stage_build_s"] for r in success if
                   r.get("ttft_s") is not None and r["stage_build_s"] is not None]
    stage_controller = [r["stage_controller_s"] for r in success if
                        r.get("ttft_s") is not None and r["stage_controller_s"] is not None]
    stage_prefill = [r["stage_prefill_s"] for r in success if
                     r.get("ttft_s") is not None and r["stage_prefill_s"] is not None]
    stage_other = [r["stage_other_s"] for r in success if
                   r.get("ttft_s") is not None and r["stage_other_s"] is not None]

    metrics = {
        "total_requests": len(results),
        "successful": success_count,
        "failed": len(results) - success_count,
        "round_duration_s": round_duration_s,
        "timeout_count": sum(1 for r in results if r["status"] == "timeout"),
        "controller_error_count": sum(1 for r in results if r["status"] == "controller_error"),
        "prefill_error_count": sum(1 for r in results if r["status"] == "prefill_error"),
        "build_error_count": sum(1 for r in results if r["status"] == "build_error"),
        "no_route_count": sum(1 for r in results if r["status"] == "no_route"),
        "avg_stage_build_s": np.mean(stage_build) if stage_build else None,
        "avg_stage_controller_s": np.mean(stage_controller) if stage_controller else None,
        "avg_stage_prefill_s": np.mean(stage_prefill) if stage_prefill else None,
        "avg_stage_other_s": np.mean(stage_other) if stage_other else None,
        "success_rate": success_count / len(results) if results else 0.0,
    }

    if ttfts:
        metrics["avg_ttft_s"] = np.mean(ttfts)
        metrics["p90_ttft_s"] = np.percentile(ttfts, 90)
        metrics["ttft_slo_rate"] = sum(1 for t in ttfts if t <= ttft_slo) / len(ttfts)
    else:
        metrics["avg_ttft_s"] = None
        metrics["p90_ttft_s"] = None
        metrics["ttft_slo_rate"] = 0.0

    if tpots_ms:
        metrics["avg_tpot_ms"] = np.mean(tpots_ms)
        metrics["p90_tpot_ms"] = np.percentile(tpots_ms, 90)
        metrics["tpot_slo_rate"] = sum(1 for t in tpots_ms if t <= tpot_slo_ms) / len(tpots_ms)
    else:
        metrics["avg_tpot_ms"] = None
        metrics["p90_tpot_ms"] = None
        metrics["tpot_slo_rate"] = 0.0

    if e2es:
        metrics["avg_e2e_s"] = np.mean(e2es)
        metrics["p90_e2e_s"] = np.percentile(e2es, 90)
        metrics["e2e_slo_rate"] = sum(1 for t in e2es if t <= e2e_slo) / len(e2es)
    else:
        metrics["avg_e2e_s"] = None
        metrics["p90_e2e_s"] = None
        metrics["e2e_slo_rate"] = 0.0

    slo_pass_list = []
    total_slo_tokens = 0
    for r in success:
        if e2e_mode:
            e2e_val = r.get("e2e_s")
            pass_flag = e2e_val is not None and e2e_val <= e2e_slo
        else:
            ttft = r.get("ttft_s")
            tpot = r.get("tpot_ms")
            pass_flag = (
                ttft is not None and ttft <= ttft_slo and
                tpot is not None and tpot <= tpot_slo_ms
            )
        slo_pass_list.append(pass_flag)
        if pass_flag:
            total_slo_tokens += r.get("input_tokens", 0) + r.get("output_tokens", 0)

    slo_pass_count = sum(slo_pass_list)
    metrics["slo_pass_count"] = slo_pass_count
    metrics["slo_pass_rate"] = slo_pass_count / len(results) if results else 0.0
    metrics["goodput_tokens_per_sec"] = total_slo_tokens / round_duration_s if round_duration_s > 0 else 0.0
    metrics["request_goodput"] = metrics["goodput_tokens_per_sec"]

    if not e2e_mode and ttfts:
        metrics["pct_build"] = np.mean(
            [b / t for b, t in zip(stage_build, ttfts) if t > 0]) * 100 if stage_build and ttfts else None
        metrics["pct_controller"] = np.mean(
            [c / t for c, t in zip(stage_controller, ttfts) if t > 0]) * 100 if stage_controller and ttfts else None
        metrics["pct_prefill"] = np.mean(
            [p / t for p, t in zip(stage_prefill, ttfts) if t > 0]) * 100 if stage_prefill and ttfts else None
        metrics["pct_other"] = np.mean(
            [o / t for o, t in zip(stage_other, ttfts) if t > 0]) * 100 if stage_other and ttfts else None
    else:
        metrics["pct_build"] = None
        metrics["pct_controller"] = None
        metrics["pct_prefill"] = None
        metrics["pct_other"] = None

    return metrics


# ==================== 绘图函数 ====================
def generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode):
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print("matplotlib not installed, skipping plots")
        return

    if not summary_data:
        return

    valid_data = [r for r in summary_data
                  if r.get("avg_ttft_s") is not None or r.get("avg_e2e_s") is not None]
    if not valid_data:
        print("No valid data for SLO plot")
    else:
        x_qps = [r["qps"] for r in valid_data]
        fig, ax = plt.subplots(figsize=(10, 6))
        if e2e_mode:
            y = [r["e2e_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y, marker='o', linewidth=2, markersize=8,
                    color='purple', label='E2E SLO (<=25s)')
        else:
            y_ttft = [r["ttft_slo_rate"] * 100 for r in valid_data]
            y_tpot = [r["tpot_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y_ttft, marker='o', linewidth=2, markersize=8,
                    color='blue', label='TTFT SLO (<=6s)')
            ax.plot(x_qps, y_tpot, marker='s', linewidth=2, markersize=8,
                    color='orange', label='TPOT SLO (<=20ms)')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("SLO Attainment (%)", fontsize=12)
        ax.set_title("SLO Attainment vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3); ax.set_ylim([0, 105]); ax.legend()
        fig.savefig(output_dir / "slo_rate_{}.png".format(timestamp), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("SLO rate plot saved")

    valid_goodput = [r for r in summary_data if r.get("goodput_tokens_per_sec") is not None]
    if valid_goodput:
        x_qps = [r["qps"] for r in valid_goodput]
        y = [r["goodput_tokens_per_sec"] for r in valid_goodput]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x_qps, y, marker='^', linewidth=2, markersize=8, color='red')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("Goodput (tokens/s)", fontsize=12)
        ax.set_title("Effective Token Throughput (SLO-passing) vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        fig.savefig(output_dir / "goodput_tokens_{}.png".format(timestamp), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Goodput plot saved")

    if not all_raw_results:
        return
    qps_groups = {}
    for item in all_raw_results:
        q = item["qps"]
        qps_groups.setdefault(q, []).append(item)
    sorted_qps = sorted(qps_groups.keys())
    if len(sorted_qps) == 0: return
    if len(sorted_qps) <= 2:
        selected_qps = sorted_qps
    else:
        selected_qps = [sorted_qps[0], sorted_qps[len(sorted_qps)//2], sorted_qps[-1]]
    colors = ['blue', 'green', 'red']

    if e2e_mode:
        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            vals = [r["e2e_s"] for r in qps_groups[q] if r.get("status")=="success" and r.get("e2e_s") is not None]
            if not vals: continue
            sv = np.sort(vals); y = np.arange(1, len(sv)+1)/len(sv)
            ax.plot(sv, y*100, linewidth=2, color=colors[idx % 3], label='QPS={}'.format(q))
        ax.set_xlabel("E2E Latency (s)"); ax.set_ylabel("CDF (%)")
        ax.set_title("E2E Latency CDF"); ax.grid(True, alpha=0.3); ax.legend(); ax.set_xlim(left=0)
        fig.savefig(output_dir / "cdf_e2e_{}.png".format(timestamp), dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            vals = [r["ttft_s"] for r in qps_groups[q] if r.get("status")=="success" and r.get("ttft_s") is not None]
            if not vals: continue
            sv = np.sort(vals); y = np.arange(1, len(sv)+1)/len(sv)
            ax1.plot(sv, y*100, linewidth=2, color=colors[idx % 3], label='QPS={}'.format(q))
        ax1.set_xlabel("TTFT (s)"); ax1.set_ylabel("CDF (%)")
        ax1.set_title("TTFT CDF"); ax1.grid(True, alpha=0.3); ax1.legend(); ax1.set_xlim(left=0)
        fig1.savefig(output_dir / "cdf_ttft_{}.png".format(timestamp), dpi=150, bbox_inches="tight")
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            vals = [r["tpot_ms"] for r in qps_groups[q] if r.get("status")=="success" and r.get("tpot_ms") is not None]
            if not vals: continue
            sv = np.sort(vals); y = np.arange(1, len(sv)+1)/len(sv)
            ax2.plot(sv, y*100, linewidth=2, color=colors[idx % 3], label='QPS={}'.format(q))
        ax2.set_xlabel("TPOT (ms)"); ax2.set_ylabel("CDF (%)")
        ax2.set_title("TPOT CDF"); ax2.grid(True, alpha=0.3); ax2.legend(); ax2.set_xlim(left=0)
        fig2.savefig(output_dir / "cdf_tpot_{}.png".format(timestamp), dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print("TTFT/TPOT CDF plots saved")


# ==================== Main ====================
async def main():
    cfg = CONFIG
    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    e2e_mode = cfg["E2E_MODE"]
    mode_str = "E2E (non-streaming)" if e2e_mode else "Streaming (TTFT/TPOT)"

    print("=" * 70)
    print("Direct Benchmark - Mode: {}".format(mode_str))
    print("Time: {}".format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    print("Controller: {}:{}".format(cfg['CONTROLLER_HOST'], cfg['CONTROLLER_PORT']))
    print("Trace offset: {}".format(cfg['TRACE_OFFSET']))
    print("Token filter: input=[{}, {}], output=[{}, {}]".format(
        cfg['MIN_INPUT_TOKENS'], cfg['MAX_INPUT_TOKENS'],
        cfg['MIN_OUTPUT_TOKENS'], cfg['MAX_OUTPUT_TOKENS']))
    if e2e_mode:
        print("E2E SLO: {}s".format(cfg['E2E_SLO']))
    else:
        print("TTFT SLO: {}s, TPOT SLO: {}ms".format(cfg['TTFT_SLO'], cfg['TPOT_SLO_MS']))
    print("[Feedback] Reward feedback: {}".format(cfg['ENABLE_REWARD_FEEDBACK']))
    print("[Plots]    Enabled: {}".format(cfg['ENABLE_PLOTS']))
    print("=" * 70)

    print("\nLoading data...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["TOKENIZER_PATH"])
    trace_path = cfg["TRACE_PATH_E2E"] if e2e_mode else cfg["TRACE_PATH_STREAM"]
    trace = load_trace(
        trace_path=trace_path,
        offset=cfg["TRACE_OFFSET"],
        prompt_num=cfg["PROMPT_NUM"],
        min_input=cfg["MIN_INPUT_TOKENS"],
        max_input=cfg["MAX_INPUT_TOKENS"],
        min_output=cfg["MIN_OUTPUT_TOKENS"],
        max_output=cfg["MAX_OUTPUT_TOKENS"],
    )
    prompt_pool = load_prompt_pool(cfg["SHAREGPT_JSON"])

    print("\nFirst 10 filtered trace records (input tokens, output tokens):")
    for i in range(min(10, len(trace))):
        in_tok = trace.at[i, "Request tokens"]
        out_tok = trace.at[i, "Response tokens"]
        print("  [{}] input: {}, output: {}".format(i, in_tok, out_tok))

    qps_list = []
    qps = cfg["MIN_QPS"]
    while qps <= cfg["MAX_QPS"] + 0.01:
        qps_list.append(round(qps, 2))
        qps += cfg["QPS_STEP"]

    print("\nQPS targets: {}".format(qps_list))
    print("Requests per round: {}".format(cfg['PROMPT_NUM']))
    print("Runs per QPS: {}".format(cfg['NUM_RUNS']))
    print("=" * 70)

    all_results = []
    all_raw_results = []
    round_counter = 0                     # ★ 全局批次编号

    for qps_val in qps_list:
        print("\n>>> Testing QPS = {} <<<".format(qps_val))

        for run_idx in range(cfg["NUM_RUNS"]):
            round_counter += 1            # ★ 每轮 +1
            print("  Round {} | Run {}/{} (qps={}) ... ".format(
                round_counter, run_idx + 1, cfg['NUM_RUNS'], qps_val), end="", flush=True)

            results, round_duration = await run_one_round_timed(
                model=cfg["MODEL"],
                trace=trace,
                prompt_pool=prompt_pool,
                qps=qps_val,
                num_requests=cfg["PROMPT_NUM"],
                tokenizer=tokenizer,
                timeout=cfg["REQUEST_TIMEOUT"],
                region=4,
                e2e_mode=e2e_mode,
                round_id=round_counter,   # ★ 传递
            )

            metrics = calculate_metrics(
                results,
                cfg["TTFT_SLO"],
                cfg["TPOT_SLO_MS"],
                cfg["E2E_SLO"],
                round_duration,
                qps_val,
                e2e_mode
            )

            all_results.append({
                "qps": qps_val,
                "run": run_idx + 1,
                "round_id": round_counter,
                "metrics": metrics,
            })

            for r in results:
                all_raw_results.append({
                    "qps": qps_val,
                    "round_id": round_counter,
                    "run": run_idx + 1,
                    "user_ip": r.get("user_ip", ""),
                    "identifier": r.get("identifier", ""),
                    "input_tokens": r.get("input_tokens", 0),
                    "output_tokens": r.get("output_tokens", 0),
                    "ttft_s": r.get("ttft_s"),
                    "tpot_ms": r.get("tpot_ms"),
                    "e2e_s": r.get("e2e_s"),
                    "status": r.get("status", "unknown"),
                    "slo_pass": False,
                })
                if e2e_mode:
                    e2e_val = r.get("e2e_s")
                    slo_ok = (e2e_val is not None and e2e_val <= cfg["E2E_SLO"])
                else:
                    ttft = r.get("ttft_s")
                    tpot = r.get("tpot_ms")
                    slo_ok = (ttft is not None and ttft <= cfg["TTFT_SLO"] and
                              tpot is not None and tpot <= cfg["TPOT_SLO_MS"])
                all_raw_results[-1]["slo_pass"] = slo_ok

            avg_ttft = metrics["avg_ttft_s"] * 1000 if metrics.get("avg_ttft_s") is not None else 0
            avg_e2e = metrics.get("avg_e2e_s", 0)
            if e2e_mode:
                slo_rate = metrics["e2e_slo_rate"] * 100
                print("OK | E2E_avg={:.2f}s | SLO={:.1f}% | Goodput={:.1f}".format(
                    avg_e2e, slo_rate, metrics['goodput_tokens_per_sec']), end="")
            else:
                slo_rate = metrics["slo_pass_rate"] * 100
                print("OK | TTFT={:.1f}ms | SLO={:.1f}% | Goodput={:.1f}".format(
                    avg_ttft, slo_rate, metrics['goodput_tokens_per_sec']), end="")
            print(" | Success={}/{}".format(metrics['successful'], metrics['total_requests']))

            await asyncio.sleep(0.5)

    # ==================== 汇总 ====================
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    qps_summary = {}
    for item in all_results:
        qps_summary.setdefault(item["qps"], {"metrics": []})["metrics"].append(item["metrics"])

    summary_data = []
    for qps_val in sorted(qps_summary.keys()):
        m_list = qps_summary[qps_val]["metrics"]

        def _mean_or_none(key):
            vals = [m[key] for m in m_list if m.get(key) is not None]
            return np.mean(vals) if vals else None

        avg_metrics = {
            "qps": qps_val,
            "avg_ttft_s": _mean_or_none("avg_ttft_s"),
            "p90_ttft_s": _mean_or_none("p90_ttft_s"),
            "avg_tpot_ms": _mean_or_none("avg_tpot_ms"),
            "p90_tpot_ms": _mean_or_none("p90_tpot_ms"),
            "avg_e2e_s": _mean_or_none("avg_e2e_s"),
            "p90_e2e_s": _mean_or_none("p90_e2e_s"),
            "ttft_slo_rate": np.mean([m["ttft_slo_rate"] for m in m_list]) if m_list else 0,
            "tpot_slo_rate": np.mean([m["tpot_slo_rate"] for m in m_list]) if m_list else 0,
            "e2e_slo_rate": np.mean([m["e2e_slo_rate"] for m in m_list]) if m_list else 0,
            "slo_pass_rate": np.mean([m["slo_pass_rate"] for m in m_list]) if m_list else 0,
            "success_rate": np.mean([m["success_rate"] for m in m_list]) if m_list else 0,
            "goodput_tokens_per_sec": np.mean([m["goodput_tokens_per_sec"] for m in m_list]) if m_list else 0,
            "round_duration_s": np.mean([m["round_duration_s"] for m in m_list]) if m_list else 0,
            "num_runs": len(m_list),
            "avg_controller_errors": np.mean([m["controller_error_count"] for m in m_list]) if m_list else 0,
            "avg_prefill_errors": np.mean([m["prefill_error_count"] for m in m_list]) if m_list else 0,
            "avg_build_errors": np.mean([m["build_error_count"] for m in m_list]) if m_list else 0,
            "avg_no_route": np.mean([m["no_route_count"] for m in m_list]) if m_list else 0,
            "avg_stage_build_s": _mean_or_none("avg_stage_build_s"),
            "avg_stage_controller_s": _mean_or_none("avg_stage_controller_s"),
            "avg_stage_prefill_s": _mean_or_none("avg_stage_prefill_s"),
            "avg_stage_other_s": _mean_or_none("avg_stage_other_s"),
            "pct_build": _mean_or_none("pct_build"),
            "pct_controller": _mean_or_none("pct_controller"),
            "pct_prefill": _mean_or_none("pct_prefill"),
            "pct_other": _mean_or_none("pct_other"),
        }
        summary_data.append(avg_metrics)

        print("\nQPS={} ({} runs):".format(qps_val, len(m_list)))
        if e2e_mode:
            print("  E2E SLO: {:.1f}% | Avg E2E: {:.2f}s".format(
                avg_metrics['e2e_slo_rate']*100,
                avg_metrics['avg_e2e_s'] or 0))
        else:
            print("  TTFT SLO: {:.1f}% | TPOT SLO: {:.1f}% | Avg TTFT: {:.1f}ms".format(
                avg_metrics['ttft_slo_rate']*100,
                avg_metrics['tpot_slo_rate']*100,
                (avg_metrics['avg_ttft_s'] or 0)*1000))
        print("  Combined SLO: {:.1f}% | Goodput: {:.1f} tok/s | Success: {:.1f}%".format(
            avg_metrics['slo_pass_rate']*100,
            avg_metrics['goodput_tokens_per_sec'],
            avg_metrics['success_rate']*100))

    # ==================== CSV 保存 ====================
    csv_path = output_dir / "direct_benchmark_{}.csv".format(timestamp)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = [
            "QPS", "Avg_TTFT_s", "P90_TTFT_s", "Avg_TPOT_ms", "P90_TPOT_ms",
            "Avg_E2E_s", "P90_E2E_s",
            "TTFT_SLO_Rate_%", "TPOT_SLO_Rate_%", "E2E_SLO_Rate_%",
            "SLO_Pass_Rate_%", "Success_Rate_%", "Goodput_tokens_per_sec",
            "Avg_Stage_Build_s", "Avg_Stage_Controller_s", "Avg_Stage_Prefill_s", "Avg_Stage_Other_s",
            "Pct_Build_%", "Pct_Controller_%", "Pct_Prefill_%", "Pct_Other_%",
            "Avg_Controller_Errors", "Avg_Prefill_Errors", "Avg_No_Route",
            "Avg_Round_Duration_s", "Num_Runs"
        ]
        writer.writerow(header)
        for row in summary_data:
            writer.writerow([
                row["qps"],
                row["avg_ttft_s"] or "",
                row["p90_ttft_s"] or "",
                row["avg_tpot_ms"] or "",
                row["p90_tpot_ms"] or "",
                row["avg_e2e_s"] or "",
                row["p90_e2e_s"] or "",
                row["ttft_slo_rate"]*100 if row["ttft_slo_rate"] is not None else "",
                row["tpot_slo_rate"]*100 if row["tpot_slo_rate"] is not None else "",
                row["e2e_slo_rate"]*100 if row["e2e_slo_rate"] is not None else "",
                row["slo_pass_rate"]*100 if row["slo_pass_rate"] is not None else "",
                row["success_rate"]*100 if row["success_rate"] is not None else "",
                row["goodput_tokens_per_sec"] or "",
                row["avg_stage_build_s"] or "",
                row["avg_stage_controller_s"] or "",
                row["avg_stage_prefill_s"] or "",
                row["avg_stage_other_s"] or "",
                row["pct_build"] or "",
                row["pct_controller"] or "",
                row["pct_prefill"] or "",
                row["pct_other"] or "",
                row["avg_controller_errors"] or "",
                row["avg_prefill_errors"] or "",
                row["avg_no_route"] or "",
                row["round_duration_s"] or "",
                row["num_runs"],
            ])
    print("\nSummary CSV saved: {}".format(csv_path))

    if cfg["SAVE_RAW_DATA"]:
        raw_csv_path = output_dir / "raw_requests_{}.csv".format(timestamp)
        with open(raw_csv_path, 'w', newline='', encoding='utf-8') as f:
            # ★ 加 round_id 到 raw CSV
            fieldnames = ["qps", "round_id", "run", "user_ip", "identifier",
                          "input_tokens", "output_tokens",
                          "ttft_s", "tpot_ms", "e2e_s", "status", "slo_pass"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in all_raw_results:
                writer.writerow({k: rec.get(k, "") for k in fieldnames})
        print("Raw request data saved: {}".format(raw_csv_path))

    if cfg["ENABLE_PLOTS"]:
        generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode)
    else:
        print("Plots disabled (ENABLE_PLOTS=False)")

    print("\n" + "=" * 70)
    print("Benchmark completed!  CSV: {}".format(csv_path))
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())