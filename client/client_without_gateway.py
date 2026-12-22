#!/usr/bin/env python3
"""
Direct benchmark with per-stage timing and token length filtering.
Supports both STREAM mode (TTFT/TPOT) and E2E mode (full response latency).

Usage:
  python3 direct_benchmark_with_timing.py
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

    # ---------- 两种模式独立的Trace路径 ----------
    "TRACE_PATH_STREAM": "/workspace/llm-stack/BurstGPT/data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv",
    "TRACE_PATH_E2E": "/workspace/llm-stack/BurstGPT/data/azure_code/AzureLLMInferenceTrace_code_hot_1hour.csv",
    # 可换成你自己的E2E专用Trace

    "TRACE_OFFSET": 0,

    # ---------- Token 长度过滤 ----------
    "MIN_INPUT_TOKENS": 1,
    "MAX_INPUT_TOKENS": 99999,
    "MIN_OUTPUT_TOKENS": 1,
    "MAX_OUTPUT_TOKENS": 99999,

    # ---------- 基准测试参数 ----------
    "MIN_QPS": 1.0,
    "MAX_QPS": 9.0,
    "QPS_STEP": 2.0,
    "PROMPT_NUM": 500,
    "NUM_RUNS": 3,
    "REQUEST_TIMEOUT": 120.0,

    # ---------- SLO 阈值 ----------
    "TTFT_SLO": 6.0,  # 仅流式模式使用
    "TPOT_SLO_MS": 20.0,  # 仅流式模式使用
    "E2E_SLO": 25.0,  # [NEW] E2E模式SLO（秒）

    # ---------- [NEW] 模式切换与数据保存 ----------
    "E2E_MODE": False,  # True: 使用/v1/completions非流式, False: 使用/v1/chat/completions流式
    "SAVE_RAW_DATA": False,  # 是否保存每条请求的原始明细数据

    "OUTPUT_DIR": "test",
}


# ==================== Data Loading with Filtering ====================
def load_trace(trace_path, offset=0, prompt_num=None, scale=1.0,
               min_input=0, max_input=100000, min_output=0, max_output=100000):
    """加载 Azure CSV，支持 token 长度过滤和偏移量。"""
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
            print(f"⚠️ offset({offset}) exceeds total rows({len(df)}), starting from 0")
            offset = 0
        else:
            df = df.iloc[offset:].reset_index(drop=True)
            print(f"✅ Skipped first {offset} records, remaining {len(df)}")

    original_len = len(df)
    df = df[
        (df["Request tokens"] >= min_input) &
        (df["Request tokens"] <= max_input) &
        (df["Response tokens"] >= min_output) &
        (df["Response tokens"] <= max_output)
        ]
    filtered_len = len(df)
    if filtered_len < original_len:
        print(f"✅ Filtered by token length: {original_len} -> {filtered_len} records kept")
        print(f"   (input: {min_input}-{max_input}, output: {min_output}-{max_output})")

    if filtered_len == 0:
        raise ValueError("No records match the token length filter. Please widen the range.")

    df["Timestamp"] = df["Timestamp"] / scale

    if prompt_num and prompt_num > 0:
        df = df.head(prompt_num)

    df = df.reset_index(drop=True)
    print(f"Trace loaded: {len(df)} records (offset={offset}, filtered)")
    return df


def load_prompt_pool(sharegpt_json_path):
    with open(sharegpt_json_path, "r") as f:
        data = json.load(f)
    inputs = []
    for idx, item in data.items():
        inputs.append((item["prompt"], item["len_prompt"], item["len_output"]))
    inputs.sort(key=lambda x: (x[1], x[2]))
    print(f"Prompt pool loaded: {len(inputs)} entries")
    return inputs


def get_next_request(trace, query_id, prompt_pool, qps, query_time):
    """返回 (prompt_text, target_in_tokens, target_out_tokens, 更新后的 query_time)"""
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
    return f"10.{c & 0xFF}.{_process_start_ts & 0xFF}.{(c >> 8) & 0xFF}"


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
        # 把本轮实际的 SLO 编码进标识，便于调度侧反解（6s / 20ms 已在映射表中）
        ttft_ms=int(CONFIG["TTFT_SLO"] * 1000),
        tpot_ms=int(CONFIG["TPOT_SLO_MS"]),
        model_map=MODEL_MAP,
        ttft_map=TTFT_MAP,
        tpot_map=TPOT_MAP,
    )
    return ident.to_display_string(with_colon=True)


# ==================== Core: Send with Per-Stage Timing ====================
async def query_controller_timed(session, identifier_hex: str, user_ip: str, timeout: float = 10.0) -> Tuple[
    dict, float]:
    controller_url = f"http://{CONFIG['CONTROLLER_HOST']}:{CONFIG['CONTROLLER_PORT']}/v1/route"
    payload = {
        "identifier": identifier_hex,
        "user_ip": user_ip,
    }
    t0 = time.time()
    try:
        async with session.post(controller_url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"Controller error {resp.status}: {error_text}")
            result = await resp.json()
            elapsed = time.time() - t0
            return result, elapsed
    except Exception as e:
        elapsed = time.time() - t0
        raise RuntimeError(f"Controller query failed: {e}") from e


async def send_one_request_timed(
        session,
        model: str,
        prompt: str,
        max_tokens: int,
        input_len: int,  # [NEW] 传入真实的输入token数
        absolute_offset: float,
        user_ip: str,
        tokenizer,
        timeout: float = 120.0,
        region: int = 4,
        e2e_mode: bool = False,  # [NEW]
) -> dict:
    """
    发送单个请求，并测量各阶段耗时。
    e2e_mode=True: 使用 /v1/completions, stream=False, 测量E2E延迟。
    """
    await asyncio.sleep(absolute_offset)

    t_start = time.time()

    # 1. Build Identifier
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
            "error": f"Build identifier: {e}"
        }
    t_build_end = time.time()
    stage_build_s = t_build_end - t_build_start

    # 2. Query Controller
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
            "error": f"Controller: {e}"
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
            "error": f"No route: {route_result}"
        }

    unique_prefix = f"[{int(time.time() * 1000000)}_{random.randint(1000, 9999)}] "
    modified_prompt = unique_prefix + prompt

    # 3. Forward to Prefill
    # [NEW] 根据模式选择 endpoint 和 payload
    if e2e_mode:
        url = f"http://{prefill_ip}:{prefill_port}/v1/completions"
        payload = {
            "model": model,
            "prompt": modified_prompt,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "stream": False,
        }
    else:
        url = f"http://{prefill_ip}:{prefill_port}/v1/chat/completions"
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
            # ---------- E2E 非流式处理 ----------
            async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error",
                        "ttft_s": None,
                        "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": stage_build_s,
                        "stage_controller_s": stage_controller_s,
                        "stage_prefill_s": t_prefill_end - t_prefill_start,
                        "stage_other_s": None,
                        "input_tokens": input_len,
                        "output_tokens": 0,
                        "error": f"Prefill HTTP {resp.status}: {error_text[:100]}"
                    }
                response_json = await resp.json()
                # 兼容不同返回格式
                if "choices" in response_json and len(response_json["choices"]) > 0:
                    full_response_text = response_json["choices"][0].get("text", "")
                else:
                    full_response_text = ""
            t_prefill_end = time.time()
            total_time = t_prefill_end - t_start
            e2e_s = total_time
            # 非流式模式下，TTFT/TPOT 不适用
            ttft_s = None
            tpot_ms = None
            # 输出token数用tokenizer统计
            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))

        else:
            # ---------- 流式处理 (原有逻辑) ----------
            async with session.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error",
                        "ttft_s": None,
                        "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": stage_build_s,
                        "stage_controller_s": stage_controller_s,
                        "stage_prefill_s": t_prefill_end - t_prefill_start,
                        "stage_other_s": None,
                        "input_tokens": input_len,
                        "output_tokens": 0,
                        "error": f"Prefill HTTP {resp.status}: {error_text[:100]}"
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

        # 计算 Other 阶段（仅在流式模式下有意义，E2E模式下置None）
        if not e2e_mode and ttft_s is not None:
            stage_other_s = max(0, ttft_s - stage_build_s - stage_controller_s - stage_prefill_s)
        else:
            stage_other_s = None

        return {
            "status": status,
            "ttft_s": ttft_s,
            "tpot_ms": tpot_ms,
            "e2e_s": e2e_s,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": stage_prefill_s,
            "stage_other_s": stage_other_s,
            "input_tokens": input_len,
            "output_tokens": num_output_tokens,
            "error": error_msg,
            "user_ip": user_ip,  # [NEW]
            "identifier": identifier_hex,  # [NEW]
        }

    except asyncio.TimeoutError:
        t_prefill_end = time.time()
        return {
            "status": "timeout",
            "ttft_s": None,
            "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": "timeout"
        }
    except Exception as e:
        t_prefill_end = time.time()
        return {
            "status": "exception",
            "ttft_s": None,
            "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "input_tokens": input_len,
            "output_tokens": 0,
            "error": str(e)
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
                send_one_request_timed(
                    session=session,
                    model=model,
                    prompt=prompt_text,
                    max_tokens=out_tokens,
                    input_len=in_tokens,  # [NEW]
                    absolute_offset=query_time,
                    user_ip=user_ip,
                    tokenizer=tokenizer,
                    timeout=timeout,
                    region=region,
                    e2e_mode=e2e_mode,  # [NEW]
                )
            )
            tasks.append(task)

        round_start = time.time()
        results = await asyncio.gather(*tasks)
        round_duration = time.time() - round_start

    return results, round_duration


# ==================== Metrics ====================
def calculate_metrics(results, ttft_slo, tpot_slo_ms, e2e_slo, round_duration_s, qps, e2e_mode):
    """
    计算各项指标。支持流式模式和E2E模式。
    Goodput = (有效请求的输入+输出token总数) / 轮次总耗时
    """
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

    # ---- 基础指标 ----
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

    # ---- TTFT 相关 ----
    if ttfts:
        metrics["avg_ttft_s"] = np.mean(ttfts)
        metrics["p90_ttft_s"] = np.percentile(ttfts, 90)
        metrics["ttft_slo_rate"] = sum(1 for t in ttfts if t <= ttft_slo) / len(ttfts)
    else:
        metrics["avg_ttft_s"] = None
        metrics["p90_ttft_s"] = None
        metrics["ttft_slo_rate"] = 0.0

    # ---- TPOT 相关 ----
    if tpots_ms:
        metrics["avg_tpot_ms"] = np.mean(tpots_ms)
        metrics["p90_tpot_ms"] = np.percentile(tpots_ms, 90)
        metrics["tpot_slo_rate"] = sum(1 for t in tpots_ms if t <= tpot_slo_ms) / len(tpots_ms)
    else:
        metrics["avg_tpot_ms"] = None
        metrics["p90_tpot_ms"] = None
        metrics["tpot_slo_rate"] = 0.0

    # ---- E2E 相关 (新增) ----
    if e2es:
        metrics["avg_e2e_s"] = np.mean(e2es)
        metrics["p90_e2e_s"] = np.percentile(e2es, 90)
        metrics["e2e_slo_rate"] = sum(1 for t in e2es if t <= e2e_slo) / len(e2es)
    else:
        metrics["avg_e2e_s"] = None
        metrics["p90_e2e_s"] = None
        metrics["e2e_slo_rate"] = 0.0

    # ---- [NEW] SLO 达标判定 & Goodput (Token吞吐) ----
    slo_pass_list = []
    total_slo_tokens = 0
    for r in success:
        if e2e_mode:
            # E2E模式：只看E2E延迟
            e2e_val = r.get("e2e_s")
            if e2e_val is not None and e2e_val <= e2e_slo:
                pass_flag = True
            else:
                pass_flag = False
        else:
            # 流式模式：TTFT + TPOT 同时达标
            ttft = r.get("ttft_s")
            tpot = r.get("tpot_ms")
            if (ttft is not None and ttft <= ttft_slo and
                    tpot is not None and tpot <= tpot_slo_ms):
                pass_flag = True
            else:
                pass_flag = False

        slo_pass_list.append(pass_flag)
        if pass_flag:
            total_slo_tokens += r.get("input_tokens", 0) + r.get("output_tokens", 0)

    slo_pass_count = sum(slo_pass_list)
    metrics["slo_pass_count"] = slo_pass_count
    metrics["slo_pass_rate"] = slo_pass_count / len(results) if results else 0.0

    # [NEW] Goodput = 有效Token总数 / 轮次总耗时 (单位: tokens/s)
    metrics["goodput_tokens_per_sec"] = total_slo_tokens / round_duration_s if round_duration_s > 0 else 0.0

    # 兼容旧版字段名（避免下游报错）
    metrics["request_goodput"] = metrics["goodput_tokens_per_sec"]

    # ---- Stage百分比（仅流式模式有效） ----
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


# ==================== [NEW] 绘图函数 (全面重构) ====================
def generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode):
    """
    生成3类图：
    1. SLO满足率 vs QPS (流式: TTFT+TPOT两条线; E2E: E2E一条线)
    2. Goodput (tokens/s) vs QPS
    3. CDF曲线 (取最小/中/最大QPS)
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print("⚠️ matplotlib not installed, skipping plots")
        return

    if not summary_data:
        return

    # ---- 图1: SLO 满足率 ----
    valid_data = [r for r in summary_data if r.get("avg_ttft_s") is not None or r.get("avg_e2e_s") is not None]
    if not valid_data:
        print("⚠️ No valid data for SLO plot")
    else:
        x_qps = [r["qps"] for r in valid_data]
        fig, ax = plt.subplots(figsize=(10, 6))

        if e2e_mode:
            # E2E模式：单线
            y = [r["e2e_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y, marker='o', linewidth=2, markersize=8, color='purple', label='E2E SLO (≤25s)')
        else:
            # 流式模式：双线
            y_ttft = [r["ttft_slo_rate"] * 100 for r in valid_data]
            y_tpot = [r["tpot_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y_ttft, marker='o', linewidth=2, markersize=8, color='blue', label='TTFT SLO (≤1.5s)')
            ax.plot(x_qps, y_tpot, marker='s', linewidth=2, markersize=8, color='orange', label='TPOT SLO (≤50ms)')

        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("SLO Attainment (%)", fontsize=12)
        ax.set_title("SLO Attainment vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.legend()
        fig.savefig(output_dir / f"slo_rate_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ SLO rate plot saved")

    # ---- 图2: Goodput (tokens/s) ----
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
        fig.savefig(output_dir / f"goodput_tokens_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ Goodput plot saved")
    else:
        print("⚠️ No valid Goodput data")

    # ---- 图3: CDF 曲线 (取最小/中/最大QPS) ----
    if not all_raw_results:
        print("⚠️ No raw results for CDF plots")
        return

    # 按QPS分组
    qps_groups = {}
    for item in all_raw_results:
        q = item["qps"]
        if q not in qps_groups:
            qps_groups[q] = []
        qps_groups[q].append(item)

    sorted_qps = sorted(qps_groups.keys())
    if len(sorted_qps) == 0:
        return

    # 选取最小、中间、最大
    selected_qps = []
    if len(sorted_qps) == 1:
        selected_qps = [sorted_qps[0]]
    elif len(sorted_qps) == 2:
        selected_qps = [sorted_qps[0], sorted_qps[1]]
    else:
        mid_idx = len(sorted_qps) // 2
        selected_qps = [sorted_qps[0], sorted_qps[mid_idx], sorted_qps[-1]]

    colors = ['blue', 'green', 'red']

    if e2e_mode:
        # ---- E2E 延迟 CDF ----
        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            records = qps_groups[q]
            # 只取成功且e2e_s不为None
            e2e_vals = [r["e2e_s"] for r in records if r.get("status") == "success" and r.get("e2e_s") is not None]
            if not e2e_vals:
                continue
            sorted_vals = np.sort(e2e_vals)
            y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
            ax.plot(sorted_vals, y_cdf * 100, marker='.', linestyle='-', linewidth=2,
                    color=colors[idx % len(colors)], label=f'QPS={q}')
        ax.set_xlabel("E2E Latency (seconds)", fontsize=12)
        ax.set_ylabel("CDF (%)", fontsize=12)
        ax.set_title("E2E Latency CDF (Selected QPS)", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(left=0)
        fig.savefig(output_dir / f"cdf_e2e_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"✅ E2E CDF plot saved")
    else:
        # ---- 流式模式：TTFT CDF 和 TPOT CDF (两个子图或两张图) ----
        # TTFT CDF
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            records = qps_groups[q]
            ttft_vals = [r["ttft_s"] for r in records if r.get("status") == "success" and r.get("ttft_s") is not None]
            if not ttft_vals:
                continue
            sorted_vals = np.sort(ttft_vals)
            y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
            ax1.plot(sorted_vals, y_cdf * 100, marker='.', linestyle='-', linewidth=2,
                     color=colors[idx % len(colors)], label=f'QPS={q}')
        ax1.set_xlabel("TTFT (seconds)", fontsize=12)
        ax1.set_ylabel("CDF (%)", fontsize=12)
        ax1.set_title("TTFT CDF (Selected QPS)", fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.set_xlim(left=0)
        fig1.savefig(output_dir / f"cdf_ttft_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig1)

        # TPOT CDF
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            records = qps_groups[q]
            tpot_vals = [r["tpot_ms"] for r in records if r.get("status") == "success" and r.get("tpot_ms") is not None]
            if not tpot_vals:
                continue
            sorted_vals = np.sort(tpot_vals)
            y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
            ax2.plot(sorted_vals, y_cdf * 100, marker='.', linestyle='-', linewidth=2,
                     color=colors[idx % len(colors)], label=f'QPS={q}')
        ax2.set_xlabel("TPOT (ms)", fontsize=12)
        ax2.set_ylabel("CDF (%)", fontsize=12)
        ax2.set_title("TPOT CDF (Selected QPS)", fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.set_xlim(left=0)
        fig2.savefig(output_dir / f"cdf_tpot_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print(f"✅ TTFT/TPOT CDF plots saved")


# ==================== Main ====================
async def main():
    cfg = CONFIG

    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    e2e_mode = cfg["E2E_MODE"]
    mode_str = "E2E (non-streaming)" if e2e_mode else "Streaming (TTFT/TPOT)"

    print("=" * 70)
    print(f"Direct Benchmark - Mode: {mode_str}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Controller: {cfg['CONTROLLER_HOST']}:{cfg['CONTROLLER_PORT']}")
    print(f"Trace offset: {cfg['TRACE_OFFSET']}")
    print(f"Token filter: input=[{cfg['MIN_INPUT_TOKENS']}, {cfg['MAX_INPUT_TOKENS']}], "
          f"output=[{cfg['MIN_OUTPUT_TOKENS']}, {cfg['MAX_OUTPUT_TOKENS']}]")
    if e2e_mode:
        print(f"E2E SLO: {cfg['E2E_SLO']}s")
    else:
        print(f"TTFT SLO: {cfg['TTFT_SLO']}s, TPOT SLO: {cfg['TPOT_SLO_MS']}ms")
    print("=" * 70)

    print("\nLoading data...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["TOKENIZER_PATH"])

    # [NEW] 根据模式选择Trace路径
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
        print(f"  [{i}] input: {in_tok}, output: {out_tok}")

    qps_list = []
    qps = cfg["MIN_QPS"]
    while qps <= cfg["MAX_QPS"] + 0.01:
        qps_list.append(round(qps, 2))
        qps += cfg["QPS_STEP"]

    print(f"\nQPS targets: {qps_list}")
    print(f"Requests per round: {cfg['PROMPT_NUM']}")
    print(f"Runs per QPS: {cfg['NUM_RUNS']}")
    print("=" * 70)

    all_results = []  # 汇总指标
    all_raw_results = []  # [NEW] 保存每条请求的明细，用于CDF绘图和原始数据保存

    for qps_val in qps_list:
        print(f"\n>>> Testing QPS = {qps_val} <<<")

        for run_idx in range(cfg["NUM_RUNS"]):
            print(f"  Run {run_idx + 1}/{cfg['NUM_RUNS']} ...", end=" ", flush=True)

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

            # 保存汇总
            all_results.append({
                "qps": qps_val,
                "run": run_idx + 1,
                "metrics": metrics,
            })

            # [NEW] 保存原始明细（每条请求）
            for r in results:
                all_raw_results.append({
                    "qps": qps_val,
                    "run": run_idx + 1,
                    "user_ip": r.get("user_ip", ""),
                    "identifier": r.get("identifier", ""),
                    "input_tokens": r.get("input_tokens", 0),
                    "output_tokens": r.get("output_tokens", 0),
                    "ttft_s": r.get("ttft_s"),
                    "tpot_ms": r.get("tpot_ms"),
                    "e2e_s": r.get("e2e_s"),
                    "status": r.get("status", "unknown"),
                    "slo_pass": metrics.get("slo_pass_count", 0) > 0,  # 占位，实际下面单独计算
                })
                # 修正 slo_pass 字段（根据模式重新算）
                if e2e_mode:
                    e2e_val = r.get("e2e_s")
                    slo_ok = (e2e_val is not None and e2e_val <= cfg["E2E_SLO"])
                else:
                    ttft = r.get("ttft_s")
                    tpot = r.get("tpot_ms")
                    slo_ok = (ttft is not None and ttft <= cfg["TTFT_SLO"] and
                              tpot is not None and tpot <= cfg["TPOT_SLO_MS"])
                all_raw_results[-1]["slo_pass"] = slo_ok

            # 打印本轮的简要结果
            avg_ttft = metrics["avg_ttft_s"] * 1000 if metrics.get("avg_ttft_s") is not None else 0
            avg_e2e = metrics.get("avg_e2e_s", 0)
            if e2e_mode:
                slo_rate = metrics["e2e_slo_rate"] * 100
                print(
                    f"OK | E2E_avg={avg_e2e:.2f}s | E2E_SLO={slo_rate:.1f}% | Goodput={metrics['goodput_tokens_per_sec']:.1f} tok/s",
                    end="")
            else:
                slo_rate = metrics["slo_pass_rate"] * 100
                print(
                    f"OK | TTFT={avg_ttft:.1f}ms | SLO_Pass={slo_rate:.1f}% | Goodput={metrics['goodput_tokens_per_sec']:.1f} tok/s",
                    end="")
            print(f" | Success={metrics['successful']}/{metrics['total_requests']}")

            await asyncio.sleep(0.5)

    # ==================== 汇总摘要 ====================
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    qps_summary = {}
    for item in all_results:
        qps_val = item["qps"]
        if qps_val not in qps_summary:
            qps_summary[qps_val] = {"metrics": []}
        qps_summary[qps_val]["metrics"].append(item["metrics"])

    summary_data = []
    for qps_val in sorted(qps_summary.keys()):
        m_list = qps_summary[qps_val]["metrics"]

        avg_metrics = {
            "qps": qps_val,
            # 原有字段...
            "avg_ttft_s": np.mean([m["avg_ttft_s"] for m in m_list if m["avg_ttft_s"] is not None]) if any(
                m["avg_ttft_s"] is not None for m in m_list) else None,
            "p90_ttft_s": np.mean([m["p90_ttft_s"] for m in m_list if m["p90_ttft_s"] is not None]) if any(
                m["p90_ttft_s"] is not None for m in m_list) else None,
            "avg_tpot_ms": np.mean([m["avg_tpot_ms"] for m in m_list if m["avg_tpot_ms"] is not None]) if any(
                m["avg_tpot_ms"] is not None for m in m_list) else None,
            "p90_tpot_ms": np.mean([m["p90_tpot_ms"] for m in m_list if m["p90_tpot_ms"] is not None]) if any(
                m["p90_tpot_ms"] is not None for m in m_list) else None,
            "avg_e2e_s": np.mean([m["avg_e2e_s"] for m in m_list if m["avg_e2e_s"] is not None]) if any(
                m["avg_e2e_s"] is not None for m in m_list) else None,
            "p90_e2e_s": np.mean([m["p90_e2e_s"] for m in m_list if m["p90_e2e_s"] is not None]) if any(
                m["p90_e2e_s"] is not None for m in m_list) else None,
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
            "avg_stage_build_s": np.mean(
                [m["avg_stage_build_s"] for m in m_list if m["avg_stage_build_s"] is not None]) if any(
                m["avg_stage_build_s"] is not None for m in m_list) else None,
            "avg_stage_controller_s": np.mean(
                [m["avg_stage_controller_s"] for m in m_list if m["avg_stage_controller_s"] is not None]) if any(
                m["avg_stage_controller_s"] is not None for m in m_list) else None,
            "avg_stage_prefill_s": np.mean(
                [m["avg_stage_prefill_s"] for m in m_list if m["avg_stage_prefill_s"] is not None]) if any(
                m["avg_stage_prefill_s"] is not None for m in m_list) else None,
            "avg_stage_other_s": np.mean(
                [m["avg_stage_other_s"] for m in m_list if m["avg_stage_other_s"] is not None]) if any(
                m["avg_stage_other_s"] is not None for m in m_list) else None,
            "pct_build": np.mean([m["pct_build"] for m in m_list if m["pct_build"] is not None]) if any(
                m["pct_build"] is not None for m in m_list) else None,
            "pct_controller": np.mean([m["pct_controller"] for m in m_list if m["pct_controller"] is not None]) if any(
                m["pct_controller"] is not None for m in m_list) else None,
            "pct_prefill": np.mean([m["pct_prefill"] for m in m_list if m["pct_prefill"] is not None]) if any(
                m["pct_prefill"] is not None for m in m_list) else None,
            "pct_other": np.mean([m["pct_other"] for m in m_list if m["pct_other"] is not None]) if any(
                m["pct_other"] is not None for m in m_list) else None,
        }
        summary_data.append(avg_metrics)

        # 打印详细摘要
        print(f"\nQPS={qps_val} (based on {len(m_list)} runs):")
        if e2e_mode:
            print(f"  E2E SLO attainment: {avg_metrics['e2e_slo_rate'] * 100:.1f}%")
            print(f"  Avg E2E Latency: {avg_metrics['avg_e2e_s']:.2f}s" if avg_metrics[
                'avg_e2e_s'] else "  Avg E2E Latency: N/A")
        else:
            print(f"  TTFT SLO attainment: {avg_metrics['ttft_slo_rate'] * 100:.1f}%")
            print(f"  TPOT SLO attainment: {avg_metrics['tpot_slo_rate'] * 100:.1f}%")
            print(f"  Avg TTFT: {avg_metrics['avg_ttft_s'] * 1000:.1f}ms" if avg_metrics[
                'avg_ttft_s'] else "  Avg TTFT: N/A")
        print(f"  Combined SLO pass rate: {avg_metrics['slo_pass_rate'] * 100:.1f}%")
        print(f"  Goodput (tokens/s): {avg_metrics['goodput_tokens_per_sec']:.1f}")
        print(f"  Success rate: {avg_metrics['success_rate'] * 100:.1f}%")
        print(
            f"  Errors: Ctrl={avg_metrics['avg_controller_errors']:.1f}, Prefill={avg_metrics['avg_prefill_errors']:.1f}/round")

    # ==================== 保存汇总CSV ====================
    csv_path = output_dir / f"direct_benchmark_{timestamp}.csv"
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
                row["avg_ttft_s"] if row["avg_ttft_s"] is not None else "",
                row["p90_ttft_s"] if row["p90_ttft_s"] is not None else "",
                row["avg_tpot_ms"] if row["avg_tpot_ms"] is not None else "",
                row["p90_tpot_ms"] if row["p90_tpot_ms"] is not None else "",
                row["avg_e2e_s"] if row.get("avg_e2e_s") is not None else "",
                row["p90_e2e_s"] if row.get("p90_e2e_s") is not None else "",
                row["ttft_slo_rate"] * 100 if row["ttft_slo_rate"] is not None else "",
                row["tpot_slo_rate"] * 100 if row["tpot_slo_rate"] is not None else "",
                row["e2e_slo_rate"] * 100 if row.get("e2e_slo_rate") is not None else "",
                row["slo_pass_rate"] * 100 if row["slo_pass_rate"] is not None else "",
                row["success_rate"] * 100 if row["success_rate"] is not None else "",
                row["goodput_tokens_per_sec"] if row["goodput_tokens_per_sec"] is not None else "",
                row["avg_stage_build_s"] if row["avg_stage_build_s"] is not None else "",
                row["avg_stage_controller_s"] if row["avg_stage_controller_s"] is not None else "",
                row["avg_stage_prefill_s"] if row["avg_stage_prefill_s"] is not None else "",
                row["avg_stage_other_s"] if row["avg_stage_other_s"] is not None else "",
                row["pct_build"] if row["pct_build"] is not None else "",
                row["pct_controller"] if row["pct_controller"] is not None else "",
                row["pct_prefill"] if row["pct_prefill"] is not None else "",
                row["pct_other"] if row["pct_other"] is not None else "",
                row["avg_controller_errors"] if row["avg_controller_errors"] is not None else "",
                row["avg_prefill_errors"] if row["avg_prefill_errors"] is not None else "",
                row["avg_no_route"] if row["avg_no_route"] is not None else "",
                row["round_duration_s"] if row["round_duration_s"] is not None else "",
                row["num_runs"],
            ])

    print(f"\n✅ Summary CSV saved: {csv_path}")

    # ==================== [NEW] 保存原始明细数据 ====================
    if cfg["SAVE_RAW_DATA"]:
        raw_csv_path = output_dir / f"raw_requests_{timestamp}.csv"
        with open(raw_csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ["qps", "run", "user_ip", "identifier", "input_tokens", "output_tokens",
                          "ttft_s", "tpot_ms", "e2e_s", "status", "slo_pass"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in all_raw_results:
                writer.writerow({k: rec.get(k, "") for k in fieldnames})
        print(f"✅ Raw request data saved: {raw_csv_path}")

    # ==================== 画图 ====================
    generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode)

    print("\n" + "=" * 70)
    print("Benchmark completed!")
    print(f"CSV: {csv_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())