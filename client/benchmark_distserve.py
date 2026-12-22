#!/usr/bin/env python3
"""
DistServe 直连 benchmark —— 适配 distserve.py 的统一调度入口。

与 client/benchmark.py 的关系：
  保留完全一致的负载生成（trace 驱动 + prompt pool + QPS 扫描）、双层超时、
  逐阶段计时、指标口径、绘图与落盘格式，保证两套结果可直接对比。

唯一区别（也是本脚本存在的原因）：
  client/benchmark.py 强耦合「控制器 + 标识」两级调度体系：
      build_identifier → POST /v1/route 查控制器 → 带 X-Identifier / X-Decode-* /
      X-Task-Id 等路由头打 prefill vLLM。
  而 distserve.py 是独立统一调度：自己选 P/D 实例、自己剥离路由头，对外只暴露
  一个标准 OpenAI 入口。因此本脚本：
      不构造标识、不查控制器、不带任何路由头，
      直接 POST 到 http://DISTSERVE_HOST:DISTSERVE_PORT/v1/chat/completions。

计时口径（相对原 benchmark 的 stage 调整）：
  - stage_build_s / stage_controller_s：distserve 不存在这两段，记为 None
  - stage_prefill_s = TTFT（POST → 首 token，已含 distserve 内部的排队 + prefill + KV 传输）
  - ttft_server_s  = TTFT（没有 build/route 可扣，与 ttft_s 相等）
  - stage_other_s  = 0

Usage:
  python3 client/benchmark_distserve.py
  python3 client/benchmark_distserve.py   # 改 CONFIG 即可
"""

import asyncio
import random
import subprocess
import time
import json
import csv
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple

import aiohttp
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

# 注意：不再 import common.schemas.identifier —— distserve 不用标识体系

# ==================== Configuration ====================
CONFIG = {
    # ---- 目标：distserve.py 的监听地址（默认 0.0.0.0:8088）----
    "DISTSERVE_HOST": "127.0.0.1",
    "DISTSERVE_PORT": 8088,

    "MODEL": "DeepSeek-R1-Distill-Qwen-7B",
    "TOKENIZER_PATH": "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "SHAREGPT_JSON": "/workspace/llm-stack/BurstGPT/example/preprocess_data/shareGPT.json",

    # ---------- 两种模式独立的 Trace 路径 ----------
    "TRACE_PATH_STREAM": "/workspace/llm-stack/BurstGPT/data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv",
    "TRACE_PATH_E2E": "/workspace/llm-stack/BurstGPT/data/azure_code/AzureLLMInferenceTrace_code_hot_1hour.csv",

    "TRACE_OFFSET": 0,

    # ---------- Token 长度过滤 ----------
    "MIN_INPUT_TOKENS": 1,
    "MAX_INPUT_TOKENS": 99999,
    "MIN_OUTPUT_TOKENS": 1,
    "MAX_OUTPUT_TOKENS": 99999,

    # ---------- 基准测试参数 ----------
    "MIN_QPS": 2.0,
    "MAX_QPS": 7.0,
    "QPS_STEP": -0.5,
    "PROMPT_NUM": 1000,
    # ---------- Prompt 拼装（拼装后重新 tokenize，用真实长度） ----------
    "PROMPT_PREFIX_ENABLED": True,
    "PROMPT_SUFFIX": "\n\n回复应达到两万字长度。",
    "NUM_RUNS": 3,
    "REQUEST_TIMEOUT": 120.0,
    "REQUEST_TIMEOUT_GRACE": 60.0,
    "ROUND_COOLDOWN_S": 5.0,

    # ---------- SLO 阈值 ----------
    "TTFT_SLO": 6.0,
    "TPOT_SLO_MS": 20.0,
    "E2E_SLO": 25.0,

    # ---------- 模式切换与数据保存 ----------
    "E2E_MODE": False,
    "SAVE_RAW_DATA": True,

    "OUTPUT_DIR": "distserve",
}

_AIOHTTP_TIMEOUT_PADDING = 5.0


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


def compose_prompt(tokenizer, prompt: str) -> Tuple[str, int]:
    prefix = ""
    if CONFIG["PROMPT_PREFIX_ENABLED"]:
        prefix = f"[{int(time.time() * 1000000)}_{random.randint(1000, 9999)}] "
    final_prompt = f"{prefix}{prompt}{CONFIG['PROMPT_SUFFIX']}"
    input_len = len(tokenizer.encode(final_prompt, add_special_tokens=False))
    return final_prompt, max(input_len, 1)


def get_next_request(trace, query_id, prompt_pool, qps, query_time, tokenizer):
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
    prompt_text, input_tokens = compose_prompt(tokenizer, prompt_pool[best_idx][0])

    query_time += 1.0 / qps
    return prompt_text, input_tokens, target_out_tokens, query_time


# ==================== Unique IP Generator ====================
import time as _time

_process_start_ts = int(_time.time())
_request_counter = 0


def generate_user_ip():
    global _request_counter
    _request_counter += 1
    c = _request_counter
    return f"10.{c & 0xFF}.{_process_start_ts & 0xFF}.{(c >> 8) & 0xFF}"


# ==================== Core: 直连 distserve，逐阶段计时 ====================
async def _send_request_core(
        session,
        model: str,
        prompt: str,
        max_tokens: int,
        input_len: int,
        t_start: float,
        user_ip: str,
        tokenizer,
        http_timeout: float,
        e2e_mode: bool = False,
) -> dict:
    """直接 POST 到 distserve 的 OpenAI 入口；不构造标识、不查控制器、不带路由头。"""
    cfg = CONFIG
    if e2e_mode:
        url = f"http://{cfg['DISTSERVE_HOST']}:{cfg['DISTSERVE_PORT']}/v1/completions"
        payload = {
            "model": model, "prompt": prompt,
            "max_tokens": int(max_tokens), "temperature": 0.0, "stream": False,
        }
    else:
        url = f"http://{cfg['DISTSERVE_HOST']}:{cfg['DISTSERVE_PORT']}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True, "max_tokens": int(max_tokens), "temperature": 0.0,
        }

    # 仅保留与原 benchmark 对齐的追踪头；distserve 会剥离 x-task-id / x-prefill-* / x-decode-*
    # 这里本来就不带这些路由头，所以无需处理。X-User-IP 仅供 distserve 日志透传。
    headers = {"X-User-IP": user_ip}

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
                    timeout=aiohttp.ClientTimeout(total=http_timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error", "ttft_s": None, "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": None, "stage_controller_s": None,
                        "stage_prefill_s": t_prefill_end - t_prefill_start, "stage_other_s": None,
                        "input_tokens": input_len, "output_tokens": 0,
                        "error": f"DistServe HTTP {resp.status}: {error_text[:100]}",
                        "user_ip": user_ip, "identifier": "",
                    }
                response_json = await resp.json()
                if "choices" in response_json and len(response_json["choices"]) > 0:
                    full_response_text = response_json["choices"][0].get("text", "")
                else:
                    full_response_text = ""
            t_prefill_end = time.time()
            e2e_s = t_prefill_end - t_start
            ttft_s = None
            tpot_ms = None
            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))
        else:
            async with session.post(
                    url, json=payload, headers=headers,
                    timeout=aiohttp.ClientTimeout(total=http_timeout)
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    t_prefill_end = time.time()
                    return {
                        "status": "prefill_error", "ttft_s": None, "tpot_ms": None,
                        "e2e_s": t_prefill_end - t_start,
                        "stage_build_s": None, "stage_controller_s": None,
                        "stage_prefill_s": t_prefill_end - t_prefill_start, "stage_other_s": None,
                        "input_tokens": input_len, "output_tokens": 0,
                        "error": f"DistServe HTTP {resp.status}: {error_text[:100]}",
                        "user_ip": user_ip, "identifier": "",
                    }

                buffer = b""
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
                                delta = (
                                    chunk_data.get("choices", [{}])[0]
                                    .get("delta", {}) or {}
                                )
                                piece = delta.get("content") or delta.get("reasoning_content") or ""
                                if piece:
                                    if first_chunk_time is None:
                                        first_chunk_time = time.time() - t_start
                                    full_response_text += piece
                            except json.JSONDecodeError:
                                continue

            t_prefill_end = time.time()
            total_time = t_prefill_end - t_start
            e2e_s = total_time
            ttft_s = first_chunk_time

            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))

            if num_output_tokens > 1 and ttft_s is not None:
                tpot_ms = ((total_time - ttft_s) / (num_output_tokens - 1)) * 1000.0
            else:
                tpot_ms = None

        if not e2e_mode:
            # distserve 下 TTFT 即"POST → 首 token"，已含排队 + prefill + KV 传输
            stage_prefill_s = first_chunk_time if first_chunk_time is not None else (t_prefill_end - t_prefill_start)
            ttft_server_s = ttft_s  # 没有 build/route 可扣，与 ttft_s 同口径
            stage_other_s = max(0.0, (ttft_s - stage_prefill_s)) if ttft_s is not None else None
        else:
            stage_prefill_s = t_prefill_end - t_prefill_start
            ttft_server_s = None
            stage_other_s = None

        return {
            "status": status,
            "ttft_s": ttft_s, "ttft_server_s": ttft_server_s,
            "tpot_ms": tpot_ms, "e2e_s": e2e_s,
            "stage_build_s": None,
            "stage_controller_s": None,
            "stage_prefill_s": stage_prefill_s,
            "stage_other_s": stage_other_s,
            "input_tokens": input_len, "output_tokens": num_output_tokens,
            "error": error_msg,
            "user_ip": user_ip, "identifier": "",
        }

    except asyncio.TimeoutError:
        t_prefill_end = time.time()
        return {
            "status": "timeout", "ttft_s": None, "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": None, "stage_controller_s": None,
            "stage_prefill_s": t_prefill_end - t_prefill_start, "stage_other_s": None,
            "input_tokens": input_len, "output_tokens": 0,
            "error": "timeout (aiohttp level)",
            "user_ip": user_ip, "identifier": "",
        }
    except Exception as e:
        t_prefill_end = time.time()
        return {
            "status": "exception", "ttft_s": None, "tpot_ms": None,
            "e2e_s": time.time() - t_start,
            "stage_build_s": None, "stage_controller_s": None,
            "stage_prefill_s": t_prefill_end - t_prefill_start, "stage_other_s": None,
            "input_tokens": input_len, "output_tokens": 0,
            "error": str(e),
            "user_ip": user_ip, "identifier": "",
        }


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
        grace: float = 60.0,
        e2e_mode: bool = False,
) -> dict:
    """双层超时策略，与 client/benchmark.py 完全一致。"""
    await asyncio.sleep(absolute_offset)
    t_start = time.time()

    timeout_flag = asyncio.Event()

    async def _watchdog():
        try:
            await asyncio.sleep(timeout)
            timeout_flag.set()
        except asyncio.CancelledError:
            pass

    watchdog_task = asyncio.create_task(_watchdog())
    hard_timeout = timeout + grace
    aiohttp_timeout = hard_timeout + _AIOHTTP_TIMEOUT_PADDING

    try:
        result = await asyncio.wait_for(
            _send_request_core(
                session=session, model=model, prompt=prompt,
                max_tokens=max_tokens, input_len=input_len, t_start=t_start,
                user_ip=user_ip, tokenizer=tokenizer,
                http_timeout=aiohttp_timeout, e2e_mode=e2e_mode,
            ),
            timeout=hard_timeout,
        )

        end_ts = time.time()
        result["start_ts"] = t_start
        result["end_ts"] = end_ts

        was_over_timeout_line = timeout_flag.is_set()
        was_recovered = was_over_timeout_line and result.get("status") == "success"
        if was_recovered:
            result["status"] = "timeout_recovered"
        result["was_over_timeout_line"] = was_over_timeout_line
        result["was_recovered"] = was_recovered
        return result

    except asyncio.TimeoutError:
        end_ts = time.time()
        return {
            "status": "timeout", "ttft_s": None, "tpot_ms": None,
            "e2e_s": end_ts - t_start,
            "stage_build_s": None, "stage_controller_s": None,
            "stage_prefill_s": None, "stage_other_s": None,
            "input_tokens": input_len, "output_tokens": 0,
            "error": f"hard timeout after {timeout}+{grace}s",
            "user_ip": user_ip, "identifier": "",
            "start_ts": t_start, "end_ts": end_ts,
            "was_over_timeout_line": True,
            "was_recovered": False,
        }

    finally:
        watchdog_task.cancel()
        try:
            await watchdog_task
        except asyncio.CancelledError:
            pass


# ==================== One Round ====================
async def run_one_round_timed(
        model, trace, prompt_pool, qps, num_requests,
        tokenizer, timeout, grace, cooldown, e2e_mode,
):
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []
        query_time = 0.0

        for i in range(num_requests):
            prompt_text, in_tokens, out_tokens, query_time = get_next_request(
                trace=trace, query_id=i, prompt_pool=prompt_pool,
                qps=qps, query_time=query_time, tokenizer=tokenizer,
            )
            user_ip = generate_user_ip()
            task = asyncio.create_task(
                send_one_request_timed(
                    session=session, model=model, prompt=prompt_text,
                    max_tokens=out_tokens, input_len=in_tokens,
                    absolute_offset=query_time, user_ip=user_ip,
                    tokenizer=tokenizer, timeout=timeout, grace=grace,
                    e2e_mode=e2e_mode,
                )
            )
            tasks.append(task)

        round_wall_start = time.time()
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        round_wall_end = time.time()

    results = []
    for r in raw_results:
        if isinstance(r, dict):
            results.append(r)
        else:
            results.append({
                "status": "task_exception", "ttft_s": None, "tpot_ms": None, "e2e_s": None,
                "stage_build_s": None, "stage_controller_s": None,
                "stage_prefill_s": None, "stage_other_s": None,
                "input_tokens": 0, "output_tokens": 0,
                "error": repr(r), "user_ip": "", "identifier": "",
                "start_ts": None, "end_ts": None,
                "was_over_timeout_line": False, "was_recovered": False,
            })

    start_ts_list = [r["start_ts"] for r in results if r.get("start_ts") is not None]
    end_ts_list = [r["end_ts"] for r in results if r.get("end_ts") is not None]
    if start_ts_list and end_ts_list:
        round_duration = max(end_ts_list) - min(start_ts_list)
    else:
        round_duration = round_wall_end - round_wall_start

    await asyncio.sleep(cooldown)
    return results, round_duration


# ==================== Metrics（与 benchmark.py 同口径） ====================
def calculate_metrics(results, ttft_slo, tpot_slo_ms, e2e_slo, round_duration_s, qps, e2e_mode):
    completed = [r for r in results if r.get("status") in ("success", "timeout_recovered")]
    normal = [r for r in results if r.get("status") == "success"]

    def _vals(records, key):
        return [r[key] for r in records if r.get(key) is not None]

    def _safe_mean(v):
        return float(np.mean(v)) if v else None

    def _safe_p90(v):
        return float(np.percentile(v, 90)) if v else None

    ttfts_normal = _vals(normal, "ttft_s")
    ttfts_completed = _vals(completed, "ttft_s")
    ttfts_server_completed = _vals(completed, "ttft_server_s")
    tpots_normal = _vals(normal, "tpot_ms")
    tpots_completed = _vals(completed, "tpot_ms")
    e2es_normal = _vals(normal, "e2e_s")
    e2es_completed = _vals(completed, "e2e_s")

    stage_ratios = {"build": [], "controller": [], "prefill": [], "other": []}
    if not e2e_mode:
        for r in normal:
            ttft = r.get("ttft_s")
            if ttft is None or ttft <= 0:
                continue
            p = r.get("stage_prefill_s")
            o = r.get("stage_other_s")
            if p is not None:
                stage_ratios["prefill"].append(p / ttft)
            if o is not None:
                stage_ratios["other"].append(o / ttft)

    metrics = {
        "total_requests": len(results),
        "normal_success_count": len(normal),
        "timeout_recovered_count": sum(1 for r in results if r.get("status") == "timeout_recovered"),
        "completed_count": len(completed),
        "failed": len(results) - len(completed),
        "round_duration_s": round_duration_s,
        "theoretical_round_s": len(results) / qps if qps > 0 else 0.0,
        "timeout_count": sum(1 for r in results if r["status"] == "timeout"),
        "task_exception_count": sum(1 for r in results if r["status"] == "task_exception"),
        "controller_error_count": 0,  # distserve 无控制器路由阶段
        "prefill_error_count": sum(1 for r in results if r["status"] == "prefill_error"),
        "build_error_count": 0,       # distserve 无标识构造阶段
        "no_route_count": 0,
        "avg_stage_build_s": None,
        "avg_stage_controller_s": None,
        "avg_stage_prefill_s": _safe_mean(_vals(normal, "stage_prefill_s")),
        "avg_stage_other_s": _safe_mean(_vals(normal, "stage_other_s")),
        "success_rate": len(normal) / len(results) if results else 0.0,
        "completion_rate": len(completed) / len(results) if results else 0.0,
        "avg_ttft_s_normal": _safe_mean(ttfts_normal),
        "p90_ttft_s_normal": _safe_p90(ttfts_normal),
        "avg_tpot_ms_normal": _safe_mean(tpots_normal),
        "p90_tpot_ms_normal": _safe_p90(tpots_normal),
        "avg_e2e_s_normal": _safe_mean(e2es_normal),
        "p90_e2e_s_normal": _safe_p90(e2es_normal),
        "avg_ttft_s": _safe_mean(ttfts_completed),
        "p90_ttft_s": _safe_p90(ttfts_completed),
        "avg_ttft_server_s": _safe_mean(ttfts_server_completed),
        "p90_ttft_server_s": _safe_p90(ttfts_server_completed),
        "avg_tpot_ms": _safe_mean(tpots_completed),
        "p90_tpot_ms": _safe_p90(tpots_completed),
        "avg_e2e_s": _safe_mean(e2es_completed),
        "p90_e2e_s": _safe_p90(e2es_completed),
        "ttft_slo_rate": (sum(1 for t in ttfts_completed if t <= ttft_slo) / len(ttfts_completed))
            if ttfts_completed else 0.0,
        "tpot_slo_rate": (sum(1 for t in tpots_completed if t <= tpot_slo_ms) / len(tpots_completed))
            if tpots_completed else 0.0,
        "e2e_slo_rate": (sum(1 for t in e2es_completed if t <= e2e_slo) / len(e2es_completed))
            if e2es_completed else 0.0,
        "pct_build": None,
        "pct_controller": None,
        "pct_prefill": _safe_mean(stage_ratios["prefill"]) * 100 if stage_ratios["prefill"] else None,
        "pct_other": _safe_mean(stage_ratios["other"]) * 100 if stage_ratios["other"] else None,
    }

    slo_input_tokens = 0
    slo_output_tokens = 0
    slo_pass_count = 0
    for r in completed:
        if r.get("status") == "timeout_recovered":
            pass_flag = False
        elif e2e_mode:
            e2e_val = r.get("e2e_s")
            pass_flag = (e2e_val is not None and e2e_val <= e2e_slo)
        else:
            ttft = r.get("ttft_s")
            tpot = r.get("tpot_ms")
            pass_flag = (ttft is not None and ttft <= ttft_slo and
                         tpot is not None and tpot <= tpot_slo_ms)
        if pass_flag:
            slo_pass_count += 1
            slo_input_tokens += r.get("input_tokens", 0)
            slo_output_tokens += r.get("output_tokens", 0)

    denom = round_duration_s if round_duration_s > 0 else 0.0

    def _tput(tokens):
        return tokens / denom if denom else 0.0

    metrics["slo_pass_count"] = slo_pass_count
    metrics["slo_pass_rate"] = slo_pass_count / len(results) if results else 0.0
    metrics["slo_pass_input_tokens"] = slo_input_tokens
    metrics["slo_pass_output_tokens"] = slo_output_tokens
    metrics["request_throughput_per_sec"] = _tput(slo_pass_count)
    metrics["input_throughput_tokens_per_sec"] = _tput(slo_input_tokens)
    metrics["output_throughput_tokens_per_sec"] = _tput(slo_output_tokens)

    return metrics


# ==================== Plots（与 benchmark.py 一致） ====================
def generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode):
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        print("⚠️ matplotlib not installed, skipping plots")
        return

    if not summary_data:
        return

    valid_data = [r for r in summary_data if r.get("avg_ttft_s") is not None or r.get("avg_e2e_s") is not None]
    if valid_data:
        x_qps = [r["qps"] for r in valid_data]
        fig, ax = plt.subplots(figsize=(10, 6))
        if e2e_mode:
            y = [r["e2e_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y, marker='o', linewidth=2, markersize=8, color='purple', label='E2E SLO')
        else:
            y_ttft = [r["ttft_slo_rate"] * 100 for r in valid_data]
            y_tpot = [r["tpot_slo_rate"] * 100 for r in valid_data]
            ax.plot(x_qps, y_ttft, marker='o', linewidth=2, markersize=8, color='blue', label='TTFT SLO')
            ax.plot(x_qps, y_tpot, marker='s', linewidth=2, markersize=8, color='orange', label='TPOT SLO')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("SLO Attainment (%)", fontsize=12)
        ax.set_title("SLO Attainment vs QPS (DistServe)", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        ax.legend()
        fig.savefig(output_dir / f"slo_rate_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("✅ SLO rate plot saved")

    valid_goodput = [r for r in summary_data if r.get("output_throughput_tokens_per_sec") is not None]
    if valid_goodput:
        x_qps = [r["qps"] for r in valid_goodput]
        y_out = [r["output_throughput_tokens_per_sec"] for r in valid_goodput]
        y_in = [r["input_throughput_tokens_per_sec"] for r in valid_goodput]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x_qps, y_out, marker='^', linewidth=2, markersize=8, color='red', label='Output tokens')
        ax.plot(x_qps, y_in, marker='v', linewidth=2, markersize=8, color='blue', label='Input tokens')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("Throughput (tokens/s)", fontsize=12)
        ax.set_title("SLO-passing Token Throughput vs QPS (DistServe)", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(output_dir / f"goodput_tokens_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("✅ Throughput plot saved")

    if not all_raw_results:
        return

    qps_groups = {}
    for item in all_raw_results:
        qps_groups.setdefault(item["qps"], []).append(item)
    sorted_qps = sorted(qps_groups.keys())
    if not sorted_qps:
        return

    if len(sorted_qps) == 1:
        selected_qps = [sorted_qps[0]]
    elif len(sorted_qps) == 2:
        selected_qps = sorted_qps
    else:
        mid_idx = len(sorted_qps) // 2
        selected_qps = [sorted_qps[0], sorted_qps[mid_idx], sorted_qps[-1]]
    colors = ['blue', 'green', 'red']

    valid_status = ("success", "timeout_recovered")

    if e2e_mode:
        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, q in enumerate(selected_qps):
            e2e_vals = [r["e2e_s"] for r in qps_groups[q]
                        if r.get("status") in valid_status and r.get("e2e_s") is not None]
            if not e2e_vals:
                continue
            sorted_vals = np.sort(e2e_vals)
            y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
            ax.plot(sorted_vals, y_cdf * 100, marker='.', linestyle='-', linewidth=2,
                    color=colors[idx % len(colors)], label=f'QPS={q}')
        ax.set_xlabel("E2E Latency (seconds)", fontsize=12)
        ax.set_ylabel("CDF (%)", fontsize=12)
        ax.set_title("E2E Latency CDF (Selected QPS) - DistServe", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlim(left=0)
        fig.savefig(output_dir / f"cdf_e2e_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        for name, key in (("ttft", "ttft_s"), ("tpot", "tpot_ms")):
            fig, ax = plt.subplots(figsize=(10, 6))
            for idx, q in enumerate(selected_qps):
                vals = [r[key] for r in qps_groups[q]
                        if r.get("status") in valid_status and r.get(key) is not None]
                if not vals:
                    continue
                sorted_vals = np.sort(vals)
                y_cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
                ax.plot(sorted_vals, y_cdf * 100, marker='.', linestyle='-', linewidth=2,
                        color=colors[idx % len(colors)], label=f'QPS={q}')
            ax.set_xlabel(f"{key.upper()}", fontsize=12)
            ax.set_ylabel("CDF (%)", fontsize=12)
            ax.set_title(f"{name.upper()} CDF (Selected QPS) - DistServe", fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_xlim(left=0)
            fig.savefig(output_dir / f"cdf_{name}_{timestamp}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    print("✅ CDF plots saved")


# ==================== 落盘辅助 ====================
def _save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def _git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR), stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=5,
        )
        if out.returncode != 0:
            return ""
        return out.stdout.decode("utf-8", "ignore").strip()
    except Exception:
        return ""


# ==================== Main ====================
async def main():
    cfg = CONFIG
    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started_ts = time.time()
    started_at = datetime.now()
    timestamp = started_at.strftime("%Y%m%d_%H%M%S")
    per_run_csv_path = output_dir / f"per_run_metrics_{timestamp}.csv"
    raw_jsonl_path = output_dir / f"raw_requests_{timestamp}.jsonl"
    run_config_path = output_dir / f"run_config_{timestamp}.json"
    e2e_mode = cfg["E2E_MODE"]
    mode_str = "E2E (non-streaming)" if e2e_mode else "Streaming (TTFT/TPOT)"

    print("=" * 70)
    print(f"DistServe Benchmark - Mode: {mode_str}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target: http://{cfg['DISTSERVE_HOST']}:{cfg['DISTSERVE_PORT']}  (distserve.py)")
    print(f"Trace offset: {cfg['TRACE_OFFSET']}")
    print(f"Token filter: input=[{cfg['MIN_INPUT_TOKENS']}, {cfg['MAX_INPUT_TOKENS']}], "
          f"output=[{cfg['MIN_OUTPUT_TOKENS']}, {cfg['MAX_OUTPUT_TOKENS']}]")
    print(f"Timeout policy: REQUEST_TIMEOUT={cfg['REQUEST_TIMEOUT']}s, "
          f"GRACE={cfg['REQUEST_TIMEOUT_GRACE']}s, COOLDOWN={cfg['ROUND_COOLDOWN_S']}s")
    if e2e_mode:
        print(f"E2E SLO: {cfg['E2E_SLO']}s")
    else:
        print(f"TTFT SLO: {cfg['TTFT_SLO']}s, TPOT SLO: {cfg['TPOT_SLO_MS']}ms")
    print("=" * 70)

    print("\nLoading data...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["TOKENIZER_PATH"])

    trace_path = cfg["TRACE_PATH_E2E"] if e2e_mode else cfg["TRACE_PATH_STREAM"]
    trace = load_trace(
        trace_path=trace_path, offset=cfg["TRACE_OFFSET"], prompt_num=cfg["PROMPT_NUM"],
        min_input=cfg["MIN_INPUT_TOKENS"], max_input=cfg["MAX_INPUT_TOKENS"],
        min_output=cfg["MIN_OUTPUT_TOKENS"], max_output=cfg["MAX_OUTPUT_TOKENS"],
    )
    prompt_pool = load_prompt_pool(cfg["SHAREGPT_JSON"])

    print("\nFirst 10 filtered trace records (input tokens, output tokens):")
    for i in range(min(10, len(trace))):
        print(f"  [{i}] input: {trace.at[i, 'Request tokens']}, output: {trace.at[i, 'Response tokens']}")

    qps_list = []
    step = cfg["QPS_STEP"]
    if step >= 0:
        qps = cfg["MIN_QPS"]
        while qps <= cfg["MAX_QPS"] + 0.01:
            qps_list.append(round(qps, 2))
            qps += step
    else:
        qps = cfg["MAX_QPS"]
        while qps >= cfg["MIN_QPS"] - 0.01:
            qps_list.append(round(qps, 2))
            qps += step

    print(f"\nQPS targets: {qps_list}")
    print(f"Requests per round: {cfg['PROMPT_NUM']}")
    print(f"Runs per QPS: {cfg['NUM_RUNS']}")

    run_config = {
        "started_at": started_at.isoformat(timespec="seconds"),
        "mode": mode_str,
        "e2e_mode": e2e_mode,
        "target": f"http://{cfg['DISTSERVE_HOST']}:{cfg['DISTSERVE_PORT']}",
        "scheduler": "distserve.py (unified, no controller / no identifier)",
        "git_commit": _git_commit(),
        "trace_path": str(trace_path),
        "trace_rows_used": int(len(trace)),
        "trace_offset": cfg["TRACE_OFFSET"],
        "prompt_num": cfg["PROMPT_NUM"],
        "prompt_pool_size": len(prompt_pool),
        "qps_list": qps_list,
        "config": cfg,
    }
    _save_json(run_config_path, run_config)
    print(f"Config snapshot: {run_config_path}")
    print("=" * 70)

    all_results = []
    all_raw_results = []
    per_run_fields = None

    for qps_val in qps_list:
        print(f"\n>>> Testing QPS = {qps_val} <<<")
        for run_idx in range(cfg["NUM_RUNS"]):
            print(f"  Run {run_idx + 1}/{cfg['NUM_RUNS']} ...", end=" ", flush=True)

            results, round_duration = await run_one_round_timed(
                model=cfg["MODEL"], trace=trace, prompt_pool=prompt_pool, qps=qps_val,
                num_requests=cfg["PROMPT_NUM"], tokenizer=tokenizer,
                timeout=cfg["REQUEST_TIMEOUT"], grace=cfg["REQUEST_TIMEOUT_GRACE"],
                cooldown=cfg["ROUND_COOLDOWN_S"], e2e_mode=e2e_mode,
            )

            metrics = calculate_metrics(
                results, cfg["TTFT_SLO"], cfg["TPOT_SLO_MS"], cfg["E2E_SLO"],
                round_duration, qps_val, e2e_mode,
            )
            all_results.append({"qps": qps_val, "run": run_idx + 1, "metrics": metrics})

            round_raw = []
            for r in results:
                st = r.get("status")
                if st == "timeout_recovered":
                    slo_ok = False
                elif e2e_mode:
                    e2e_val = r.get("e2e_s")
                    slo_ok = (st == "success" and e2e_val is not None and e2e_val <= cfg["E2E_SLO"])
                else:
                    ttft = r.get("ttft_s")
                    tpot = r.get("tpot_ms")
                    slo_ok = (st == "success" and ttft is not None and ttft <= cfg["TTFT_SLO"]
                              and tpot is not None and tpot <= cfg["TPOT_SLO_MS"])

                raw_rec = {
                    "qps": qps_val, "run": run_idx + 1,
                    "user_ip": r.get("user_ip", ""),
                    "identifier": r.get("identifier", ""),  # distserve 下恒为空，保留字段以便与原 benchmark 同 schema
                    "input_tokens": r.get("input_tokens", 0),
                    "output_tokens": r.get("output_tokens", 0),
                    "ttft_s": r.get("ttft_s"),
                    "tpot_ms": r.get("tpot_ms"),
                    "e2e_s": r.get("e2e_s"),
                    "status": st or "unknown",
                    "slo_pass": slo_ok,
                    "was_over_timeout_line": r.get("was_over_timeout_line", False),
                    "was_recovered": r.get("was_recovered", False),
                }
                all_raw_results.append(raw_rec)
                round_raw.append(raw_rec)

            if per_run_fields is None:
                per_run_fields = ["qps", "run"] + list(metrics.keys())
                with open(per_run_csv_path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(per_run_fields)
            with open(per_run_csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [qps_val, run_idx + 1] + [metrics.get(k, "") for k in per_run_fields[2:]]
                )
            if cfg["SAVE_RAW_DATA"]:
                with open(raw_jsonl_path, "a", encoding="utf-8") as f:
                    for rec in round_raw:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            avg_ttft = metrics["avg_ttft_s"] * 1000 if metrics.get("avg_ttft_s") is not None else 0
            avg_ttft_server = (metrics["avg_ttft_server_s"] * 1000
                               if metrics.get("avg_ttft_server_s") is not None else 0)
            if e2e_mode:
                print(f"OK | E2E_avg={metrics.get('avg_e2e_s', 0):.2f}s | "
                      f"E2E_SLO={metrics['e2e_slo_rate'] * 100:.1f}%", end="")
            else:
                print(f"OK | TTFT={avg_ttft:.1f}ms | TTFT_srv={avg_ttft_server:.1f}ms | "
                      f"SLO_Pass={metrics['slo_pass_rate'] * 100:.1f}%", end="")
            print(f" | Req={metrics['request_throughput_per_sec']:.2f}/s"
                  f" | In={metrics['input_throughput_tokens_per_sec']:.1f} tok/s"
                  f" | Out={metrics['output_throughput_tokens_per_sec']:.1f} tok/s", end="")
            print(f" | Success={metrics['completed_count']}/{metrics['total_requests']}"
                  f" | Recov={metrics['timeout_recovered_count']}"
                  f" | Timeout={metrics['timeout_count']}"
                  f" | RoundDur={round_duration:.1f}s (theory={metrics['theoretical_round_s']:.1f}s)")

    # ==================== 汇总 ====================
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    qps_summary = {}
    for item in all_results:
        qps_summary.setdefault(item["qps"], {"metrics": []})["metrics"].append(item["metrics"])

    def _avg(ms, key):
        vals = [m[key] for m in ms if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    summary_data = []
    for qps_val in sorted(qps_summary.keys()):
        m_list = qps_summary[qps_val]["metrics"]
        if not m_list:
            continue
        avg_metrics = {
            "qps": qps_val,
            "avg_ttft_s": _avg(m_list, "avg_ttft_s"),
            "p90_ttft_s": _avg(m_list, "p90_ttft_s"),
            "avg_ttft_server_s": _avg(m_list, "avg_ttft_server_s"),
            "p90_ttft_server_s": _avg(m_list, "p90_ttft_server_s"),
            "avg_tpot_ms": _avg(m_list, "avg_tpot_ms"),
            "p90_tpot_ms": _avg(m_list, "p90_tpot_ms"),
            "avg_e2e_s": _avg(m_list, "avg_e2e_s"),
            "p90_e2e_s": _avg(m_list, "p90_e2e_s"),
            "avg_ttft_s_normal": _avg(m_list, "avg_ttft_s_normal"),
            "p90_ttft_s_normal": _avg(m_list, "p90_ttft_s_normal"),
            "avg_tpot_ms_normal": _avg(m_list, "avg_tpot_ms_normal"),
            "p90_tpot_ms_normal": _avg(m_list, "p90_tpot_ms_normal"),
            "avg_e2e_s_normal": _avg(m_list, "avg_e2e_s_normal"),
            "p90_e2e_s_normal": _avg(m_list, "p90_e2e_s_normal"),
            "ttft_slo_rate": float(np.mean([m["ttft_slo_rate"] for m in m_list])),
            "tpot_slo_rate": float(np.mean([m["tpot_slo_rate"] for m in m_list])),
            "e2e_slo_rate": float(np.mean([m["e2e_slo_rate"] for m in m_list])),
            "slo_pass_rate": float(np.mean([m["slo_pass_rate"] for m in m_list])),
            "success_rate": float(np.mean([m["success_rate"] for m in m_list])),
            "completion_rate": float(np.mean([m["completion_rate"] for m in m_list])),
            "request_throughput_per_sec": float(np.mean([m["request_throughput_per_sec"] for m in m_list])),
            "input_throughput_tokens_per_sec": float(np.mean([m["input_throughput_tokens_per_sec"] for m in m_list])),
            "output_throughput_tokens_per_sec": float(np.mean([m["output_throughput_tokens_per_sec"] for m in m_list])),
            "round_duration_s": float(np.mean([m["round_duration_s"] for m in m_list])),
            "theoretical_round_s": float(np.mean([m["theoretical_round_s"] for m in m_list])),
            "num_runs": len(m_list),
            "avg_timeout_recovered": float(np.mean([m["timeout_recovered_count"] for m in m_list])),
            "avg_timeouts": float(np.mean([m["timeout_count"] for m in m_list])),
            "avg_task_exceptions": float(np.mean([m["task_exception_count"] for m in m_list])),
            "avg_controller_errors": 0.0,
            "avg_prefill_errors": float(np.mean([m["prefill_error_count"] for m in m_list])),
            "avg_no_route": 0.0,
            "avg_stage_build_s": None,
            "avg_stage_controller_s": None,
            "avg_stage_prefill_s": _avg(m_list, "avg_stage_prefill_s"),
            "avg_stage_other_s": _avg(m_list, "avg_stage_other_s"),
            "pct_build": None,
            "pct_controller": None,
            "pct_prefill": _avg(m_list, "pct_prefill"),
            "pct_other": _avg(m_list, "pct_other"),
        }
        summary_data.append(avg_metrics)

        print(f"\nQPS={qps_val} (based on {len(m_list)} runs):")
        if e2e_mode:
            print(f"  E2E SLO attainment: {avg_metrics['e2e_slo_rate'] * 100:.1f}%")
            print(f"  Avg E2E Latency (normal/success): "
                  f"{avg_metrics['avg_e2e_s_normal']:.2f}s"
                  if avg_metrics['avg_e2e_s_normal'] is not None else "  Avg E2E Latency: N/A")
            print(f"  Avg E2E Latency (completed): {avg_metrics['avg_e2e_s']:.2f}s"
                  if avg_metrics['avg_e2e_s'] is not None else "")
        else:
            print(f"  TTFT SLO attainment: {avg_metrics['ttft_slo_rate'] * 100:.1f}%")
            print(f"  TPOT SLO attainment: {avg_metrics['tpot_slo_rate'] * 100:.1f}%")
            print(f"  Avg TTFT (normal): {avg_metrics['avg_ttft_s_normal'] * 1000:.1f}ms"
                  if avg_metrics['avg_ttft_s_normal'] is not None else "  Avg TTFT (normal): N/A")
            print(f"  Avg TTFT (completed, incl. recovered): "
                  f"{avg_metrics['avg_ttft_s'] * 1000:.1f}ms"
                  if avg_metrics['avg_ttft_s'] is not None else "")
            print(f"  Avg TTFT server-side (POST -> first token): "
                  f"{avg_metrics['avg_ttft_server_s'] * 1000:.1f}ms"
                  if avg_metrics['avg_ttft_server_s'] is not None else "  Avg TTFT server-side: N/A")
        print(f"  Combined SLO pass rate: {avg_metrics['slo_pass_rate'] * 100:.1f}%")
        print(f"  Success rate (strict) : {avg_metrics['success_rate'] * 100:.1f}%")
        print(f"  Completion rate       : {avg_metrics['completion_rate'] * 100:.1f}%")
        print(f"  Throughput (SLO pass) : {avg_metrics['request_throughput_per_sec']:.2f} req/s, "
              f"in {avg_metrics['input_throughput_tokens_per_sec']:.1f} tok/s, "
              f"out {avg_metrics['output_throughput_tokens_per_sec']:.1f} tok/s")
        print(f"  Round duration: {avg_metrics['round_duration_s']:.1f}s "
              f"(theory={avg_metrics['theoretical_round_s']:.1f}s)")
        print(f"  Timeout recovered: {avg_metrics['avg_timeout_recovered']:.1f}/round")
        print(f"  Timeouts: {avg_metrics['avg_timeouts']:.1f}/round")
        print(f"  Errors: Prefill={avg_metrics['avg_prefill_errors']:.1f}/round")

    csv_path = output_dir / f"distserve_benchmark_{timestamp}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "QPS",
            "Avg_TTFT_s", "P90_TTFT_s",
            "Avg_TTFT_server_s", "P90_TTFT_server_s",
            "Avg_TPOT_ms", "P90_TPOT_ms",
            "Avg_E2E_s", "P90_E2E_s",
            "Avg_TTFT_s_Normal", "P90_TTFT_s_Normal",
            "Avg_TPOT_ms_Normal", "P90_TPOT_ms_Normal",
            "Avg_E2E_s_Normal", "P90_E2E_s_Normal",
            "TTFT_SLO_Rate_%", "TPOT_SLO_Rate_%", "E2E_SLO_Rate_%",
            "SLO_Pass_Rate_%", "Success_Rate_%", "Completion_Rate_%",
            "Request_Tput_req_s", "Input_Tput_tok_s", "Output_Tput_tok_s",
            "Avg_Stage_Build_s", "Avg_Stage_Controller_s", "Avg_Stage_Prefill_s", "Avg_Stage_Other_s",
            "Pct_Build_%", "Pct_Controller_%", "Pct_Prefill_%", "Pct_Other_%",
            "Avg_Timeout_Recovered", "Avg_Timeouts", "Avg_Task_Exceptions",
            "Avg_Controller_Errors", "Avg_Prefill_Errors", "Avg_No_Route",
            "Avg_Round_Duration_s", "Theoretical_Round_s", "Num_Runs",
        ])
        for row in summary_data:
            def _fmt(v):
                return v if v is not None else ""
            writer.writerow([
                row["qps"],
                _fmt(row["avg_ttft_s"]), _fmt(row["p90_ttft_s"]),
                _fmt(row["avg_ttft_server_s"]), _fmt(row["p90_ttft_server_s"]),
                _fmt(row["avg_tpot_ms"]), _fmt(row["p90_tpot_ms"]),
                _fmt(row["avg_e2e_s"]), _fmt(row["p90_e2e_s"]),
                _fmt(row["avg_ttft_s_normal"]), _fmt(row["p90_ttft_s_normal"]),
                _fmt(row["avg_tpot_ms_normal"]), _fmt(row["p90_tpot_ms_normal"]),
                _fmt(row["avg_e2e_s_normal"]), _fmt(row["p90_e2e_s_normal"]),
                row["ttft_slo_rate"] * 100, row["tpot_slo_rate"] * 100, row["e2e_slo_rate"] * 100,
                row["slo_pass_rate"] * 100, row["success_rate"] * 100, row["completion_rate"] * 100,
                row["request_throughput_per_sec"],
                row["input_throughput_tokens_per_sec"],
                row["output_throughput_tokens_per_sec"],
                _fmt(row["avg_stage_build_s"]), _fmt(row["avg_stage_controller_s"]),
                _fmt(row["avg_stage_prefill_s"]), _fmt(row["avg_stage_other_s"]),
                _fmt(row["pct_build"]), _fmt(row["pct_controller"]),
                _fmt(row["pct_prefill"]), _fmt(row["pct_other"]),
                row["avg_timeout_recovered"], row["avg_timeouts"], row["avg_task_exceptions"],
                row["avg_controller_errors"], row["avg_prefill_errors"], row["avg_no_route"],
                row["round_duration_s"], row["theoretical_round_s"], row["num_runs"],
            ])
    print(f"\n✅ Summary CSV saved: {csv_path}")

    generate_plots(summary_data, all_raw_results, output_dir, timestamp, e2e_mode)

    run_config.update({
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - started_ts, 1),
        "artifacts": {
            "summary_csv": str(csv_path),
            "per_run_csv": str(per_run_csv_path),
            "raw_jsonl": str(raw_jsonl_path) if cfg["SAVE_RAW_DATA"] else None,
            "run_config": str(run_config_path),
            "output_dir": str(output_dir),
        },
    })
    _save_json(run_config_path, run_config)

    print("\n" + "=" * 70)
    print("DistServe benchmark completed!")
    print(f"Target      : http://{cfg['DISTSERVE_HOST']}:{cfg['DISTSERVE_PORT']}")
    print(f"Summary CSV : {csv_path}")
    print(f"Per-run CSV : {per_run_csv_path}")
    if cfg["SAVE_RAW_DATA"]:
        print(f"Raw JSONL   : {raw_jsonl_path}")
    print(f"Config      : {run_config_path}")
    print(f"Output dir  : {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
