#!/usr/bin/env python3
"""
Direct benchmark with per-stage timing and token length filtering.
Filters requests by input/output token length to test impact of token size on TTFT.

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
    "TRACE_PATH": "/workspace/llm-stack/BurstGPT/data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv",

    "TRACE_OFFSET": 0,

    # ---------- Token 长度过滤 ----------
    "MIN_INPUT_TOKENS": 1,
    "MAX_INPUT_TOKENS": 1024,
    "MIN_OUTPUT_TOKENS": 1,
    "MAX_OUTPUT_TOKENS": 512,

    # ---------- 基准测试参数 ----------
    "MIN_QPS": 5.0,
    "MAX_QPS": 15.0,
    "QPS_STEP": 2.0,
    "PROMPT_NUM": 500,
    "NUM_RUNS": 3,
    "REQUEST_TIMEOUT": 120.0,

    "TTFT_SLO": 1.5,
    "TPOT_SLO_MS": 50.0,

    "OUTPUT_DIR": "benchmark_results_direct_timed",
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
        absolute_offset: float,          # 相对于本轮开始的绝对时间偏移（秒）
        user_ip: str,
        tokenizer,
        timeout: float = 120.0,
        region: int = 4,
) -> dict:
    """
    发送单个请求，并测量各阶段耗时。
    absolute_offset: 从本轮开始到该请求应该发送的绝对时间偏移（即 i / QPS）
    """
    # 等待到预定的发送时刻
    await asyncio.sleep(absolute_offset)

    t_start = time.time()

    # 1. Build Identifier
    t_build_start = time.time()
    input_len = len(prompt) // 2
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
            "stage_build_s": time.time() - t_build_start,
            "stage_controller_s": None,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "tpot_ms": None,
            "tokens": 0,
            "e2e_s": time.time() - t_start,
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
            "stage_build_s": stage_build_s,
            "stage_controller_s": time.time() - t_controller_start,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "tpot_ms": None,
            "tokens": 0,
            "e2e_s": time.time() - t_start,
            "error": f"Controller: {e}"
        }

    prefill_ip = route_result.get("target_prefill_ip")
    prefill_port = route_result.get("target_prefill_port")
    if not prefill_ip or not prefill_port:
        return {
            "status": "no_route",
            "ttft_s": None,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "tpot_ms": None,
            "tokens": 0,
            "e2e_s": time.time() - t_start,
            "error": f"No route: {route_result}"
        }

    unique_prefix = f"[{int(time.time() * 1000000)}_{random.randint(1000, 9999)}] "
    modified_prompt = unique_prefix + prompt

    # 3. Forward to Prefill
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
    first_chunk_time = None
    full_response_text = ""
    num_output_tokens = 0
    status = "success"
    error_msg = None

    try:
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
                    "stage_build_s": stage_build_s,
                    "stage_controller_s": stage_controller_s,
                    "stage_prefill_s": t_prefill_end - t_prefill_start,
                    "stage_other_s": None,
                    "tpot_ms": None,
                    "tokens": 0,
                    "e2e_s": time.time() - t_start,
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
        stage_prefill_s = t_prefill_end - t_prefill_start
        total_time = t_prefill_end - t_start

        if full_response_text and tokenizer:
            num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))

        tpot_ms = None
        if num_output_tokens > 1 and first_chunk_time is not None:
            tpot_ms = ((total_time - first_chunk_time) / (num_output_tokens - 1)) * 1000.0

        ttft_s = first_chunk_time if first_chunk_time is not None else None

        if ttft_s is not None:
            stage_other_s = max(0, ttft_s - stage_build_s - stage_controller_s - stage_prefill_s)
        else:
            stage_other_s = None

        return {
            "status": status,
            "ttft_s": ttft_s,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": stage_prefill_s,
            "stage_other_s": stage_other_s,
            "tpot_ms": tpot_ms,
            "tokens": num_output_tokens,
            "e2e_s": total_time,
            "error": error_msg,
        }

    except asyncio.TimeoutError:
        t_prefill_end = time.time()
        return {
            "status": "timeout",
            "ttft_s": None,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "tpot_ms": None,
            "tokens": 0,
            "e2e_s": time.time() - t_start,
            "error": "timeout"
        }
    except Exception as e:
        t_prefill_end = time.time()
        return {
            "status": "exception",
            "ttft_s": None,
            "stage_build_s": stage_build_s,
            "stage_controller_s": stage_controller_s,
            "stage_prefill_s": t_prefill_end - t_prefill_start,
            "stage_other_s": None,
            "tpot_ms": None,
            "tokens": 0,
            "e2e_s": time.time() - t_start,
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
):
    """一轮测试，所有请求严格按照 QPS 间隔发出，无额外并发限制"""
    async with aiohttp.ClientSession() as session:
        tasks = []
        query_time = 0.0  # 累积的时间偏移

        for i in range(num_requests):
            prompt_text, in_tokens, out_tokens, query_time = get_next_request(
                trace=trace,
                query_id=i,
                prompt_pool=prompt_pool,
                qps=qps,
                query_time=query_time,
            )
            user_ip = generate_user_ip()

            # 使用 asyncio.create_task 直接创建任务，避免闭包陷阱
            task = asyncio.create_task(
                send_one_request_timed(
                    session=session,
                    model=model,
                    prompt=prompt_text,
                    max_tokens=out_tokens,
                    absolute_offset=query_time,
                    user_ip=user_ip,
                    tokenizer=tokenizer,
                    timeout=timeout,
                    region=region,
                )
            )
            tasks.append(task)

        round_start = time.time()
        results = await asyncio.gather(*tasks)
        round_duration = time.time() - round_start

    return results, round_duration


# ==================== Metrics ====================
def calculate_metrics(results, ttft_slo, tpot_slo_ms, round_duration_s, qps):
    """
    计算各项指标。
    新增 qps 参数用于计算合理的 Goodput = qps * slo_pass_rate
    """
    success = [r for r in results if r["status"] == "success"]
    success_count = len(success)

    ttfts = [r["ttft_s"] for r in success if r["ttft_s"] is not None]
    tpots_ms = [r["tpot_ms"] for r in success if r["tpot_ms"] is not None]

    stage_build = [r["stage_build_s"] for r in success if r["ttft_s"] is not None and r["stage_build_s"] is not None]
    stage_controller = [r["stage_controller_s"] for r in success if
                        r["ttft_s"] is not None and r["stage_controller_s"] is not None]
    stage_prefill = [r["stage_prefill_s"] for r in success if
                     r["ttft_s"] is not None and r["stage_prefill_s"] is not None]
    stage_other = [r["stage_other_s"] for r in success if r["ttft_s"] is not None and r["stage_other_s"] is not None]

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
        "pct_build": np.mean(
            [b / t for b, t in zip(stage_build, ttfts) if t > 0]) * 100 if stage_build and ttfts else None,
        "pct_controller": np.mean(
            [c / t for c, t in zip(stage_controller, ttfts) if t > 0]) * 100 if stage_controller and ttfts else None,
        "pct_prefill": np.mean(
            [p / t for p, t in zip(stage_prefill, ttfts) if t > 0]) * 100 if stage_prefill and ttfts else None,
        "pct_other": np.mean(
            [o / t for o, t in zip(stage_other, ttfts) if t > 0]) * 100 if stage_other and ttfts else None,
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

    slo_pass_count = sum(
        1 for r in success
        if r["ttft_s"] is not None and r["ttft_s"] <= ttft_slo
        and r["tpot_ms"] is not None and r["tpot_ms"] <= tpot_slo_ms
    )
    metrics["slo_pass_count"] = slo_pass_count
    metrics["slo_pass_rate"] = slo_pass_count / len(results) if results else 0.0

    # ========== 修改点：Goodput 使用 QPS * SLO达标率 ==========
    # 原逻辑：metrics["request_goodput"] = slo_pass_count / round_duration_s if round_duration_s > 0 else 0.0
    # 新逻辑：有效吞吐量 = 设定QPS * SLO达标率
    metrics["request_goodput"] = qps * metrics["slo_pass_rate"]

    metrics["success_rate"] = success_count / len(results) if results else 0.0

    return metrics


# ==================== Plotting ====================
def generate_plots(summary_data, output_dir, timestamp):
    try:
        import matplotlib.pyplot as plt

        valid_data = [r for r in summary_data if r["avg_ttft_s"] is not None]
        if not valid_data:
            return

        x_qps = [r["qps"] for r in valid_data]

        fig, ax = plt.subplots(figsize=(10, 6))
        y = [r["ttft_slo_rate"] * 100 for r in valid_data]
        ax.plot(x_qps, y, marker='o', linewidth=2, markersize=8, color='blue')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("TTFT SLO Attainment (%)", fontsize=12)
        ax.set_title("TTFT SLO Attainment vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        fig.savefig(output_dir / f"ttft_slo_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        y = [r["slo_pass_rate"] * 100 for r in valid_data]
        ax.plot(x_qps, y, marker='s', linewidth=2, markersize=8, color='green')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("Combined SLO Pass Rate (%)", fontsize=12)
        ax.set_title("SLO Pass Rate (TTFT & TPOT) vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 105])
        fig.savefig(output_dir / f"slo_pass_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        y = [r["request_goodput"] for r in valid_data]
        ax.plot(x_qps, y, marker='^', linewidth=2, markersize=8, color='red')
        ax.set_xlabel("Request Rate (QPS)", fontsize=12)
        ax.set_ylabel("Goodput (SLO-passing req/s)", fontsize=12)
        ax.set_title("Request Goodput vs QPS", fontsize=14)
        ax.grid(True, alpha=0.3)
        fig.savefig(output_dir / f"goodput_{timestamp}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 6))
        x_pos = np.arange(len(valid_data))
        width = 0.6

        build_vals = [r.get("avg_stage_build_s", 0) or 0 for r in valid_data]
        ctrl_vals = [r.get("avg_stage_controller_s", 0) or 0 for r in valid_data]
        prefill_vals = [r.get("avg_stage_prefill_s", 0) or 0 for r in valid_data]
        other_vals = [r.get("avg_stage_other_s", 0) or 0 for r in valid_data]

        if any(build_vals) or any(ctrl_vals) or any(prefill_vals) or any(other_vals):
            ax.bar(x_pos, build_vals, width, label='Build Identifier', color='#FFD700')
            ax.bar(x_pos, ctrl_vals, width, bottom=build_vals, label='Query Controller', color='#FF6B6B')
            bottom2 = [b + c for b, c in zip(build_vals, ctrl_vals)]
            ax.bar(x_pos, prefill_vals, width, bottom=bottom2, label='Prefill Processing', color='#4ECDC4')
            bottom3 = [b + c + p for b, c, p in zip(build_vals, ctrl_vals, prefill_vals)]
            ax.bar(x_pos, other_vals, width, bottom=bottom3, label='Other Overhead', color='#95A5A6')

            ax.set_xlabel("Request Rate (QPS)", fontsize=12)
            ax.set_ylabel("Average TTFT Breakdown (seconds)", fontsize=12)
            ax.set_title("TTFT Stage Breakdown by QPS", fontsize=14)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_qps)
            ax.legend(loc='upper left')
            ax.grid(True, alpha=0.3, axis='y')
            fig.savefig(output_dir / f"stage_breakdown_{timestamp}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"✅ Stage breakdown plot generated")

    except ImportError:
        print("⚠️ matplotlib not installed, skipping plots")
    except Exception as e:
        print(f"⚠️ Plot generation failed: {e}")


# ==================== Main ====================
async def main():
    cfg = CONFIG

    output_dir = Path(cfg["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("Direct Benchmark with Per-Stage Timing & Token Filtering")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Controller: {cfg['CONTROLLER_HOST']}:{cfg['CONTROLLER_PORT']}")
    print(f"Trace offset: {cfg['TRACE_OFFSET']}")
    print(f"Token filter: input=[{cfg['MIN_INPUT_TOKENS']}, {cfg['MAX_INPUT_TOKENS']}], "
          f"output=[{cfg['MIN_OUTPUT_TOKENS']}, {cfg['MAX_OUTPUT_TOKENS']}]")
    print("=" * 70)

    print("\nLoading data...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["TOKENIZER_PATH"])
    trace = load_trace(
        trace_path=cfg["TRACE_PATH"],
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
    print(f"TTFT SLO: {cfg['TTFT_SLO']}s")
    print(f"TPOT SLO: {cfg['TPOT_SLO_MS']}ms")
    print("=" * 70)

    all_results = []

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
            )

            # 传入 qps_val 用于计算 Goodput
            metrics = calculate_metrics(results, cfg["TTFT_SLO"], cfg["TPOT_SLO_MS"], round_duration, qps_val)

            all_results.append({
                "qps": qps_val,
                "run": run_idx + 1,
                "metrics": metrics,
            })

            avg_ttft = metrics["avg_ttft_s"] * 1000 if metrics["avg_ttft_s"] is not None else 0
            slo_pass = metrics["slo_pass_rate"] * 100

            stage_str = ""
            if metrics.get("avg_stage_build_s") is not None:
                build_ms = metrics["avg_stage_build_s"] * 1000
                ctrl_ms = metrics["avg_stage_controller_s"] * 1000
                prefill_ms = metrics["avg_stage_prefill_s"] * 1000
                other_ms = metrics["avg_stage_other_s"] * 1000 if metrics["avg_stage_other_s"] is not None else 0
                stage_str = (
                    f" | Build={build_ms:.1f}ms({metrics.get('pct_build', 0):.1f}%) "
                    f"Ctrl={ctrl_ms:.1f}ms({metrics.get('pct_controller', 0):.1f}%) "
                    f"Prefill={prefill_ms:.1f}ms({metrics.get('pct_prefill', 0):.1f}%) "
                    f"Other={other_ms:.1f}ms({metrics.get('pct_other', 0):.1f}%)"
                )

            print(
                f"OK | TTFT={avg_ttft:.1f}ms | TTFT SLO={metrics['ttft_slo_rate'] * 100:.1f}% | "
                f"SLO Pass={slo_pass:.1f}% | Success={metrics['successful']}/{metrics['total_requests']}{stage_str}"
            )

            await asyncio.sleep(0.5)

    # ==================== Summary ====================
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
            "avg_ttft_s": np.mean([m["avg_ttft_s"] for m in m_list if m["avg_ttft_s"] is not None]) if any(
                m["avg_ttft_s"] is not None for m in m_list) else None,
            "p90_ttft_s": np.mean([m["p90_ttft_s"] for m in m_list if m["p90_ttft_s"] is not None]) if any(
                m["p90_ttft_s"] is not None for m in m_list) else None,
            "avg_tpot_ms": np.mean([m["avg_tpot_ms"] for m in m_list if m["avg_tpot_ms"] is not None]) if any(
                m["avg_tpot_ms"] is not None for m in m_list) else None,
            "p90_tpot_ms": np.mean([m["p90_tpot_ms"] for m in m_list if m["p90_tpot_ms"] is not None]) if any(
                m["p90_tpot_ms"] is not None for m in m_list) else None,
            "ttft_slo_rate": np.mean([m["ttft_slo_rate"] for m in m_list]) if m_list else 0,
            "tpot_slo_rate": np.mean([m["tpot_slo_rate"] for m in m_list]) if m_list else 0,
            "slo_pass_rate": np.mean([m["slo_pass_rate"] for m in m_list]) if m_list else 0,
            "success_rate": np.mean([m["success_rate"] for m in m_list]) if m_list else 0,
            "request_goodput": np.mean([m["request_goodput"] for m in m_list]) if m_list else 0,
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

        print(f"\nQPS={qps_val} (based on {len(m_list)} runs):")
        print(f"  TTFT SLO attainment: {avg_metrics['ttft_slo_rate'] * 100:.1f}%")
        print(f"  Combined SLO pass rate: {avg_metrics['slo_pass_rate'] * 100:.1f}%")
        print(f"  Request Goodput: {avg_metrics['request_goodput']:.2f} req/s")
        print(f"  Avg no_route per round: {avg_metrics['avg_no_route']:.1f}")

        if avg_metrics["avg_ttft_s"]:
            print(f"  Avg TTFT: {avg_metrics['avg_ttft_s'] * 1000:.1f}ms")
            print(f"  P90 TTFT: {avg_metrics['p90_ttft_s'] * 1000:.1f}ms")
            build_ms = avg_metrics["avg_stage_build_s"] * 1000 if avg_metrics["avg_stage_build_s"] else 0
            ctrl_ms = avg_metrics["avg_stage_controller_s"] * 1000 if avg_metrics["avg_stage_controller_s"] else 0
            prefill_ms = avg_metrics["avg_stage_prefill_s"] * 1000 if avg_metrics["avg_stage_prefill_s"] else 0
            other_ms = avg_metrics["avg_stage_other_s"] * 1000 if avg_metrics["avg_stage_other_s"] else 0
            pct_b = avg_metrics["pct_build"] if avg_metrics["pct_build"] else 0
            pct_c = avg_metrics["pct_controller"] if avg_metrics["pct_controller"] else 0
            pct_p = avg_metrics["pct_prefill"] if avg_metrics["pct_prefill"] else 0
            pct_o = avg_metrics["pct_other"] if avg_metrics["pct_other"] else 0
            print(f"  Stage breakdown:")
            print(f"    Build Identifier: {build_ms:.1f}ms ({pct_b:.1f}% of TTFT)")
            print(f"    Query Controller: {ctrl_ms:.1f}ms ({pct_c:.1f}% of TTFT)")
            print(f"    Prefill Processing: {prefill_ms:.1f}ms ({pct_p:.1f}% of TTFT)")
            print(f"    Other (network/overhead): {other_ms:.1f}ms ({pct_o:.1f}% of TTFT)")
        print(f"  Success rate: {avg_metrics['success_rate'] * 100:.1f}%")
        print(
            f"  Errors: Ctrl={avg_metrics['avg_controller_errors']:.1f}, Prefill={avg_metrics['avg_prefill_errors']:.1f}/round")

    # ==================== Save CSV ====================
    csv_path = output_dir / f"direct_benchmark_timed_{timestamp}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "QPS", "Avg_TTFT_s", "P90_TTFT_s", "Avg_TPOT_ms", "P90_TPOT_ms",
            "TTFT_SLO_Rate_%", "TPOT_SLO_Rate_%", "SLO_Pass_Rate_%",
            "Success_Rate_%", "Request_Goodput",
            "Avg_Stage_Build_s", "Avg_Stage_Controller_s", "Avg_Stage_Prefill_s", "Avg_Stage_Other_s",
            "Pct_Build_%", "Pct_Controller_%", "Pct_Prefill_%", "Pct_Other_%",
            "Avg_Controller_Errors", "Avg_Prefill_Errors", "Avg_No_Route",
            "Avg_Round_Duration_s", "Num_Runs"
        ])
        for row in summary_data:
            writer.writerow([
                row["qps"],
                row["avg_ttft_s"] if row["avg_ttft_s"] is not None else "",
                row["p90_ttft_s"] if row["p90_ttft_s"] is not None else "",
                row["avg_tpot_ms"] if row["avg_tpot_ms"] is not None else "",
                row["p90_tpot_ms"] if row["p90_tpot_ms"] is not None else "",
                row["ttft_slo_rate"] * 100 if row["ttft_slo_rate"] is not None else "",
                row["tpot_slo_rate"] * 100 if row["tpot_slo_rate"] is not None else "",
                row["slo_pass_rate"] * 100 if row["slo_pass_rate"] is not None else "",
                row["success_rate"] * 100 if row["success_rate"] is not None else "",
                row["request_goodput"] if row["request_goodput"] is not None else "",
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

    print(f"\n✅ CSV saved: {csv_path}")

    generate_plots(summary_data, output_dir, timestamp)

    print("\n" + "=" * 70)
    print("Direct benchmark with timing and filtering completed!")
    print(f"CSV: {csv_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())