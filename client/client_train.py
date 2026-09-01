#!/usr/bin/env python3
"""
批次突发客户端脚本（支持数据集循环模式，用于 DRL 阶梯式对比测试）

核心机制：
  1. 分批次发送（BATCH_SIZE 可调）
  2. 每批内部：按 QPS 均匀发送，所有请求同时存在（制造突发压力）
  3. 批次之间：等待上一批基本完成（WAIT_FOR_COMPLETION_RATIO）再发下一批
  4. 超时保护：单个请求超时自动放弃
  5. 数据集循环模式：每隔 RESET_INTERVAL_BATCHES 批重置 trace 索引，
     保证后续批次与前面某批的请求完全相同，便于对比模型提升。

依赖：pip install aiohttp pandas numpy transformers
"""

import asyncio
import time
import json
import sys
from dataclasses import dataclass
from typing import Optional

import aiohttp
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

# ==================== 全局配置 ====================
USER_GATEWAY_HOST = "127.0.0.1"
USER_GATEWAY_PORT = 8080
CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 50052
USER_REGION = 4

MODEL = "DeepSeek-R1-Distill-Qwen-7B"
TOKENIZER_PATH = "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
SHAREGPT_JSON = "preprocess_data/shareGPT.json"
TRACE_PATH = "../data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv"

# ==================== 批次突发参数 ====================
BATCH_SIZE = 50                 # 每批请求数
QPS_PER_BATCH = 10.0             # 每批内的发送速率（旧版模式）
REQUEST_TIMEOUT = 120.0          # 单个请求超时（秒）
TOTAL_BATCHES = 300               # 总批次数（总请求 = BATCH_SIZE * TOTAL_BATCHES）
WAIT_FOR_COMPLETION_RATIO = 0.95 # 完成 95% 即认为该批完成，可以发下一批
ENABLE_REWARD_PUSH = True

# ==================== 数据集循环模式（核心新增）====================
DATASET_LOOP_MODE = True         # True: 每隔 N 批重置 trace 索引，从头开始取数据
RESET_INTERVAL_BATCHES = 100       # 每 3 批重置一次（与 inference_sync_freq 配合，使每轮重置对应一次模型更新）
                                 # 建议设置为 controller.yaml 中 inference_sync_freq 的整数倍或相等

# ==================== 内部状态 ====================
total_requests = BATCH_SIZE * TOTAL_BATCHES

def estimate_training_info():
    interval = 64  # controller.yaml 的 train_trigger_interval
    total = BATCH_SIZE * TOTAL_BATCHES
    sessions = total // interval
    print("=" * 70)
    print("📊 预估训练信息（批次突发模式 + 数据集循环）")
    print(f"  批次大小: {BATCH_SIZE}")
    print(f"  批次数: {TOTAL_BATCHES}")
    print(f"  总请求数: {total}")
    print(f"  每批内 QPS: {QPS_PER_BATCH}")
    print(f"  触发阈值: {interval} 条/次")
    print(f"  预计训练会话: {sessions} 次")
    print(f"  预计训练步数: {sessions * 10} 步")
    if DATASET_LOOP_MODE:
        print(f"  🔄 数据集循环模式: 每 {RESET_INTERVAL_BATCHES} 批重置一次")
    print("=" * 70)


# ==================== 数据加载 ====================
def load_trace(trace_path, prompt_num=None, scale=1.0):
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
        raise ValueError("不支持的格式")
    df["Request tokens"] = pd.to_numeric(df["Request tokens"], errors="coerce").clip(lower=1).astype(int)
    df["Response tokens"] = pd.to_numeric(df["Response tokens"], errors="coerce").clip(lower=1).astype(int)
    df = df.dropna().sort_values("Timestamp").reset_index(drop=True)
    if prompt_num and prompt_num > 0:
        df = df.head(prompt_num).copy()
    print(f"Trace 加载完成: {len(df)} 条")
    return df


def load_prompt_pool(sharegpt_json_path):
    with open(sharegpt_json_path, "r") as f:
        data = json.load(f)
    inputs = []
    for idx, item in data.items():
        inputs.append((item["prompt"], item["len_prompt"], item["len_output"]))
    inputs.sort(key=lambda x: (x[1], x[2]))
    print(f"Prompt 池加载完成: {len(inputs)} 条")
    return inputs


def get_next_request(trace, query_id, prompt_pool, qps, query_time):
    """从 trace 中取长度，从 prompt_pool 匹配文本，按 QPS 计算发送间隔"""
    if query_id < len(trace):
        target_in_tokens = int(trace.at[query_id, "Request tokens"])
        target_out_tokens = int(trace.at[query_id, "Response tokens"])
    else:
        # 超出 trace 长度时循环（由调用者控制）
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
    delta_time = 1.0 / qps
    query_time += delta_time
    return prompt_text, target_in_tokens, target_out_tokens, delta_time, query_time


# ==================== 生成唯一 IP ====================
import time as _time
_process_start_ts = int(_time.time())
_request_counter = 0


def generate_user_ip():
    global _request_counter
    _request_counter += 1
    c = _request_counter
    return f"10.{c & 0xFF}.{_process_start_ts & 0xFF}.{(c >> 8) & 0xFF}"


# ==================== Push Reward ====================
async def push_reward(session, user_ip, ttft_ms, tpot_ms):
    reward_url = f"http://{CONTROLLER_HOST}:{CONTROLLER_PORT}/v1/drl/reward"
    payload = {"user_ip": user_ip, "ttft": ttft_ms, "tpot": tpot_ms}
    try:
        async with session.post(reward_url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                print(f"[WARN] Reward push {resp.status}: {text[:100]}")
    except Exception as e:
        print(f"[WARN] Reward push exception: {e}")


# ==================== 发送单个请求（批次突发模式） ====================
async def send_one_request_batch(session, request_id, prompt, output_tokens, sleep_time,
                                 user_ip, tokenizer, batch_idx):
    """每批内的请求发送（按 QPS 错开，但所有请求同时存在）"""
    if sleep_time > 0:
        await asyncio.sleep(sleep_time)

    url = f"http://{USER_GATEWAY_HOST}:{USER_GATEWAY_PORT}/v1/chat/completions"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": int(output_tokens),
        "temperature": 0.0,
    }
    headers = {"X-User-IP": user_ip, "X-Region": str(USER_REGION)}

    start_time = time.time()
    first_chunk_time = None
    full_response_text = ""
    num_output_tokens = 0
    tpot = None

    try:
        async with session.post(url, json=payload, headers=headers,
                                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                print(f"[ERROR] {user_ip} HTTP {resp.status}: {error_text[:100]}")
                return {"status": "http_error", "user_ip": user_ip, "ttft": None}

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
                                first_chunk_time = time.time() - start_time
                                first_chunk_received = True
                            full_response_text += delta_content
                        except json.JSONDecodeError:
                            continue

            end_time = time.time()
            total_time = end_time - start_time

            if full_response_text and tokenizer:
                num_output_tokens = len(tokenizer.encode(full_response_text, add_special_tokens=False))

            if num_output_tokens > 1 and first_chunk_time is not None:
                tpot = (total_time - first_chunk_time) / (num_output_tokens - 1)

            # 推送 reward（仅当 TTFT 有效）
            ttft_valid = (first_chunk_time is not None and 0 < first_chunk_time < 600.0)
            if ENABLE_REWARD_PUSH and ttft_valid:
                ttft_ms = first_chunk_time * 1000.0
                tpot_ms = (tpot * 1000.0) if tpot is not None else 0.0
                await push_reward(session, user_ip, ttft_ms, tpot_ms)

            return {
                "status": "success",
                "user_ip": user_ip,
                "ttft": first_chunk_time,
                "tpot": tpot,
                "tokens": num_output_tokens,
            }

    except asyncio.TimeoutError:
        print(f"[超时] {user_ip} 超时 ({REQUEST_TIMEOUT}s)")
        return {"status": "timeout", "user_ip": user_ip, "ttft": None}
    except Exception as e:
        print(f"[ERROR] {user_ip}: {e}")
        return {"status": "exception", "user_ip": user_ip, "ttft": None}


# ==================== 发送一个批次（带数据集循环） ====================
async def send_one_batch(batch_idx, session, trace, prompt_pool, tokenizer, base_offset=0):
    """
    发送一个批次。
    base_offset: 全局偏移量（当 DATASET_LOOP_MODE 开启时，每轮重置会改变 base_offset）
    """
    print(f"\n📦 批次 {batch_idx + 1}/{TOTAL_BATCHES} 启动... (BATCH_SIZE={BATCH_SIZE})")

    tasks = []
    query_time = 0.0
    # 每个批次内的 query_id 从 base_offset 开始，连续递增
    base_id = base_offset + batch_idx * BATCH_SIZE

    for i in range(BATCH_SIZE):
        query_id = base_id + i
        prompt_text, _, out_tokens, delta_time, query_time = get_next_request(
            trace=trace,
            query_id=query_id % len(trace),  # 永远不越界，实现循环
            prompt_pool=prompt_pool,
            qps=QPS_PER_BATCH,
            query_time=query_time,
        )
        user_ip = generate_user_ip()
        sleep_time = i / QPS_PER_BATCH  # 按 QPS 错开发送时刻

        tasks.append(send_one_request_batch(
            session=session,
            request_id=query_id,
            prompt=prompt_text,
            output_tokens=out_tokens,
            sleep_time=sleep_time,
            user_ip=user_ip,
            tokenizer=tokenizer,
            batch_idx=batch_idx,
        ))

    start_time = time.time()
    results = await asyncio.gather(*tasks)
    batch_duration = time.time() - start_time

    # 统计该批次
    success = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] != "success"]
    timeout = [r for r in results if r["status"] == "timeout"]
    ttfts = [r["ttft"] for r in success if r["ttft"] is not None]

    print(f"📦 批次 {batch_idx + 1} 完成:")
    print(f"   耗时: {batch_duration:.1f}s")
    print(f"   成功: {len(success)}/{BATCH_SIZE}, 失败: {len(failed)}, 超时: {len(timeout)}")
    if ttfts:
        print(f"   TTFT: avg={np.mean(ttfts)*1000:.1f}ms, "
              f"p50={np.percentile(ttfts, 50)*1000:.1f}ms, "
              f"p90={np.percentile(ttfts, 90)*1000:.1f}ms")

    return results


# ==================== 主函数 ====================
async def main():
    global total_requests

    print("=" * 70)
    print("🚀 批次突发训练客户端（支持数据集循环）")
    print(f"  每批请求数: {BATCH_SIZE}")
    print(f"  批次数: {TOTAL_BATCHES}")
    print(f"  总请求数: {BATCH_SIZE * TOTAL_BATCHES}")
    print(f"  每批内 QPS: {QPS_PER_BATCH}")
    print(f"  请求超时: {REQUEST_TIMEOUT}s")
    if DATASET_LOOP_MODE:
        print(f"  🔄 数据集循环模式: 每 {RESET_INTERVAL_BATCHES} 批重置 trace 索引")
    else:
        print(f"  ➡️  顺序模式: 连续取数据，不重置")
    print("=" * 70)

    estimate_training_info()

    print("\n加载数据...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    # 一次性加载足够多的数据（至少够一轮循环）
    trace = load_trace(TRACE_PATH, prompt_num=BATCH_SIZE * TOTAL_BATCHES)
    prompt_pool = load_prompt_pool(SHAREGPT_JSON)

    all_results = []
    # 用于控制数据集循环的偏移量
    base_offset = 0
    batch_counter = 0

    async with aiohttp.ClientSession() as session:
        for batch_idx in range(TOTAL_BATCHES):
            # ========== 数据集循环逻辑 ==========
            if DATASET_LOOP_MODE and batch_idx > 0 and batch_idx % RESET_INTERVAL_BATCHES == 0:
                # 每隔 RESET_INTERVAL_BATCHES 批重置 base_offset，
                # 使得接下来的批次从头开始取数据
                base_offset = 0
                print(f"🔄 数据集重置 (batch {batch_idx+1})，trace 索引回到 0")

            # 发送当前批次（使用当前 base_offset）
            results = await send_one_batch(
                batch_idx=batch_idx,
                session=session,
                trace=trace,
                prompt_pool=prompt_pool,
                tokenizer=tokenizer,
                base_offset=base_offset,
            )
            all_results.extend(results)

            # 更新 base_offset：每批结束后，偏移量增加 BATCH_SIZE，实现连续推进
            base_offset += BATCH_SIZE

            # 批次间隔（等待上一批基本完成）
            if WAIT_FOR_COMPLETION_RATIO > 0 and batch_idx < TOTAL_BATCHES - 1:
                completed = len([r for r in results if r["status"] == "success"])
                target = int(BATCH_SIZE * WAIT_FOR_COMPLETION_RATIO)
                if completed < target:
                    wait_time = min(30.0, BATCH_SIZE / QPS_PER_BATCH * 0.5)
                    print(f"⏳ 等待 {wait_time:.1f}s 让系统排空...")
                    await asyncio.sleep(wait_time)

            batch_counter += 1

    # ===== 全局统计 =====
    success = [r for r in all_results if r["status"] == "success"]
    failed = [r for r in all_results if r["status"] != "success"]
    timeout = [r for r in all_results if r["status"] == "timeout"]
    ttfts = [r["ttft"] for r in success if r["ttft"] is not None]

    print("\n" + "=" * 70)
    print("📊 训练数据采集完成（批次突发模式）")
    print(f"  总请求数: {len(all_results)}")
    print(f"  成功: {len(success)}")
    print(f"  失败/超时: {len(failed)}")
    print(f"  其中超时: {len(timeout)}")
    success_rate = len(success) / len(all_results) * 100 if all_results else 0
    print(f"  成功率: {success_rate:.1f}%")

    if ttfts:
        print(f"\n  TTFT 统计:")
        print(f"    均值: {np.mean(ttfts)*1000:.1f}ms")
        print(f"    p50:  {np.percentile(ttfts, 50)*1000:.1f}ms")
        print(f"    p90:  {np.percentile(ttfts, 90)*1000:.1f}ms")
        print(f"    p99:  {np.percentile(ttfts, 99)*1000:.1f}ms")
        print(f"    最大: {np.max(ttfts)*1000:.1f}ms")
        print(f"    最小: {np.min(ttfts)*1000:.1f}ms")

    if len(success) >= 64:
        print(f"\n  ✅ 数据量充足（{len(success)} 条），将触发 {len(success)//64} 次训练会话")
    else:
        print(f"\n  ⚠️ 数据量不足（<64 条），建议增加 TOTAL_BATCHES")

    if DATASET_LOOP_MODE:
        reset_times = TOTAL_BATCHES // RESET_INTERVAL_BATCHES
        print(f"\n  🔄 数据集循环: 共重置 {reset_times} 次，每 {RESET_INTERVAL_BATCHES} 批一组")
    print("=" * 70)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[中断] 用户停止")
        sys.exit(0)