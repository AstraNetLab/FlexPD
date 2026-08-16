#!/usr/bin/env python3
"""
数据集请求发送脚本（集成 DRL reward 推送）。
从 Azure trace 读取请求长度分布，按指定 QPS 通过用户网关发送请求，
测量 TTFT/TPOT 后将 reward 推送到控制器。

依赖：pip install aiohttp pandas numpy transformers

文件放在 BurstGPT/
"""

import asyncio
import time
import json
import csv
import uuid
import aiohttp
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer


# ========================= 全局配置 =========================
# 用户网关地址（请求发送目标）
USER_GATEWAY_HOST = "127.0.0.1"
USER_GATEWAY_PORT = 8080

# 控制器地址（reward 推送目标）
CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 50052

# 用户区域（标识符 loc1 字段，和池 region 对齐判断同区域亲和）
# - 手动指定后 UserGateway 构建标识符时 loc1 = 指定值，
#   不再按 user_ip 推导；None 则走原逻辑
# - 本脚本与 170 机器同机，170 机器 region=4，所以这里固定为 4
# - 合法范围 1~63，和 4 台机器对应：166(1) / 167(2) / 169(3) / 170(4)
USER_REGION = 4

# 模型与数据
MODEL = "DeepSeek-R1-Distill-Qwen-7B"
TOKENIZER_PATH = "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
SHAREGPT_JSON = "preprocess_data/shareGPT.json"
TRACE_PATH = "../data/azure_conv/AzureLLMInferenceTrace_conv_hot_1hour.csv"

# 测试参数
QPS_LIST = [5.0, 7.0, 9.0, 11.0, 13.0]
NUM_REQUESTS = 200
NUM_RUNS = 3

# DRL reward 推送开关
ENABLE_REWARD_PUSH = True


# ========================= 训练步数预估 =========================
# 这一段帮助你在设置 NUM_REQUESTS / NUM_RUNS / QPS_LIST 后，提前知道
# 本轮压测能为 DRL 提供多少训练样本、能触发多少次训练更新。
# 下面两个常量必须与 controller.yaml 的 scheduler.drl 保持一致，
# 修改 yaml 后请同步这里，否则预估值不准。
CONTROLLER_TRAIN_TRIGGER_INTERVAL = 64   # 数据量触发阈值，对应 controller.yaml 的 train_trigger_interval
CONTROLLER_TRAIN_STEPS_PER_SESSION = 10  # 每次会话梯度更新步数，对应 train_steps_per_session
CONTROLLER_TRAIN_INTERVAL = 60.0         # 时间兜底间隔（秒），对应 controller.yaml 的 train_interval
CONTROLLER_MIN_BATCH_SIZE = 64           # 开始训练的最小样本数，对应 controller.yaml 的 min_batch_size
ESTIMATED_SUCCESS_RATE = 0.9             # 预估请求成功率（用于估算有效样本数，保守取 0.9）


def estimate_training_info():
    """预估本轮压测产生的训练样本数、训练步数与权重重置次数。

    训练触发机制（双触发 + 多步会话 + 阶梯权重同步）：
      - 数据量触发（主）：每收到 train_trigger_interval 个新 reward → 1 次训练会话
      - 时间兜底：每 train_interval 秒 → 1 次训练会话（低 QPS 时）
      - 每次会话做 train_steps_per_session 步梯度更新
      - 每次会话结束：把训练模型权重复制回推理模型 → 推理模型权重阶梯变化，
        reward 曲线呈阶梯跳跃（每次同步可能提升/下降，但模型在学）

    公式：
      总样本数       = NUM_REQUESTS × NUM_RUNS × len(QPS_LIST) × 成功率
      测试总时长     = Σ_qps (NUM_REQUESTS / qps) × NUM_RUNS
      数据量触发会话 = 总样本数 // train_trigger_interval
      时间兜底会话   = 总时长 // train_interval
      训练会话总数   = max(数据量会话, 时间会话)
      权重重置次数   = 训练会话总数（每次会话一次推理权重同步 = 一次阶梯跳跃）
      训练步数       = 训练会话总数 × train_steps_per_session
    """
    total_requests = NUM_REQUESTS * NUM_RUNS * len(QPS_LIST)
    est_samples = int(total_requests * ESTIMATED_SUCCESS_RATE)
    total_duration = sum(NUM_REQUESTS / qps * NUM_RUNS for qps in QPS_LIST)

    # 数据量触发会话数 / 时间兜底会话数
    sessions_by_data = est_samples // CONTROLLER_TRAIN_TRIGGER_INTERVAL
    sessions_by_time = int(total_duration / CONTROLLER_TRAIN_INTERVAL)
    total_sessions = max(sessions_by_data, sessions_by_time)
    # 训练步数 = 会话数 × 每会话步数（两种触发独立，取较大值）
    est_train_steps = total_sessions * CONTROLLER_TRAIN_STEPS_PER_SESSION
    est_sync_times = total_sessions  # 每次会话一次推理权重同步 = 阶梯跳跃点

    # 首批样本到达时间（buffer 达到 min_batch_size 才允许训练）
    first_batch_time = CONTROLLER_MIN_BATCH_SIZE / QPS_LIST[0] if QPS_LIST else 0.0

    return {
        "total_requests": total_requests,
        "est_samples": est_samples,
        "total_duration_s": total_duration,
        "first_batch_time_s": first_batch_time,
        "sessions_by_data": sessions_by_data,
        "sessions_by_time": sessions_by_time,
        "total_sessions": total_sessions,
        "est_sync_times": est_sync_times,
        "est_train_steps": est_train_steps,
    }


# 请求全局标注计数器（生成唯一 user_ip）
# 使用「进程启动时间戳 + 进程内计数」组合，保证跨进程/跨运行绝不重复
import time as _time
_process_start_ts = int(_time.time())   # 进程启动时间戳（秒）
_request_counter = 0


def generate_user_ip() -> str:
    """生成全局唯一的 user_ip（合法 IPv4 格式）作为请求全局标注。

    格式: 10.{counter_low8}.{ts_low8}.{counter_high8}
      - 字节1: 固定 10（私网地址段）
      - 字节2: 进程内计数器低 8 位（使 loc1 随请求变化，模拟不同区域用户）
      - 字节3: 进程启动时间戳低 8 位（跨进程变化，保证全局唯一）
      - 字节4: 进程内计数器高 8 位（配合字节2，进程内可表示 65536 个唯一值）

    特性：
      - 保持合法 IPv4 格式，兼容 identifier.py 的 loc1/loc2 解析
      - 同一进程内最多 65536 个唯一 IP（远超一次压测的请求数）
      - 跨进程因时间戳不同，绝不重复
      - loc1 = counter % 64，在 0-63 之间循环变化，有利于训练
    """
    global _request_counter
    _request_counter += 1
    c = _request_counter
    return f"10.{c & 0xFF}.{_process_start_ts & 0xFF}.{(c >> 8) & 0xFF}"


# ============================================================
# 模块 1: 加载 Azure trace（从 server.py 提取，约 30 行）
# ============================================================
def load_trace(trace_path, prompt_num=None, scale=1.0):
    """加载 Azure CSV，返回标准化的 DataFrame"""
    df = pd.read_csv(trace_path)
    df.columns = df.columns.str.strip()

    # 自动识别 Azure 格式并统一列名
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
        raise ValueError("不支持的格式，需要 TIMESTAMP/ContextTokens/GeneratedTokens 三列")

    df["Request tokens"] = pd.to_numeric(df["Request tokens"], errors="coerce").clip(lower=1).astype(int)
    df["Response tokens"] = pd.to_numeric(df["Response tokens"], errors="coerce").clip(lower=1).astype(int)
    df = df.dropna().sort_values("Timestamp").reset_index(drop=True)
    df["Timestamp"] = df["Timestamp"] / scale  # RPS 缩放

    if prompt_num and prompt_num > 0:
        df = df.head(prompt_num).copy()

    print(f"Trace 加载完成: {len(df)} 条记录")
    return df


# ============================================================
# 模块 2: 加载 prompt 文本池（从 prompt_set.py + load_data.py 提取，约 10 行）
# ============================================================
def load_prompt_pool(sharegpt_json_path):
    """从 shareGPT.json 加载 prompt 文本池"""
    with open(sharegpt_json_path, "r") as f:
        data = json.load(f)
    inputs = []
    for idx, item in data.items():
        inputs.append((
            item["prompt"],
            item["len_prompt"],
            item["len_output"],
        ))
    inputs.sort(key=lambda x: (x[1], x[2]))  # 按 (输入长度, 输出长度) 排序
    print(f"Prompt 池加载完成: {len(inputs)} 条")
    return inputs


# ============================================================
# 模块 3: 构造请求（从 server.py 的 get_query 提取，约 25 行）
# ============================================================
def get_next_request(trace, query_id, prompt_pool, qps, use_constant_qps, query_time):
    """
    生成下一个请求的内容和发送时刻
    返回: (prompt文本, 输入token数, 输出token数, sleep_time, query_time)
    """
    # Step 1: 从 trace 取长度
    if query_id < len(trace):
        target_in_tokens = int(trace.at[query_id, "Request tokens"])
        target_out_tokens = int(trace.at[query_id, "Response tokens"])
    else:
        # trace 读完了，循环回到开头
        target_in_tokens = int(trace.at[query_id % len(trace), "Request tokens"])
        target_out_tokens = int(trace.at[query_id % len(trace), "Response tokens"])

    # Step 2: 从 prompt 池找最接近的（简单版，不做精确对齐）
    # 如果你有 token_verifier.py 的需求，可以在这里调用 adjust_prompt_with_fixed_parts
    best_idx = 0
    best_diff = float("inf")
    for i, (_, in_len, out_len) in enumerate(prompt_pool):
        diff = abs(in_len - target_in_tokens) + abs(out_len - target_out_tokens)
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    prompt_text = prompt_pool[best_idx][0]

    # Step 3: 计算发送时刻
    if use_constant_qps:
        delta_time = 1.0 / qps
        query_time += delta_time
    else:
        # 按 trace 真实时间戳
        if query_id < len(trace):
            delta_time = trace.at[query_id, "Timestamp"] - query_time
            query_time = trace.at[query_id, "Timestamp"]
        else:
            delta_time = 1.0 / qps
            query_time += delta_time

    return prompt_text, target_in_tokens, target_out_tokens, delta_time, query_time


# ============================================================
# 模块 4: 发送请求并测量 TTFT/TPOT + 推送 reward
# ============================================================
async def send_one_request(session, host, port, model, prompt, max_tokens,
                           sleep_time, user_ip, tokenizer,
                           temperature=0.0, stream=True,
                           enable_reward_push=True,
                           controller_host="127.0.0.1", controller_port=50052,
                           region=None):
    """发送单个请求到用户网关，测量 TTFT 和 TPOT，并推送 reward 到控制器。

    user_ip 作为请求全局标注，用于控制器匹配 (state, action) 与 reward。
    region 指定后通过 X-Region 头传给 UserGateway，写入标识符 loc1。
    """
    await asyncio.sleep(sleep_time)  # 等到该发的时刻

    url = f"http://{host}:{port}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
        "max_tokens": int(max_tokens),
        "temperature": temperature,
    }
    headers = {"X-User-IP": user_ip}
    if region is not None:
        headers["X-Region"] = str(int(region))

    start_time = time.perf_counter()
    first_chunk_time = 0
    full_response_text = ""
    num_output_tokens = 0
    tpot = None

    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                print(f"[ERROR] HTTP {resp.status}: {error_text[:200]}")
                return {"status": "error", "ttft": None, "tpot": None, "tokens": 0, "user_ip": user_ip}

            if stream:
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
                                    first_chunk_time = time.perf_counter() - start_time
                                    first_chunk_received = True
                                full_response_text += delta_content
                            except json.JSONDecodeError:
                                continue
            else:
                output = await resp.json()
                full_response_text = (
                    output.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                first_chunk_time = time.perf_counter() - start_time

        end_time = time.perf_counter()
        total_time = end_time - start_time

        # 用 tokenizer 计算实际输出 token 数
        if full_response_text and tokenizer:
            num_output_tokens = len(
                tokenizer.encode(full_response_text, add_special_tokens=False)
            )
        if num_output_tokens > 1:
            tpot = (total_time - first_chunk_time) / (num_output_tokens - 1)

        # ---------- 推送 reward 到控制器 ----------
        if enable_reward_push and first_chunk_time > 0:
            ttft_ms = first_chunk_time * 1000.0
            tpot_ms = (tpot * 1000.0) if tpot is not None else 0.0
            try:
                await push_reward(session, controller_host, controller_port,
                                  user_ip, ttft_ms, tpot_ms)
            except Exception as e:
                print(f"[WARN] Reward push failed for {user_ip}: {e}")

        return {
            "status": "success",
            "ttft": first_chunk_time,
            "tpot": tpot,
            "tokens": num_output_tokens,
            "total_time": total_time,
            "user_ip": user_ip,
        }
    except Exception as e:
        print(f"[ERROR] 请求异常: {e}")
        return {"status": "exception", "ttft": None, "tpot": None, "tokens": 0, "user_ip": user_ip}


async def push_reward(session, controller_host, controller_port,
                      user_ip, ttft_ms, tpot_ms):
    """将 TTFT/TPOT 推送到控制器的 /v1/drl/reward 端点。"""
    reward_url = f"http://{controller_host}:{controller_port}/v1/drl/reward"
    payload = {
        "user_ip": user_ip,
        "ttft": ttft_ms,
        "tpot": tpot_ms,
    }
    async with session.post(reward_url, json=payload) as resp:
        if resp.status != 200:
            text = await resp.text()
            print(f"[WARN] Reward push returned {resp.status}: {text[:200]}")


# ============================================================
# 模块 5: 单轮测试
# ============================================================
async def run_one_round(host, port, model, trace, prompt_pool, qps,
                        num_requests, use_constant_qps, tokenizer,
                        enable_reward_push=True,
                        controller_host="127.0.0.1", controller_port=50052,
                        region=None):
    """并发发送 num_requests 个请求，统计 TTFT/TPOT，并推送 reward。"""
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=4 * 3600)
    ) as session:
        tasks = []
        query_time = 0.0

        for i in range(num_requests):
            prompt_text, in_tokens, out_tokens, sleep_time, query_time = get_next_request(
                trace=trace,
                query_id=i,
                prompt_pool=prompt_pool,
                qps=qps,
                use_constant_qps=use_constant_qps,
                query_time=query_time,
            )
            user_ip = generate_user_ip()
            tasks.append(send_one_request(
                session=session,
                host=host,
                port=port,
                model=model,
                prompt=prompt_text,
                max_tokens=out_tokens,
                sleep_time=sleep_time,
                user_ip=user_ip,
                tokenizer=tokenizer,
                enable_reward_push=enable_reward_push,
                controller_host=controller_host,
                controller_port=controller_port,
                region=region,
            ))

        results = await asyncio.gather(*tasks)

    # 统计
    ttfts = [r["ttft"] for r in results if r["status"] == "success" and r["ttft"]]
    tpots = [r["tpot"] for r in results if r["status"] == "success" and r["tpot"] is not None]

    print(f"\n{'='*50}")
    print(f"QPS={qps} | 成功={len(ttfts)}/{num_requests}")
    if ttfts:
        print(f"  TTFT  avg={np.mean(ttfts):.4f}s  p90={np.percentile(ttfts, 90):.4f}s")
    if tpots:
        print(f"  TPOT  avg={np.mean(tpots)*1000:.2f}ms  p90={np.percentile(tpots, 90)*1000:.2f}ms")
    print(f"{'='*50}")

    return results


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    # ===== 训练步数预估（修改 controller.yaml 后请同步上方常量）=====
    info = estimate_training_info()
    print("=" * 60)
    print("训练步数预估（用于判断本轮压测的训练数据是否充分）")
    print(f"  总请求数        : {info['total_requests']}")
    print(f"  预估有效样本数  : {info['est_samples']}  (假设成功率 {ESTIMATED_SUCCESS_RATE})")
    print(f"  测试总时长      : {info['total_duration_s']:.1f}s ({info['total_duration_s']/60:.1f}min)")
    print(f"  首批样本到达    : {info['first_batch_time_s']:.1f}s "
          f"(达到 min_batch_size={CONTROLLER_MIN_BATCH_SIZE} 才开始训练)")
    print(f"  数据量触发会话  : {info['sessions_by_data']} 次 "
          f"(每 {CONTROLLER_TRAIN_TRIGGER_INTERVAL} 个 reward 触发一次)")
    print(f"  时间兜底会话    : {info['sessions_by_time']} 次 "
          f"(每 {CONTROLLER_TRAIN_INTERVAL}s 触发一次)")
    print(f"  权重同步次数    : {info['est_sync_times']} 次 "
          f"(= 会话总数，每次同步 = 一次阶梯跳跃，reward 曲线应在此处跳变)")
    print(f"  预估训练步数    : {info['est_train_steps']}  "
          f"(每次会话 {CONTROLLER_TRAIN_STEPS_PER_SESSION} 步梯度更新)")
    if info['est_train_steps'] < 100:
        print("  [警告] 训练步数偏少 (<100)，模型难以收敛。建议：")
        print(f"      - 增大 NUM_RUNS (当前 {NUM_RUNS})")
        print(f"      - 或增大 controller.yaml 的 train_steps_per_session (当前 {CONTROLLER_TRAIN_STEPS_PER_SESSION})")
        print(f"      - 或调小 train_trigger_interval (当前 {CONTROLLER_TRAIN_TRIGGER_INTERVAL})")
    elif info['est_train_steps'] < 500:
        print("  [提示] 训练步数一般 (100~500)，模型可初步收敛，建议适当增大 NUM_RUNS")
    else:
        print("  [OK] 训练步数充足 (>=500)，模型有足够更新次数")
    print("  公式: 训练步数 = max(样本数//触发阈值, 总时长//兜底间隔) × 每会话步数")
    print("=" * 60)

    # ===== 开始测试 =====
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    trace = load_trace(TRACE_PATH, prompt_num=NUM_REQUESTS)
    prompt_pool = load_prompt_pool(SHAREGPT_JSON)

    all_results = []
    for qps in QPS_LIST:
        for run in range(NUM_RUNS):
            print(f"\n>>> QPS={qps}, Run={run+1}/{NUM_RUNS} <<<")
            results = asyncio.run(run_one_round(
                host=USER_GATEWAY_HOST,
                port=USER_GATEWAY_PORT,
                model=MODEL,
                trace=trace,
                prompt_pool=prompt_pool,
                qps=qps,
                num_requests=NUM_REQUESTS,
                use_constant_qps=True,
                tokenizer=tokenizer,
                enable_reward_push=ENABLE_REWARD_PUSH,
                controller_host=CONTROLLER_HOST,
                controller_port=CONTROLLER_PORT,
                region=USER_REGION,
            ))
            all_results.extend(results)

    print("\n测试完成！")