#!/usr/bin/env python3
"""
集成了 MetricCollector 的 vLLM 负载测试与吞吐量感知脚本
- 支持 Prefill 和 Decode 压力模式，输入长度统一（默认 4096 tokens）
- 实时采集 vLLM 的 /metrics 并记录吞吐量
- 绘制吞吐量曲线，输出峰值基线
"""

import asyncio
import json
import os
import time
import threading
import uuid
import logging
from dataclasses import dataclass
from collections import deque
from typing import Optional, List, Tuple

import aiohttp
import requests
from transformers import AutoTokenizer
from prometheus_client.parser import text_string_to_metric_families

# ===================== 全局配置 =====================
# vLLM 服务地址
API_HOST = "127.0.0.1:9001"
API_URL = f"http://{API_HOST}/v1/chat/completions"

# 模型与 tokenizer
API_MODEL_NAME = "DeepSeek-R1-Distill-Qwen-7B"
TOKENIZER_PATH = "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

# 测试模式: "prefill" 或 "decode"
TEST_MODE = "prefill"

# ---------- Prefill 模式参数 ----------
PREFILL_PROMPT_TOKENS = 4096        # 输入 prompt 长度（token 数）
PREFILL_OUTPUT_TOKENS = 1           # 输出 token 数（很小，侧重 Prefill）
PREFILL_REPEATS = 10                # 串行请求次数
PREFILL_INTERVAL = 2.0              # 请求间隔（秒）

# ---------- Decode 模式参数 ----------
DECODE_PROMPT_TOKENS = 4096         # 输入 prompt 长度（与 Prefill 保持一致）
DECODE_OUTPUT_TOKENS = 1024         # 输出 token 数（较大，侧重 Decode）
DECODE_CONCURRENCY = 8              # 并发请求数
DECODE_REPEATS = 3                  # 并发组重复次数
DECODE_INTERVAL = 5.0               # 组间间隔（秒）

# ---------- 采集参数 ----------
SAMPLE_INTERVAL = 1.0               # 采样间隔（秒）
QUIESCENT_THROUGHPUT = 1000.0       # 计算负载的参考值（仅用于显示，不影响采集）

# ==================================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ===================== 指标采集模块（内置） =====================
def fetch_prometheus_metrics(host: str, timeout: float):
    """从 vLLM 的 /metrics 端点获取 Prometheus 指标"""
    if host.startswith("0.0.0.0:") or host.startswith("0.0.0.0/"):
        host = "127.0.0.1" + host[len("0.0.0.0"):]
    url = f"http://{host}/metrics"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    metrics_data = {}
    for family in text_string_to_metric_families(resp.text):
        metrics_data[family.name] = {
            'type': family.type,
            'samples': [
                {'name': sample.name, 'value': sample.value, 'labels': sample.labels}
                for sample in family.samples
            ]
        }
    return metrics_data


class ThroughputMonitor:
    def __init__(self, host: str, interval: float = 0.1, window_size: float = 3.0, timeout: float = 2.0):
        self.host = host
        self.interval = interval
        self.window_size = window_size
        self.timeout = timeout
        self._history = deque()
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)

    def _monitor_loop(self):
        fail_count = 0
        while self._running:
            try:
                metrics = fetch_prometheus_metrics(self.host, self.timeout)
                p_data = metrics.get('vllm:prompt_tokens', {}).get('samples', [])
                g_data = metrics.get('vllm:generation_tokens', {}).get('samples', [])
                p_val = p_data[0]['value'] if p_data else 0.0
                g_val = g_data[0]['value'] if g_data else 0.0
                curr = time.time()
                with self._lock:
                    self._history.append((curr, p_val, g_val))
                    threshold = curr - self.window_size
                    while self._history and self._history[0][0] < threshold:
                        self._history.popleft()
                fail_count = 0
            except Exception as e:
                fail_count += 1
                if fail_count <= 3 or fail_count % 30 == 0:
                    logging.warning(f"ThroughputMonitor 采集失败({fail_count}): {e}")
            time.sleep(self.interval)

    def get_throughput(self):
        curr = time.time()
        with self._lock:
            threshold = curr - self.window_size
            while self._history and self._history[0][0] < threshold:
                self._history.popleft()
            if len(self._history) < 2:
                return 0.0, 0.0
            t0, p0, g0 = self._history[0]
            t1, p1, g1 = self._history[-1]
            dt = t1 - t0
            if dt <= 0:
                return 0.0, 0.0
            return (p1 - p0) / dt, (g1 - g0) / dt


class MetricCollector:
    """简化版采集器，专注于吞吐量，忽略网络指标"""
    def __init__(self, vllm_ip: str, vllm_port: int, quiescent_throughput: float):
        self.quiescent_throughput = quiescent_throughput
        self.monitor = None
        prometheus_host = vllm_ip
        if prometheus_host in ("0.0.0.0", "::"):
            prometheus_host = "127.0.0.1"
        self.monitor = ThroughputMonitor(
            host=f"{prometheus_host}:{vllm_port}",
            interval=0.1,
            window_size=3.0,
            timeout=2.0
        )
        self.monitor.start()

    def collect_throughput(self) -> Tuple[float, float, float]:
        """返回 (prompt_tps, gen_tps, total_tps)"""
        if self.monitor:
            prompt_tps, gen_tps = self.monitor.get_throughput()
            return prompt_tps, gen_tps, prompt_tps + gen_tps
        return 0.0, 0.0, 0.0

    def stop(self):
        if self.monitor:
            self.monitor.stop()


# ===================== 测试工具函数 =====================
def load_tokenizer(model_path: str):
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def generate_exact_token_prompt(tokenizer, target_tokens: int, marker: str) -> str:
    """生成精确 token 数量的 prompt（用于 Prefill 和 Decode 模式）"""
    base_text = f"[{marker}] Prefill throughput validation request with deterministic filler. "
    filler_text = "The quick validation sentence carries stable prefill-only tokens. "
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    if not filler_ids:
        raise ValueError("Tokenizer produced no filler tokens.")
    if len(base_ids) >= target_tokens:
        token_ids = base_ids[:target_tokens]
    else:
        missing = target_tokens - len(base_ids)
        token_ids = base_ids + (filler_ids * ((missing // len(filler_ids)) + 1))[:missing]
    prompt = tokenizer.decode(token_ids, clean_up_tokenization_spaces=False)
    # 递归校正
    for _ in range(16):
        current_ids = tokenizer.encode(prompt, add_special_tokens=False)
        current_len = len(current_ids)
        if current_len == target_tokens:
            return prompt
        if current_len > target_tokens:
            current_ids = current_ids[:target_tokens]
        else:
            missing = target_tokens - current_len
            current_ids = current_ids + (filler_ids * ((missing // len(filler_ids)) + 1))[:missing]
        prompt = tokenizer.decode(current_ids, clean_up_tokenization_spaces=False)
    final_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    raise ValueError(f"Failed to generate exact prompt length: expected={target_tokens}, actual={final_len}")


@dataclass
class RequestResult:
    request_id: str
    prompt_tokens: int
    actual_output_tokens: int
    ttft_seconds: float
    total_time_seconds: float
    success: bool


async def send_chat_request(
    session: aiohttp.ClientSession,
    tokenizer,
    prompt: str,
    prompt_tokens: int,
    output_tokens: int,
    request_index: int,
) -> RequestResult:
    request_id = f"load-{uuid.uuid4().hex[:12]}"
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'EMPTY')}",
        "Content-Type": "application/json",
        "X-Request-Id": request_id,
    }
    body = {
        "model": API_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": output_tokens,
        "temperature": 0,
    }
    start_time = time.perf_counter()
    first_chunk_time = None
    generated_text_parts = []
    try:
        async with session.post(API_URL, json=body, headers=headers) as response:
            if not (200 <= response.status < 300):
                error_text = await response.text()
                logging.error(f"请求失败 (idx={request_index}): {response.status} - {error_text}")
                return RequestResult(request_id, prompt_tokens, 0, 0, 0, False)
            async for chunk_bytes in response.content.iter_chunked(1024):
                if chunk_bytes and first_chunk_time is None:
                    first_chunk_time = time.perf_counter()
                try:
                    chunk_text = chunk_bytes.decode("utf-8")
                except Exception:
                    continue
                for line in chunk_text.splitlines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for choice in data.get("choices", []):
                        delta = choice.get("delta", {})
                        content = delta.get("content")
                        if content:
                            generated_text_parts.append(content)
                if "data: [DONE]" in chunk_text:
                    break
    except Exception as e:
        logging.error(f"请求异常 (idx={request_index}): {e}")
        return RequestResult(request_id, prompt_tokens, 0, 0, 0, False)
    end_time = time.perf_counter()
    if first_chunk_time is None:
        logging.warning(f"请求无流式返回 (idx={request_index})")
        return RequestResult(request_id, prompt_tokens, 0, 0, 0, False)
    generated_text = "".join(generated_text_parts)
    actual_output_tokens = len(tokenizer.encode(generated_text, add_special_tokens=False))
    return RequestResult(
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        actual_output_tokens=actual_output_tokens,
        ttft_seconds=first_chunk_time - start_time,
        total_time_seconds=end_time - start_time,
        success=True,
    )


# ===================== 采样与绘图 =====================
def plot_throughput(timestamps: List[float], prompt_tps: List[float], gen_tps: List[float], total_tps: List[float]):
    """绘制吞吐量曲线，保存为图片"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        plt.figure(figsize=(12, 6))
        plt.plot(timestamps, prompt_tps, label='Prompt TPS', marker='o', linestyle='-')
        plt.plot(timestamps, gen_tps, label='Gen TPS', marker='s', linestyle='-')
        plt.plot(timestamps, total_tps, label='Total TPS', marker='^', linestyle='-', linewidth=2)
        plt.xlabel('Time (seconds from start)')
        plt.ylabel('Throughput (tokens/s)')
        plt.title('vLLM Throughput over Time')
        plt.legend()
        plt.grid(True)
        plt.savefig('throughput_curve.png')
        print("\n吞吐量曲线已保存为 throughput_curve.png")
        try:
            plt.show()
        except:
            pass
    except ImportError:
        print("\nmatplotlib 未安装，跳过绘图。")
        print("\n--- 吞吐量采样数据（部分） ---")
        print("Time(s)\tPrompt TPS\tGen TPS\tTotal TPS")
        for i in range(0, len(timestamps), max(1, len(timestamps)//20)):
            print(f"{timestamps[i]:.1f}\t{prompt_tps[i]:.1f}\t\t{gen_tps[i]:.1f}\t\t{total_tps[i]:.1f}")


# ===================== 主测试逻辑 =====================
async def run_test():
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    print(f"API 地址: {API_URL}")
    print(f"模型名称: {API_MODEL_NAME}")
    print(f"测试模式: {TEST_MODE}")

    # 启动采集器
    collector = MetricCollector(
        vllm_ip=API_HOST.split(':')[0],
        vllm_port=int(API_HOST.split(':')[1]),
        quiescent_throughput=QUIESCENT_THROUGHPUT
    )
    print("采集器已启动。")

    # 准备记录数据
    sample_timestamps = []
    sample_prompt_tps = []
    sample_gen_tps = []
    sample_total_tps = []
    sample_start_time = time.time()

    async def sampler():
        while True:
            p, g, t = collector.collect_throughput()
            now = time.time() - sample_start_time
            sample_timestamps.append(now)
            sample_prompt_tps.append(p)
            sample_gen_tps.append(g)
            sample_total_tps.append(t)
            await asyncio.sleep(SAMPLE_INTERVAL)

    sampler_task = asyncio.create_task(sampler())

    # 执行压力测试
    if TEST_MODE.lower() == "prefill":
        print("\n" + "="*60)
        print("运行 Prefill 测试（串行）")
        print(f"  - 每个请求 prompt tokens: {PREFILL_PROMPT_TOKENS}")
        print(f"  - 输出 tokens: {PREFILL_OUTPUT_TOKENS}")
        print(f"  - 重复次数: {PREFILL_REPEATS}")
        print(f"  - 请求间隔: {PREFILL_INTERVAL} 秒")
        print("="*60 + "\n")
        async with aiohttp.ClientSession() as session:
            for i in range(1, PREFILL_REPEATS + 1):
                marker = f"prefill-{i}-{uuid.uuid4().hex[:4]}"
                prompt = generate_exact_token_prompt(tokenizer, PREFILL_PROMPT_TOKENS, marker)
                actual_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                print(f"[{i}/{PREFILL_REPEATS}] 发送请求...")
                result = await send_chat_request(
                    session=session,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    prompt_tokens=actual_tokens,
                    output_tokens=PREFILL_OUTPUT_TOKENS,
                    request_index=i,
                )
                if result.success:
                    print(f"  ✅ 成功 | TTFT={result.ttft_seconds*1000:.2f}ms | 输出 token={result.actual_output_tokens}")
                else:
                    print(f"  ❌ 失败")
                if i < PREFILL_REPEATS:
                    await asyncio.sleep(PREFILL_INTERVAL)

    elif TEST_MODE.lower() == "decode":
        print("\n" + "="*60)
        print("运行 Decode 测试（并发）")
        print(f"  - 每个请求 prompt tokens: {DECODE_PROMPT_TOKENS} (与 Prefill 一致)")
        print(f"  - 期望输出 tokens: {DECODE_OUTPUT_TOKENS}")
        print(f"  - 并发数: {DECODE_CONCURRENCY}")
        print(f"  - 重复组数: {DECODE_REPEATS}")
        print(f"  - 组间间隔: {DECODE_INTERVAL} 秒")
        print("="*60 + "\n")

        # 生成一个固定长度的 prompt（所有请求共用，但实际每个请求可重新生成以确保长度一致）
        # 为每个请求独立生成，避免缓存影响
        async with aiohttp.ClientSession() as session:
            for group_idx in range(1, DECODE_REPEATS + 1):
                print(f"\n--- 第 {group_idx}/{DECODE_REPEATS} 组 (并发 {DECODE_CONCURRENCY}) ---")
                tasks = []
                for req_idx in range(1, DECODE_CONCURRENCY + 1):
                    marker = f"decode-{group_idx}-{req_idx}-{uuid.uuid4().hex[:4]}"
                    prompt = generate_exact_token_prompt(tokenizer, DECODE_PROMPT_TOKENS, marker)
                    actual_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                    # 打印一次 prompt 长度信息（只在第一个请求时）
                    if req_idx == 1 and group_idx == 1:
                        print(f"Prompt token 数验证: {actual_tokens}")
                    task = asyncio.create_task(
                        send_chat_request(
                            session=session,
                            tokenizer=tokenizer,
                            prompt=prompt,
                            prompt_tokens=actual_tokens,
                            output_tokens=DECODE_OUTPUT_TOKENS,
                            request_index=req_idx,
                        )
                    )
                    tasks.append(task)
                group_start = time.perf_counter()
                raw_results = await asyncio.gather(*tasks)
                group_wall = time.perf_counter() - group_start
                group_success = [r for r in raw_results if r.success]
                if group_success:
                    avg_ttft = sum(r.ttft_seconds for r in group_success) / len(group_success)
                    total_output_tokens = sum(r.actual_output_tokens for r in group_success)
                    throughput = total_output_tokens / group_wall
                    print(f"  组内成功: {len(group_success)}/{DECODE_CONCURRENCY}")
                    print(f"  组耗时: {group_wall:.3f}s, 总输出 token: {total_output_tokens}, 吞吐: {throughput:.2f} tokens/s")
                    print(f"  平均 TTFT: {avg_ttft*1000:.2f}ms")
                else:
                    print("  该组全部失败")
                if group_idx < DECODE_REPEATS:
                    print(f"等待 {DECODE_INTERVAL}s 后继续...")
                    await asyncio.sleep(DECODE_INTERVAL)
    else:
        print(f"未知测试模式: {TEST_MODE}")
        collector.stop()
        sampler_task.cancel()
        return

    # 停止采样
    sampler_task.cancel()
    try:
        await sampler_task
    except asyncio.CancelledError:
        pass

    collector.stop()

    # 处理采样数据
    if not sample_timestamps:
        print("没有采样数据。")
        return

    peak_prompt_tps = max(sample_prompt_tps) if sample_prompt_tps else 0
    peak_gen_tps = max(sample_gen_tps) if sample_gen_tps else 0
    peak_total_tps = max(sample_total_tps) if sample_total_tps else 0
    avg_prompt_tps = sum(sample_prompt_tps) / len(sample_prompt_tps)
    avg_gen_tps = sum(sample_gen_tps) / len(sample_gen_tps)
    avg_total_tps = sum(sample_total_tps) / len(sample_total_tps)

    print("\n" + "="*60)
    print("吞吐量感知结果")
    print("="*60)
    print(f"采样点数: {len(sample_timestamps)}")
    print(f"  - Prompt TPS: 平均 {avg_prompt_tps:.2f}, 峰值 {peak_prompt_tps:.2f}")
    print(f"  - Gen TPS:     平均 {avg_gen_tps:.2f}, 峰值 {peak_gen_tps:.2f}")
    print(f"  - Total TPS:   平均 {avg_total_tps:.2f}, 峰值 {peak_total_tps:.2f}")

    # 输出可直接填入网关 yaml 的池基准值
    # prefill: 用稳定阶段的输入吞吐量峰值（prompt TPS）
    # decode : 用并发请求数（DECODE_CONCURRENCY）
    print("\n请将以下内容填入对应网关 yaml：")
    print("-" * 60)
    if TEST_MODE.lower() == "prefill":
        print("capability:")
        print(f"  max_prompt_throughput: {int(peak_prompt_tps)}   # prefill 池处理能力基准 (tokens/s)")
        print("vllm:")
        print(f"  quiescent_throughput: {int(peak_prompt_tps)}    # 与上面保持一致")
    else:
        print("capability:")
        print(f"  max_decode_req_num: {DECODE_CONCURRENCY}   # decode 池并发能力基准 (个)")
        print("vllm:")
        print(f"  max_decode_req_num: {DECODE_CONCURRENCY}    # 与上面保持一致")
    print("-" * 60)

    plot_throughput(sample_timestamps, sample_prompt_tps, sample_gen_tps, sample_total_tps)


if __name__ == "__main__":
    asyncio.run(run_test())