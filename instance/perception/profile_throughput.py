import argparse
import asyncio
import time
import os
import numpy as np
from typing import List, Optional
from openai import AsyncOpenAI

# 默认配置
DEFAULT_PROMPT_LEN = 1024  # 输入 Token 数 (P节点主要负载)
DEFAULT_OUTPUT_LEN = 10     # 输出 Token 数 (P节点只需生成1个Token即可测出Prefill性能)
DEFAULT_CONCURRENCY = 32   # 并发请求数


def generate_prompt(approx_tokens: int, model_path: str = None) -> str:
    """
    生成指定长度的测试文本，使用 Tokenizer 精确计算 token 数
    
    Args:
        approx_tokens: 目标 token 数
        model_path: 模型路径或名称，用于加载 Tokenizer
    
    Returns:
        生成的测试文本
    """
    try:
        # 尝试加载 Tokenizer
        from transformers import AutoTokenizer
        
        if model_path:
            try:
                # 尝试使用 model_path 作为模型名称或路径加载 Tokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_path)
            except Exception:
                # 如果失败，尝试使用一些常见的模型名称
                common_models = ["gpt2", "facebook/opt-125m", "meta-llama/Llama-2-7b-hf"]
                tokenizer = None
                for model in common_models:
                    try:
                        tokenizer = AutoTokenizer.from_pretrained(model)
                        print(f"   使用默认模型 {model} 的 Tokenizer")
                        break
                    except Exception:
                        continue
                
                if not tokenizer:
                    # 如果所有尝试都失败，使用 GPT-2
                    tokenizer = AutoTokenizer.from_pretrained("gpt2")
                    print(f"   使用 GPT-2 的 Tokenizer")
        else:
            # 如果没有指定模型路径，使用默认的 GPT-2 Tokenizer
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
            print(f"   使用 GPT-2 的 Tokenizer")
        
        # 生成文本直到达到目标 token 数
        prompt = ""
        base_text = "test "
        
        while True:
            prompt += base_text
            token_count = len(tokenizer.tokenize(prompt))
            if token_count >= approx_tokens:
                break
        
        print(f"   生成的文本长度: {len(prompt)} 字符, 约 {len(tokenizer.tokenize(prompt))} tokens")
        return prompt
    except Exception as e:
        # 如果加载 Tokenizer 失败，使用简单的方法
        print(f"❌ 加载 Tokenizer 失败，使用简单方法: {e}")
        base_word = "test " 
        return base_word * approx_tokens

async def run_worker(
    url: str, 
    model: str, 
    prompt: str, 
    max_tokens: int,
    request_id: int
):
    """
    发送单个流式请求，捕获 TTFT (Time To First Token)
    """
    try:
        import aiohttp
        import json
        import os
        
        start_time = time.perf_counter()
        
        # 构造请求体
        body = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
            "Content-Type": "application/json"
        }
        
        ttft = 0.0
        first_token_received = False
        prompt_tokens = 0
        completion_tokens = 0
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url=url, json=body, headers=headers) as response:
                if 200 <= response.status < 300:
                    # 标记是否为首个数据块
                    is_first_chunk = True
                    
                    async for chunk_bytes in response.content.iter_chunked(1024):
                        # --- 核心逻辑：捕获真实 TTFT ---
                        if is_first_chunk:
                            ttft = time.perf_counter() - start_time
                            first_token_received = True
                            is_first_chunk = False
                        
                        # 尝试解析 chunk 以获取 usage 信息
                        try:
                            chunk_str = chunk_bytes.decode('utf-8')
                            # 处理流式响应的 SSE 格式
                            lines = chunk_str.split('\n')
                            for line in lines:
                                if line.startswith('data: '):
                                    data_str = line[6:]
                                    if data_str == '[DONE]':
                                        continue
                                    try:
                                        data = json.loads(data_str)
                                        if 'usage' in data:
                                            prompt_tokens = data['usage'].get('prompt_tokens', 0)
                                            completion_tokens = data['usage'].get('completion_tokens', 0)
                                    except json.JSONDecodeError:
                                        pass
                        except Exception:
                            pass
                else:
                    error_content = await response.text()
                    print(f"❌ Request {request_id} failed with status {response.status}: {error_content}")
                    return None
        
        end_time = time.perf_counter()
        total_latency = end_time - start_time
        
        # 如果没有通过 usage 获取到 token (旧版接口兼容)，使用估算或报错
        if prompt_tokens == 0:
            # 简单的回退策略：假设输入长度大致正确 (仅用于显示，不影响TTFT)
            prompt_tokens = len(prompt) // 4  
            completion_tokens = max_tokens

        return {
            "req_id": request_id,
            "ttft": ttft,                    # 首字延迟 (即 Prefill Latency)
            "latency": total_latency,        # 总延迟
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }

    except Exception as e:
        print(f"❌ Request {request_id} failed: {e}")
        return None

async def benchmark(args):
    print(f"🚀 开始测试: {args.host}")
    print(f"   配置: 并发={args.concurrency}, 输入长度~{args.prompt_len}, 输出长度={args.output_len}")
    print(f"   模式: Stream=True (用于捕获 TTFT/Prefill 延迟)")

    base_url = f"http://{args.host}/v1"
    chat_url = f"{base_url}/chat/completions"

    # 自动获取模型名称
    import aiohttp
    import json
    model_name = "default-model"
    model_path = None
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base_url}/models") as response:
                if response.status == 200:
                    data = await response.json()
                    model_name = data.get("data", [{}])[0].get("id", "default-model")
                    print(f"   检测到模型: {model_name}")
                    
                    # 从 model_name 中获取模型路径
                    # 假设 model_name 可能是模型路径的最后一部分，或者直接是模型路径
                    # 这里我们简单处理，将 model_name 作为模型路径
                    model_path = model_name
                else:
                    print(f"❌ 获取模型失败: {response.status}")
                    return
    except Exception as e:
        print(f"❌ 连接失败，请检查 IP 和端口: {e}")
        return

    # 如果从 model_name 获取失败，尝试从环境变量获取
    if not model_path:
        try:
            model_path = os.environ.get('MODEL_PATH')
        except Exception:
            pass
    
    print(f"   使用模型路径: {model_path or '默认'}")
    prompt_text = generate_prompt(args.prompt_len, model_path)
    tasks = []

    print("⏳ 正在发送请求...")
    # 用于计算吞吐量的全局计时开始
    benchmark_start_time = time.perf_counter()

    for i in range(args.concurrency):
        task = run_worker(chat_url, model_name, prompt_text, args.output_len, i)
        tasks.append(task)

    results = await asyncio.gather(*tasks)
    
    benchmark_duration = time.perf_counter() - benchmark_start_time

    # 统计结果
    valid_results = [r for r in results if r is not None]
    if not valid_results:
        print("❌ 所有请求均失败")
        return

    # 提取指标
    total_prompt_tokens = sum(r['prompt_tokens'] for r in valid_results)
    total_gen_tokens = sum(r['completion_tokens'] for r in valid_results)
    ttft_list = [r['ttft'] * 1000 for r in valid_results] # 转为 ms
    
    # 计算吞吐量 (并发下的系统总吞吐)
    prompt_throughput = total_prompt_tokens / benchmark_duration
    gen_throughput = total_gen_tokens / benchmark_duration
    
    avg_ttft = np.mean(ttft_list)
    p99_ttft = np.percentile(ttft_list, 99)

    print("\n" + "="*50)
    print(f"📊 测评结果 (总耗时 {benchmark_duration:.2f}s)")
    print("="*50)
    print(f"✅ 成功请求: {len(valid_results)} / {args.concurrency}")
    print(f"📝 总 Prompt Tokens: {total_prompt_tokens}")
    print("-" * 50)
    print(f"⏱️  [Prefill Latency / TTFT]")
    print(f"    Avg: {avg_ttft:.2f} ms")
    print(f"    P99: {p99_ttft:.2f} ms")
    print("-" * 50)
    print(f"🚀 [Throughput]")
    print(f"    Prompt Throughput: {prompt_throughput:.2f} tokens/s (Prefill性能核心指标)")
    print(f"    Gen Throughput:    {gen_throughput:.2f} tokens/s")
    print("-" * 50)
    print(f"💡 建议配置 (instance.py):")
    print(f"   MAX_PROMPT_TPS = {prompt_throughput:.0f}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM TTFT & Throughput Profiler")
    parser.add_argument("--host", type=str, required=True, help="vLLM IP:PORT")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发请求数")
    parser.add_argument("--prompt-len", type=int, default=DEFAULT_PROMPT_LEN, help="Prompt 长度")
    # 对于 P 节点测试，output-len 设为 1 最能反映 Prefill 完成的瞬间
    parser.add_argument("--output-len", type=int, default=DEFAULT_OUTPUT_LEN, help="生成长度 (建议P节点测试设为1)")
    
    args = parser.parse_args()
    
    asyncio.run(benchmark(args))