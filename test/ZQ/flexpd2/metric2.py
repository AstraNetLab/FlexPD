#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
vLLM Metrics 调试脚本
用途：排查吞吐量监控为何返回 0。
功能：
  1. 打印所有可用指标名称，方便识别正确的 token 计数器。
  2. 每秒轮询，显示 prompt_tokens 和 generation_tokens 的累积值、增量及速率。
异常处理：所有异常直接抛出（不捕获），以便看清错误原因。
"""

import requests
import time
from prometheus_client.parser import text_string_to_metric_families

# ====== 修改为你的 vLLM 服务地址（IP:端口） ======
VLLM_HOST = "172.18.0.170:8001"
# ===============================================

def fetch_prometheus_metrics(host):
    """拉取 /metrics 并解析为字典结构"""
    url = f"http://{host}/metrics"
    response = requests.get(url, timeout=2)
    response.raise_for_status()  # 非 2xx 状态直接抛异常

    metrics_data = {}
    for family in text_string_to_metric_families(response.text):
        metrics_data[family.name] = {
            'type': family.type,
            'samples': []
        }
        for sample in family.samples:
            metrics_data[family.name]['samples'].append({
                'name': sample.name,
                'value': sample.value,
                'labels': sample.labels
            })
    return metrics_data

def print_all_metric_names(metrics):
    """打印所有指标名称及示例值"""
    print("=== 所有指标名称（请留意包含 prompt/generation 的项）===")
    for name, info in metrics.items():
        samples = info['samples']
        if samples:
            first = samples[0]
            print(f"  {name}  (type={info['type']})  ->  sample: {first['name']} = {first['value']}")
        else:
            print(f"  {name}  (type={info['type']})  ->  (无样本)")

def extract_token_counts(metrics):
    """
    尝试从 metrics 中提取 prompt 和 generation 的累积 token 值。
    会尝试多个常见指标名称，返回 (prompt_val, generation_val)
    """
    p_val = 0.0
    g_val = 0.0

    # 常见名称列表（按优先级）
    prompt_keys = ['vllm:prompt_tokens_total', 'vllm:prompt_tokens', 'prompt_tokens_total']
    gen_keys = ['vllm:generation_tokens_total', 'vllm:generation_tokens', 'generation_tokens_total']

    for key in prompt_keys:
        if key in metrics and metrics[key]['samples']:
            p_val = metrics[key]['samples'][0]['value']
            break

    for key in gen_keys:
        if key in metrics and metrics[key]['samples']:
            g_val = metrics[key]['samples'][0]['value']
            break

    return p_val, g_val

def main():
    print(f"目标 vLLM 服务: {VLLM_HOST}")
    print("正在拉取首次 metrics ...")

    # ---- 第一步：拉取并打印所有指标名称 ----
    try:
        metrics = fetch_prometheus_metrics(VLLM_HOST)
        print_all_metric_names(metrics)
    except Exception as e:
        print(f"❌ 拉取失败，请检查服务地址和网络：\n{e}")
        raise  # 停止执行，方便查看错误

    # ---- 第二步：持续监控 token 变化 ----
    print("\n开始监控 token 计数变化（每1秒打印一次，按 Ctrl+C 停止）...")
    last_p = None
    last_g = None
    last_time = None

    while True:
        try:
            metrics = fetch_prometheus_metrics(VLLM_HOST)
        except Exception as e:
            print(f"❌ 拉取失败: {e}")
            raise

        p_val, g_val = extract_token_counts(metrics)
        current_time = time.time()

        if last_p is not None:
            delta_p = p_val - last_p
            delta_g = g_val - last_g
            delta_t = current_time - last_time

            if delta_t > 0:
                p_tps = delta_p / delta_t
                g_tps = delta_g / delta_t
                print(f"[{time.strftime('%H:%M:%S')}]  prompt累计={p_val:10.2f},  gen累计={g_val:10.2f}  |  "
                      f"Δprompt={delta_p:8.2f}, Δgen={delta_g:8.2f}  |  prompt速率={p_tps:7.2f} t/s, gen速率={g_tps:7.2f} t/s")
            else:
                print(f"[{time.strftime('%H:%M:%S')}]  prompt累计={p_val:.2f}, gen累计={g_val:.2f}  (时间差为0，无法计算速率)")
        else:
            print(f"[{time.strftime('%H:%M:%S')}]  初始值: prompt累计={p_val:.2f}, gen累计={g_val:.2f}")

        last_p = p_val
        last_g = g_val
        last_time = current_time

        time.sleep(1)

if __name__ == "__main__":
    main()
