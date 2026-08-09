#!/usr/bin/env python3
"""
benchmark_dl_speed_simple.py - 简化版测试深度学习模型推理耗时。
柱状图仅显示均值；折线图显示均值 ± 标准差（误差范围）。
"""

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import rankdata

# ======================== 可配置参数 ============================
PD_SIZES = [
    (5, 5),
    (10, 10),
    (20, 20),
    (40, 40),
    (80, 80),
    (120, 120),
    (160, 160),
]

REPEATS = 50                   # 每个规模重复测试次数
GPU_ID = 0                     # 使用 GPU 0；若设为 -1 则使用 CPU
USE_PRETRAINED = False         # 是否加载预训练模型（False 则随机初始化）
MODEL_PATH = "rl_logs/best_model.pt"
# ===============================================================

# ---------- 模型定义 ----------
class PDMatchingModel(nn.Module):
    def __init__(self, input_dim=13, hidden_dims=[128, 256, 128], dropout=0.0):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        orig_shape = x.shape
        if len(orig_shape) == 3:
            x = x.view(-1, orig_shape[-1])
        scores = self.net(x)
        if len(orig_shape) == 3:
            scores = scores.view(orig_shape[0], orig_shape[1])
        return scores

# ---------- 辅助数据结构 ----------
class PrefillPool:
    __slots__ = ('pool_id', 'flops', 'load')
    def __init__(self, pool_id, flops, load):
        self.pool_id = pool_id
        self.flops = flops
        self.load = load

class DecodePool:
    __slots__ = ('pool_id', 'mem_bandwidth', 'load')
    def __init__(self, pool_id, mem_bandwidth, load):
        self.pool_id = pool_id
        self.mem_bandwidth = mem_bandwidth
        self.load = load

class Network:
    __slots__ = ('prefill_id', 'decode_id', 'bandwidth', 'rtt')
    def __init__(self, prefill_id, decode_id, bandwidth, rtt):
        self.prefill_id = prefill_id
        self.decode_id = decode_id
        self.bandwidth = bandwidth
        self.rtt = rtt

def random_choice_or_uniform(param):
    if isinstance(param, list):
        return random.choice(param)
    return random.uniform(param[0], param[1])

def generate_scenario(M, N):
    RANGE_FLOPS = [19.17, 35.58, 104.8]
    RANGE_MEM_BW = [936, 1792]
    RANGE_LOAD = (0.0, 5.0)
    RANGE_NET_BW = (100.0, 10000.0)
    RANGE_NET_RTT = (0.5, 20.0)

    prefills = [PrefillPool(i, random_choice_or_uniform(RANGE_FLOPS),
                            random_choice_or_uniform(RANGE_LOAD)) for i in range(M)]
    decodes = [DecodePool(i, random_choice_or_uniform(RANGE_MEM_BW),
                          random_choice_or_uniform(RANGE_LOAD)) for i in range(N)]
    net_map = {}
    for p in prefills:
        for d in decodes:
            net_map[(p.pool_id, d.pool_id)] = Network(p.pool_id, d.pool_id,
                                                      random_choice_or_uniform(RANGE_NET_BW),
                                                      random_choice_or_uniform(RANGE_NET_RTT))
    def rank_map(pools, attr):
        caps = [getattr(p, attr) for p in pools]
        ranks = rankdata(caps, method='average')
        total = len(pools)
        return {p.pool_id: (ranks[i] - 0.5) / total for i, p in enumerate(pools)}
    p_rank = rank_map(prefills, 'flops')
    d_rank = rank_map(decodes, 'mem_bandwidth')
    return prefills, decodes, net_map, p_rank, d_rank

def generate_request():
    RANGE_TOKEN_LEN = (64, 8192)
    RANGE_SLO_TTFT = (500.0, 5000.0)
    RANGE_SLO_TPOT = (20.0, 200.0)
    RANGE_COMPRESS_FACTOR = (0.4, 0.6)
    RANGE_REQ_RANK = (0.01, 0.99)
    return (random_choice_or_uniform(RANGE_TOKEN_LEN),
            random_choice_or_uniform(RANGE_SLO_TTFT),
            random_choice_or_uniform(RANGE_SLO_TPOT),
            random_choice_or_uniform(RANGE_COMPRESS_FACTOR),
            random_choice_or_uniform(RANGE_REQ_RANK))

# ---------- 匹配器（仅前向推理，不含标准化） ----------
class DeepModelMatcher:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def match(self, token_len, slo_ttft, slo_tpot, compress, req_rank,
              prefills, decodes, net_map, p_rank_map, d_rank_map):
        M = len(prefills)
        N = len(decodes)
        total_pairs = M * N

        p_data = np.array([[0.0, p.load, p_rank_map[p.pool_id]] for p in prefills], dtype=np.float32)
        d_data = np.array([[0.0, d.load, d_rank_map[d.pool_id]] for d in decodes], dtype=np.float32)
        net_data = np.array([[[net_map[(p.pool_id, d.pool_id)].bandwidth,
                               net_map[(p.pool_id, d.pool_id)].rtt]
                              for d in decodes] for p in prefills], dtype=np.float32)
        req_feat = np.array([1.0, 0.0, 0.0, req_rank, compress], dtype=np.float32)

        req_exp = np.tile(req_feat, (total_pairs, 1))
        p_exp = np.repeat(p_data, N, axis=0)
        d_exp = np.tile(d_data, (M, 1))
        net_flat = net_data.reshape(-1, 2)
        input_np = np.concatenate([req_exp, p_exp, d_exp, net_flat], axis=1)

        input_t = torch.from_numpy(input_np).to(self.device)
        with torch.no_grad():
            _ = self.model(input_t)  # 仅前向传播

# ---------- 测量函数 ----------
def measure_time(M, N, model, device, repeats=REPEATS):
    times = []
    matcher = DeepModelMatcher(model, device)
    for _ in range(repeats):
        prefills, decodes, net_map, p_rank, d_rank = generate_scenario(M, N)
        token_len, slo_ttft, slo_tpot, compress, req_rank = generate_request()
        start = time.perf_counter()
        matcher.match(token_len, slo_ttft, slo_tpot, compress, req_rank,
                      prefills, decodes, net_map, p_rank, d_rank)
        elapsed = (time.perf_counter() - start) * 1000  # 毫秒
        times.append(elapsed)
    return times

# ========================= 主程序 =========================
def main():
    # 设备
    if GPU_ID >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{GPU_ID}")
        print(f"使用 GPU: {GPU_ID}")
    else:
        device = torch.device("cpu")
        print("使用 CPU")

    # 模型
    model = PDMatchingModel(input_dim=13, hidden_dims=[128, 256, 128], dropout=0.0).to(device)
    if USE_PRETRAINED and os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"加载预训练模型：{MODEL_PATH}")
    model.eval()

    # 预热
    warmup = torch.randn(100, 13).to(device)
    for _ in range(10):
        _ = model(warmup)

    # 测试
    results = {}
    for M, N in PD_SIZES:
        print(f"测试 M={M}, N={N} ...")
        times = measure_time(M, N, model, device, repeats=REPEATS)
        results[(M, N)] = times
        print(f"  平均: {np.mean(times):.4f} ms, 标准差: {np.std(times):.4f} ms")

    # 准备绘图数据
    sizes = [f"{M}x{N}" for M, N in PD_SIZES]
    means = [np.mean(results[(M,N)]) for M, N in PD_SIZES]
    stds  = [np.std(results[(M,N)]) for M, N in PD_SIZES]
    total_pairs = [M*N for M, N in PD_SIZES]

    # ====== 图1：柱状图（仅均值，无误差） ======
    plt.figure(figsize=(10, 6))
    x_pos = np.arange(len(sizes))
    plt.bar(x_pos, means, color='skyblue', alpha=0.8)
    plt.xticks(x_pos, sizes)
    plt.xlabel('PD Scale (Prefill × Decode)')
    plt.ylabel('Inference Time (ms)')
    plt.title('Average Inference Time by PD Scale')
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig('bar_means.png', dpi=150)
    print("柱状图（仅均值）已保存：bar_means.png")

    # ====== 图2：折线图（均值 ± 标准差） ======
    plt.figure(figsize=(10, 6))
    plt.errorbar(total_pairs, means, yerr=stds, fmt='-o', capsize=5,
                 color='red', ecolor='gray', elinewidth=2, capthick=2,
                 label='Mean ± 1 std')
    plt.xlabel('Total Pairs (Prefill × Decode)')
    plt.ylabel('Inference Time (ms)')
    plt.title('Inference Time vs. Number of Pairs (with ±1σ range)')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('line_with_std.png', dpi=150)
    print("折线图（带标准差范围）已保存：line_with_std.png")

    # 显示（可选）
    try:
        plt.show()
    except:
        pass

if __name__ == "__main__":
    main()
