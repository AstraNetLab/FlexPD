#!/usr/bin/env python3
"""
rl_scheduler.py - 独立的强化学习调度器
使用训练好的 PDMatchingModel 对请求进行调度决策。
所有输入参数在脚本最上方手动配置。
输出包括：
  - 所有输出行带时间戳 [HH:MM:SS.mmm] [INFO] -
  - 所有配对的 ID、Prefill IP、Decode IP、Q 值（已取正）的表格
  - 最终选择的 Prefill IP 和 Decode IP（英文）
"""

import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import torch
import torch.nn as nn

# ========================= 用户配置区域 =========================
# 模型路径
MODEL_PATH = "./best_model.pt"

# 推理设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 请求特征 ----------
# 长度为5的特征向量，依次为：固定值1.0, 0.0, 0.0, 请求长度排名(0~1), 压缩因子
REQ_FEAT = [1.0, 0.0, 0.0, 0.5, 0.5]

# ---------- Prefill 池列表 ----------
# 每个池子包含：ip, port, load（当前负载）, rank（容量排名，0~1，越小表示容量越高）
PREFILL_POOLS = [
    {"ip": "172.18.0.166", "port": 8002, "load": 0.7, "rank": 0.3},
    {"ip": "172.18.0.170", "port": 8003, "load": 0.2, "rank": 0.7},
]

# ---------- Decode 池列表 ----------
DECODE_POOLS = [
    {"ip": "172.18.0.167", "port": 8001, "load": 0.8, "rank": 0.2},
    {"ip": "172.18.0.170", "port": 8001, "load": 0.1, "rank": 0.8},
]

# ---------- 网络特征 ----------
# 一个 M x N x 2 的张量，表示 Prefill 与 Decode 之间的网络状况（如带宽、延迟等）
# 若为 None 则自动生成全 0 矩阵
NET_FEAT = None

# ========================= 模型定义 =========================
class PDMatchingModel(nn.Module):
    """与原始代码完全相同的模型结构"""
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
        original_shape = x.shape
        if len(original_shape) == 3:
            x = x.view(-1, original_shape[-1])
        scores = self.net(x)
        if len(original_shape) == 3:
            scores = scores.view(original_shape[0], original_shape[1])
        return scores

# ========================= 辅助函数 =========================
def log_print(msg: str):
    """输出带时间戳和 [INFO] 前缀的日志"""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # 精确到毫秒
    print(f"[{timestamp}] [INFO] - {msg}")

def build_model_input_batch(state: Dict[str, Any]) -> np.ndarray:
    """构建所有 (M*N) 配对的输入特征，返回 (M*N, 13)"""
    req = np.array(state['req_feat'], dtype=np.float32)
    p = np.array(state['p_feat'], dtype=np.float32)
    d = np.array(state['d_feat'], dtype=np.float32)
    net = np.array(state['net_feat'], dtype=np.float32)
    M, N = p.shape[0], d.shape[0]

    req_exp = np.tile(req, (M * N, 1))
    p_exp = np.repeat(p, N, axis=0)
    d_exp = np.tile(d, (M, 1))
    net_flat = net.reshape(-1, 2)

    combined = np.concatenate([req_exp, p_exp, d_exp, net_flat], axis=1)
    return combined.astype(np.float32)

# ========================= 主调度函数 =========================
def main():
    log_print("强化学习调度器启动")

    # 1. 检查模型文件
    if not os.path.exists(MODEL_PATH):
        log_print(f"错误：模型文件不存在 {MODEL_PATH}")
        sys.exit(1)

    # 2. 加载模型
    model = PDMatchingModel(input_dim=13, hidden_dims=[128, 256, 128], dropout=0.0).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        log_print(f"模型加载成功：{MODEL_PATH}")
    except Exception as e:
        log_print(f"模型加载失败：{e}")
        sys.exit(1)

    # 3. 准备输入数据
    M = len(PREFILL_POOLS)
    N = len(DECODE_POOLS)
    if M == 0 or N == 0:
        log_print("错误：Prefill 或 Decode 池列表为空")
        sys.exit(1)

    p_feat = [[0.0, pool['load'], pool['rank']] for pool in PREFILL_POOLS]
    d_feat = [[0.0, pool['load'], pool['rank']] for pool in DECODE_POOLS]

    if NET_FEAT is None:
        net_feat = np.zeros((M, N, 2), dtype=np.float32)
    else:
        net_feat = np.array(NET_FEAT, dtype=np.float32)
        if net_feat.shape != (M, N, 2):
            log_print(f"错误：NET_FEAT 形状应为 ({M}, {N}, 2)，当前为 {net_feat.shape}")
            sys.exit(1)

    state = {
        'req_feat': REQ_FEAT,
        'p_feat': p_feat,
        'd_feat': d_feat,
        'net_feat': net_feat,
    }

    # 4. 批量推理
    batch_np = build_model_input_batch(state)   # (M*N, 13)
    batch_t = torch.from_numpy(batch_np).to(DEVICE)
    with torch.inference_mode():
        raw_scores = model(batch_t).squeeze(1)   # 原始分数（通常为负）
        # 取反得到正分数，并选择最大值对应的索引
        positive_scores = -raw_scores
        best_idx = torch.argmax(positive_scores).item()

    # 5. 输出表格（每一行带时间戳）
    log_print("\n\n\n\n\n\n\n\n\n\n")
    #log_print("所有配对 Q 值（已取正）如下：")
    headers = ["ID", "Prefill IP:Port", "Decode IP:Port", "Value"]
    col_widths = [4, 20, 20, 18]
    sep_line = "+" + "+".join(["-" * w for w in col_widths]) + "+"
    header_line = "|" + "|".join([f"{h:^{w}}" for h, w in zip(headers, col_widths)]) + "|"

    # 每行都通过 log_print 输出
    log_print(sep_line)
    log_print(header_line)
    log_print(sep_line)

    for idx in range(M * N):
        i = idx // N
        j = idx % N
        p_ip = f"{PREFILL_POOLS[i]['ip']}:{PREFILL_POOLS[i]['port']}"
        d_ip = f"{DECODE_POOLS[j]['ip']}:{DECODE_POOLS[j]['port']}"
        q_val = positive_scores[idx].item()  # 正分数
        row = f"|{idx:^{col_widths[0]}}|{p_ip:^{col_widths[1]}}|{d_ip:^{col_widths[2]}}|{q_val:^{col_widths[3]}.6f}|"
        log_print(row)

    log_print(sep_line)

    # 6. 输出调度决策
    best_i = best_idx // N
    best_j = best_idx % N
    chosen_prefill = PREFILL_POOLS[best_i]
    chosen_decode = DECODE_POOLS[best_j]
    #log_print(f"调度决策（最大正 Q 值，ID={best_idx}）")
    print(f"Scheduled to prefill IP: {chosen_prefill['ip']}:{chosen_prefill['port']} "
          f"and decode IP: {chosen_decode['ip']}:{chosen_decode['port']}")
    log_print("\n\n\n\n\n\n\n\n\n\n")

    log_print("调度完成")

if __name__ == "__main__":
    main()
