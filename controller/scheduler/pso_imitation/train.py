#!/usr/bin/env python3
"""
离线监督学习训练脚本（带训练曲线）。
生成模拟数据，用 PSO 逻辑标注最优动作，训练模型学习 PSO 策略。
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import PDMatchingModel

# ==================== 配置 ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_SAMPLES = 100000  # 训练样本数
NUM_VALIDATION = 10000  # 验证样本数
BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 1e-3
HIDDEN_DIMS = [128, 256, 128]
SAVE_DIR = "models"
SAVE_PATH = os.path.join(SAVE_DIR, "offline_pso_model.pth")
PLOT_PATH = os.path.join(SAVE_DIR, "training_curves.png")

# 模拟参数范围
NUM_PREFILL = 3
NUM_DECODE = 3
M = NUM_PREFILL
N = NUM_DECODE
ACTION_SPACE = M * N

# 随机种子
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==================== 模拟 PSO 适应度函数 ====================
def calculate_pso_fitness(req_rank, p_rank, d_rank, p_load, d_load, latency_rank, bandwidth_rank):
    """
    模拟师兄 PSO 的适应度计算（越小越好）。
    用 rank 数据模拟三大维度：
      - 能力匹配（50%）：请求复杂度 vs Prefill/Decode 能力排名
      - 负载均衡（30%）：Prefill/Decode 负载越低越好
      - 网络质量（20%）：延迟排名（越小越好）+ 带宽排名（越大越好）

    返回 fitness 值（0~2 之间，越小表示配对越好）
    """
    # 能力匹配（差距越小越好）
    match_prefill = 1.0 - abs(req_rank - p_rank)
    match_decode = 1.0 - abs(req_rank - d_rank)
    ability_match = 0.5 * match_prefill + 0.5 * match_decode
    ability_loss = 1.0 - ability_match

    # 负载均衡（负载越低越好）
    load_score = 1.0 - (p_load + d_load) / 2.0
    load_loss = 1.0 - load_score

    # 网络质量（latency_rank 越小越好，bandwidth_rank 越大越好）
    latency_score = 1.0 - latency_rank
    bandwidth_score = bandwidth_rank
    network_score = 0.5 * latency_score + 0.5 * bandwidth_score
    network_loss = 1.0 - network_score

    # 加权融合
    fitness = 0.50 * ability_loss + 0.30 * load_loss + 0.20 * network_loss
    return fitness


def generate_random_state_and_label():
    """生成一个随机 state 和对应的最优动作标签"""
    # 1. 随机生成请求排名
    req_rank = random.uniform(0.01, 0.99)

    # 2. 随机生成 Prefill 池特征 (M, 3)
    p_flops_ranks = [random.uniform(0.01, 0.99) for _ in range(M)]
    p_loads = [random.uniform(0.0, 1.0) for _ in range(M)]
    p_distances = [random.choice([0.0, 1.0]) for _ in range(M)]

    # 3. 随机生成 Decode 池特征 (N, 3)
    d_membw_ranks = [random.uniform(0.01, 0.99) for _ in range(N)]
    d_loads = [random.uniform(0.0, 1.0) for _ in range(N)]
    d_distances = [random.choice([0.0, 1.0]) for _ in range(N)]

    # 4. 随机生成网络特征 (M, N, 2)
    latency_ranks = [[random.uniform(0.01, 0.99) for _ in range(N)] for _ in range(M)]
    bandwidth_ranks = [[random.uniform(0.01, 0.99) for _ in range(N)] for _ in range(M)]

    # 5. 计算每个配对 (i, j) 的 fitness，选最小的
    best_fitness = float('inf')
    best_action = 0

    for i in range(M):
        for j in range(N):
            fitness = calculate_pso_fitness(
                req_rank=req_rank,
                p_rank=p_flops_ranks[i],
                d_rank=d_membw_ranks[j],
                p_load=p_loads[i],
                d_load=d_loads[j],
                latency_rank=latency_ranks[i][j],
                bandwidth_rank=bandwidth_ranks[i][j],
            )
            action = i * N + j
            if fitness < best_fitness:
                best_fitness = fitness
                best_action = action

    # 6. 构建 state 字典（与 Controller 中的格式一致）
    state = {
        'req_feat': torch.tensor([req_rank], dtype=torch.float32),
        'p_feat': torch.tensor([
            [p_flops_ranks[i], p_loads[i], p_distances[i]]
            for i in range(M)
        ], dtype=torch.float32),
        'd_feat': torch.tensor([
            [d_membw_ranks[j], d_loads[j], d_distances[j]]
            for j in range(N)
        ], dtype=torch.float32),
        'net_feat': torch.tensor([
            [
                [latency_ranks[i][j], bandwidth_ranks[i][j]]
                for j in range(N)
            ]
            for i in range(M)
        ], dtype=torch.float32),
    }

    return state, best_action


def build_model_input_from_state(state):
    """将 state dict 转换为模型输入张量 (M*N, input_dim)"""
    req = state['req_feat']
    p = state['p_feat']
    d = state['d_feat']
    net = state['net_feat']

    M, N = p.shape[0], d.shape[0]
    req_exp = req.unsqueeze(0).unsqueeze(0).expand(M, N, -1)
    p_exp = p.unsqueeze(1).expand(-1, N, -1)
    d_exp = d.unsqueeze(0).expand(M, -1, -1)
    combined = torch.cat([req_exp, p_exp, d_exp, net], dim=-1)
    return combined.view(-1, combined.shape[-1])


# ==================== 生成数据集 ====================
def generate_dataset(num_samples):
    """生成离线训练数据集"""
    print(f"正在生成 {num_samples} 个样本...")
    states = []
    labels = []

    for _ in tqdm(range(num_samples), desc="生成数据"):
        state, label = generate_random_state_and_label()
        input_tensor = build_model_input_from_state(state)
        states.append(input_tensor)
        labels.append(label)

    states = torch.stack(states)
    labels = torch.tensor(labels, dtype=torch.long)

    return states, labels


# ==================== 训练函数 ====================
def train():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("=" * 60)
    print("离线监督学习训练 - 学习 PSO 调度策略")
    print(f"设备: {DEVICE}")
    print(f"样本数: {NUM_SAMPLES}")
    print(f"验证数: {NUM_VALIDATION}")
    print(f"批次大小: {BATCH_SIZE}")
    print(f"轮数: {EPOCHS}")
    print("=" * 60)

    # 1. 生成数据
    print("\n生成训练数据...")
    train_states, train_labels = generate_dataset(NUM_SAMPLES)
    print("\n生成验证数据...")
    val_states, val_labels = generate_dataset(NUM_VALIDATION)

    # 2. 创建 DataLoader
    train_dataset = TensorDataset(train_states, train_labels)
    val_dataset = TensorDataset(val_states, val_labels)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. 创建模型
    input_dim = 9
    model = PDMatchingModel(input_dim=input_dim, hidden_dims=HIDDEN_DIMS).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    # 4. 记录历史
    train_loss_history = []
    train_acc_history = []
    val_acc_history = []
    val_loss_history = []

    best_val_acc = 0.0

    # 5. 训练循环
    print(f"\n开始训练...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_states, batch_labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", leave=False):
            batch_states = batch_states.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            scores = model(batch_states)
            loss = criterion(scores, batch_labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(scores, dim=1)
            correct += (preds == batch_labels).sum().item()
            total += batch_labels.size(0)

        train_acc = correct / total if total > 0 else 0
        avg_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_loss)
        train_acc_history.append(train_acc)

        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for batch_states, batch_labels in val_loader:
                batch_states = batch_states.to(DEVICE)
                batch_labels = batch_labels.to(DEVICE)
                scores = model(batch_states)
                loss = criterion(scores, batch_labels)
                val_loss += loss.item()
                preds = torch.argmax(scores, dim=1)
                val_correct += (preds == batch_labels).sum().item()
                val_total += batch_labels.size(0)

        val_acc = val_correct / val_total if val_total > 0 else 0
        val_acc_history.append(val_acc)
        val_loss_history.append(val_loss / len(val_loader))

        scheduler.step()

        print(f"Epoch {epoch + 1:3d} | Loss: {avg_loss:.6f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✅ 模型已保存 (Val Acc: {val_acc:.4f})")

    # 6. 绘制训练曲线
    print("\n绘制训练曲线...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 曲线
    axes[0].plot(range(1, EPOCHS + 1), train_loss_history, label='Train Loss', color='blue')
    axes[0].plot(range(1, EPOCHS + 1), val_loss_history, label='Val Loss', color='red', linestyle='--')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curve')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # 准确率曲线
    axes[1].plot(range(1, EPOCHS + 1), train_acc_history, label='Train Acc', color='blue')
    axes[1].plot(range(1, EPOCHS + 1), val_acc_history, label='Val Acc', color='red', linestyle='--')
    axes[1].axhline(y=1.0 / ACTION_SPACE, color='gray', linestyle=':', label=f'Random ({1.0 / ACTION_SPACE:.3f})')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy Curve')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"✅ 训练曲线已保存: {PLOT_PATH}")

    print("\n" + "=" * 60)
    print(f"训练完成！最佳验证准确率: {best_val_acc:.4f}")
    print(f"模型保存至: {SAVE_PATH}")
    print(f"训练曲线保存至: {PLOT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    train()