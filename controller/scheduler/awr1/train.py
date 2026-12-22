"""
================================================================================
PD 分离 LLM 推理调度器 —— 完整训练脚本
================================================================================

【用途】
训练一个打分模型 Q(s, c) 用于 PD 分离调度，输出 scheduler.pt 供
controller/scheduler/awr1/ 部署模块加载。

【与部署模块的关系】
本脚本的特征提取逻辑与 controller/scheduler/awr1/features.py 严格一致：
  · extract_state            : 8 维系统状态
  · extract_all_candidates   : 17 维候选特征（7 term + 4 P属性 + 4 D属性 + 2 网络）
  · 特征计算公式完全对齐 —— 训练和推理的特征必须一致，模型才有效

【整体方案】
Offline Contextual Bandit + AWR：
  · State: 8 维（请求大小 + 池负载 + 网络统计）
  · Action: (prefill 池 i, decode 池 j) 组合
  · Reward: 软 SLO（TTFT/TPOT 连续衰减）
  · Actor: Q(s, c) = MLP(state_emb, candidate) → 标量
  · Critic: V(s) = MLP(state) → 标量
  · 训练:
      Stage 1  Critic MSE 回归 r
      Stage 2  A(s,a) = r - V(s),  w = exp(A/β).clamp(0.1, 10)
      Stage 3  Actor AWR 加权 MSE 回归
  · 推理: Top-2 Boltzmann 采样

【数据来源】
4 种启发式策略混合采集的离线数据：
  · random_round_robin / min_compute_load / min_network_load / strongest_compute
（Offline RL 的标准设定 —— behavior policy 只需覆盖状态-动作空间）

【配置默认值来源（历史实验）】
  · β=1.0   : 效果最优（hit_K1 ≈ 0.83）
  · β=2.0   : 加权过弱，效果下降（hit_K1 ≈ 0.68）
  · LR=3e-4 : Adam + batch=64，曲线较自然
  · Top-2   : 质量与 argmax 相当，池多样性翻倍

【输出】
  · checkpoints/scheduler.pt          模型文件（含 actor / critic / config / metrics）
  · logs/scheduler/train.log          训练日志
  · logs/scheduler/critic_loss.png    Critic 训练曲线
  · logs/scheduler/actor_loss.png     Actor 训练曲线
  · logs/scheduler/v_dist.png         V(s) 分布
  · logs/scheduler/adv_dist.png       Advantage 分布
  · logs/scheduler/awr_weight.png     AWR 权重分布
  · logs/scheduler/topk_metrics.png   Top-K 评估指标

【运行】
  python3 train_scheduler.py

================================================================================
"""

import os
import glob
import pickle
import logging
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


# ==============================================================================
# 配置
# ==============================================================================

class Config:
    # ---- 数据 ----
    # 数据集路径（可包含多个）
    #   ./awr_merge_npso_1000 : 主数据集（含 4 种 collector 混合）
    #   ./awr                 : 补充数据集
    DATA_PATHS = ["./awr_merge_npso_1000", "./awr"]

    # 保留的 collector 类型（4 种启发式策略）
    # 实验发现：去掉 random 会略微降低泛化性，保留全部 4 种更好
    KEEP_COLLECTORS = {
        "random_round_robin",
        "min_compute_load",
        "min_network_load",
        "strongest_compute",
    }

    # PD 池数量（训练数据里固化为 3x3；模型本身支持任意 M×N）
    M = N = 3

    # 每个 state 桶最少样本数（用于评估 ground truth）
    MIN_SAMPLES_PER_BUCKET = 10

    # ---- 模型结构（必须与 awr1/model.py 一致）----
    STATE_DIM = 8
    CAND_DIM = 17
    HIDDEN_DIM = 64

    # ---- 训练超参 ----
    V_EPOCHS = 150            # Critic 最大 epoch
    Q_EPOCHS = 150            # Actor 最大 epoch
    LR = 3e-4                 # 学习率（Adam）
    L2 = 1e-4                 # 权重衰减
    PATIENCE = 30             # 早停耐心
    BATCH = 64                # batch size

    # AWR 超参
    BETA = 1.0                # 温度参数 β
    W_CLIP_MIN = 0.1          # 权重下界
    W_CLIP_MAX = 10.0         # 权重上界

    # 数据集划分
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    SEED = 42

    # ---- 推理超参（部署时用，这里用于评估）----
    TOP_K = 2
    TEMPERATURE = 1.0
    K_LIST = [1, 2, 3, 5]

    # ---- 输出 ----
    MODEL_PATH = "checkpoints/scheduler.pt"
    LOG_DIR = "logs/scheduler"


CFG = Config()


# ==============================================================================
# 日志与设备
# ==============================================================================

def setup_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "train.log")),
        ],
    )


def get_device() -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Device: %s", dev)
    return dev


# ==============================================================================
# 数据加载
# ==============================================================================

def resolve_files(path: str) -> List[str]:
    """把路径解析为 pkl 文件列表。支持三种输入：文件 / 目录 / 前缀。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.pkl")))
    d = os.path.dirname(path) or "."
    b = os.path.basename(path)
    s, e = os.path.splitext(b)
    return sorted(glob.glob(os.path.join(d, s + "_*" + (e or ".pkl"))))


def load_records(path: str) -> List[Dict]:
    """加载并按时序排序所有记录。"""
    files = resolve_files(path)
    recs = []
    for fp in files:
        with open(fp, "rb") as f:
            recs.extend(pickle.load(f))
    recs.sort(key=lambda x: x.get("timestamp", 0))
    return recs


def get_action_idx(rec: Dict) -> Optional[int]:
    """从记录中提取动作索引 k = i*N + j。"""
    a = rec.get("action", {})
    i, j = a.get("i"), a.get("j")
    return None if (i is None or j is None) else i * CFG.N + j


# ==============================================================================
# 特征提取 —— 与 awr1/features.py 严格一致
# ==============================================================================
# 关键：训练数据的特征必须与部署时从 PoolInfo 对象读到的特征一致。
#      本文件里的计算逻辑逐行复刻 awr1/features.py（从 dict 读字段）。
# ==============================================================================

EPS = 1e-6
LAT_INVALID = 1e6


def _norm(x, lo=0.01, hi=0.99):
    """min-max 归一化到 [lo, hi]。"""
    x = np.asarray(x, dtype=np.float32)
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < EPS:
        return np.full_like(x, (lo + hi) / 2.0)
    return np.clip((x - xmin) / (xmax - xmin + EPS), lo, hi)


def _capacity_loss(capacity_rank, request_rank):
    """不对称能力损失：能力过剩罚 0.5 倍，不足罚全价。"""
    diff = float(capacity_rank) - float(request_rank)
    if diff >= 0:
        return 0.5 * diff
    return abs(diff)


def extract_state(rec: Dict) -> Optional[np.ndarray]:
    """从 dict 提取 8 维 state —— 与 awr1/features.py 一致。"""
    ident = rec.get("identifier", {})
    p_pools = rec.get("prefill_pools", [])
    d_pools = rec.get("decode_pools", [])
    net = rec.get("network_states", [])

    if not p_pools or not d_pools:
        return None

    p_load = np.array([min(max(p.get("compute_load", 0), 0.0), 1.0) for p in p_pools], dtype=np.float32)
    d_load = np.array([min(max(d.get("compute_load", 0), 0.0), 1.0) for d in d_pools], dtype=np.float32)

    n_lat, n_bw = [], []
    for ns in net:
        lat = ns.get("latency", 0)
        bw = ns.get("bandwidth", 0)
        if np.isfinite(lat) and lat < LAT_INVALID / 2:
            n_lat.append(lat)
            n_bw.append(bw)

    return np.array([
        float(ident.get("input_idx", 0)) / 31.0,
        float(ident.get("output_idx", 0)) / 63.0,
        float(p_load.mean()) if len(p_load) else 0.0,
        float(p_load.max()) if len(p_load) else 0.0,
        float(p_load.std()) if len(p_load) else 0.0,
        float(d_load.mean()) if len(d_load) else 0.0,
        float(np.mean(n_lat)) if n_lat else 0.0,
        float(np.mean(n_bw)) if n_bw else 0.0,
    ], dtype=np.float32)


def extract_all_candidates(rec: Dict) -> Tuple[List[np.ndarray], List[int]]:
    """从 dict 提取所有候选的 17 维特征。

    ⚠️ 计算逻辑与 awr1/features.py 的 extract_all_candidates 完全一致。
       —— 这是训练/部署一致性的核心，改动必须两边同步。

    Returns:
        candidates:     List[(17,)]
        valid_actions:  List[k]  # k = i*N + j
    """
    p_pools = rec.get("prefill_pools", [])
    d_pools = rec.get("decode_pools", [])
    net = rec.get("network_states", [])
    ident = rec.get("identifier", {})

    M = len(p_pools)
    N = len(d_pools)
    if M == 0 or N == 0:
        return [], []

    # 网络状态查询表：(pid_p, pid_d) → (latency, bandwidth)
    net_map = {}
    for ns in net:
        pid_p = ns.get("prefill_pool_id")
        pid_d = ns.get("decode_pool_id")
        lat = ns.get("latency", LAT_INVALID)
        bw = ns.get("bandwidth", 0)
        if np.isfinite(lat) and lat < LAT_INVALID / 2:
            net_map[(pid_p, pid_d)] = (float(lat), float(bw))

    # ===== 原始量 =====
    p_flops = np.array([p.get("flops", 0) for p in p_pools], dtype=np.float32)
    p_load = np.array([min(max(p.get("compute_load", 0), 0.0), 1.0) for p in p_pools], dtype=np.float32)
    d_membw = np.array([d.get("mem_bw", 0) for d in d_pools], dtype=np.float32)
    d_load = np.array([min(max(d.get("compute_load", 0), 0.0), 1.0) for d in d_pools], dtype=np.float32)

    n_lat = np.full((M, N), LAT_INVALID, dtype=np.float32)
    n_bw = np.zeros((M, N), dtype=np.float32)
    net_valid = np.zeros((M, N), dtype=bool)
    for i, p in enumerate(p_pools):
        for j, d in enumerate(d_pools):
            key = (p.get("pool_id"), d.get("pool_id"))
            if key in net_map:
                lat, bw = net_map[key]
                n_lat[i, j] = lat
                n_bw[i, j] = bw
                net_valid[i, j] = True

    # ===== 请求需求 =====
    prompt_size = float(ident.get("input_idx", 0)) + 1.0
    gen_size = float(ident.get("output_idx", 0)) + 1.0
    prompt_rank = float(np.clip(prompt_size / 32.0, 0.03, 0.97))
    decode_rank = float(np.clip(gen_size / 64.0, 0.02, 0.98))

    # ===== 能力排名归一化 =====
    p_rank = _norm(p_flops)
    d_rank = _norm(d_membw)

    if net_valid.any():
        valid_lat = n_lat[net_valid]
        lat_min, lat_max = float(valid_lat.min()), float(valid_lat.max())
        if lat_max - lat_min > EPS:
            lat_rank = 1.0 - np.clip(
                (n_lat - lat_min) / (lat_max - lat_min + EPS), 0.0, 1.0)
        else:
            lat_rank = np.full_like(n_lat, 0.5)
        lat_rank[~net_valid] = 0.01

        if n_bw.max() > EPS:
            bw_rank = _norm(n_bw.flatten()).reshape(M, N)
        else:
            bw_rank = np.full_like(n_bw, 0.5)
        bw_rank[~net_valid] = 0.01

        net_rank = 0.5 * bw_rank + 0.5 * lat_rank
    else:
        lat_rank = np.full((M, N), 0.5, dtype=np.float32)
        bw_rank = np.full((M, N), 0.5, dtype=np.float32)
        net_rank = np.full((M, N), 0.5, dtype=np.float32)

    # ===== 时间占比 alpha =====
    p_time = prompt_size / (p_flops + EPS)
    d_time = gen_size / (d_membw + EPS)
    n_time = np.where(n_bw > EPS, prompt_size / (n_bw + EPS),
                       np.float32(LAT_INVALID))
    total_time = p_time[:, None] + d_time[None, :] + n_time

    alpha_p = p_time[:, None] / (total_time + EPS)
    alpha_d = d_time[None, :] / (total_time + EPS)
    alpha_n = n_time / (total_time + EPS)

    # ===== 能力匹配 =====
    p_match = np.array([1.0 - _capacity_loss(p_rank[i], prompt_rank)
                         for i in range(M)], dtype=np.float32)
    d_match = np.array([1.0 - _capacity_loss(d_rank[j], decode_rank)
                         for j in range(N)], dtype=np.float32)
    n_match = np.zeros((M, N), dtype=np.float32)
    for i in range(M):
        for j in range(N):
            n_match[i, j] = 1.0 - _capacity_loss(net_rank[i, j], prompt_rank)

    # ===== 负载均衡 =====
    p_delta = np.clip(p_time / (p_time.max() + EPS), 0.0, 1.0)
    d_delta = np.clip(d_time / (d_time.max() + EPS), 0.0, 1.0)

    p_var_after = np.zeros(M, dtype=np.float32)
    for i in range(M):
        new_load = p_load.copy()
        new_load[i] = min(1.0, new_load[i] + p_delta[i])
        p_var_after[i] = float(new_load.var())
    p_balance = np.clip(1.0 - p_var_after, 0.0, 1.0)

    d_var_after = np.zeros(N, dtype=np.float32)
    for j in range(N):
        new_load = d_load.copy()
        new_load[j] = min(1.0, new_load[j] + d_delta[j])
        d_var_after[j] = float(new_load.var())
    d_balance = np.clip(1.0 - d_var_after, 0.0, 1.0)

    # ===== 组装 17 维 =====
    candidates = []
    valid_actions = []
    for i in range(M):
        for j in range(N):
            p = p_pools[i]
            d = d_pools[j]

            term_vec = np.array([
                float(alpha_p[i, j] * p_match[i]),
                float(alpha_d[i, j] * d_match[j]),
                float(alpha_n[i, j] * n_match[i, j]),
                float(p_balance[i]),
                float(d_balance[j]),
                float(lat_rank[i, j]),
                float(bw_rank[i, j]),
            ], dtype=np.float32)

            p_attrs = np.array([
                float(min(max(p.get("compute_load", 0), 0.0), 1.0)),
                float(p.get("nic_load", 0)),
                float(p.get("flops", 0)) / 200.0,
                float(p.get("nic_bandwidth", 0)) / 1000.0,
            ], dtype=np.float32)

            d_attrs = np.array([
                float(min(max(d.get("compute_load", 0), 0.0), 1.0)),
                float(d.get("nic_load", 0)),
                float(d.get("mem_bw", 0)) / 1000.0,
                float(d.get("nic_bandwidth", 0)) / 1000.0,
            ], dtype=np.float32)

            if net_valid[i, j]:
                n_attrs = np.array([
                    float(n_lat[i, j]) / 100.0,
                    float(n_bw[i, j]) / 1000.0,
                ], dtype=np.float32)
            else:
                n_attrs = np.array([10.0, 0.001], dtype=np.float32)

            candidates.append(
                np.concatenate([term_vec, p_attrs, d_attrs, n_attrs]))
            valid_actions.append(i * N + j)

    return candidates, valid_actions


# ==============================================================================
# 奖励
# ==============================================================================

def compute_reward(rec: Dict) -> float:
    """软 SLO 奖励 —— 与训练目标一致。

    r = r_ttft + r_tpot，值域 [0, 2]
      · SLO 阈值内：线性衰减
      · 超出阈值：更慢衰减，最终归零
    """
    ttft = rec.get("ttft")
    tpot = rec.get("tpot")
    if ttft is None or tpot is None:
        return -1.0

    if ttft <= 6.0:
        r_ttft = 1.0 - 0.5 * (ttft / 6.0)
    else:
        r_ttft = 0.5 * max(0, 1 - (ttft - 6.0) / 14.0)

    if tpot <= 20.0:
        r_tpot = 1.0 - 0.5 * (tpot / 20.0)
    else:
        r_tpot = 0.5 * max(0, 1 - (tpot - 20.0) / 30.0)

    return r_ttft + r_tpot


# ==============================================================================
# 分桶与打包
# ==============================================================================

def build_buckets(records: List[Dict], num_buckets: int = 4) -> List[Tuple]:
    """用 4 维 state（input_rank, p_load_mean, d_load_mean, n_lat_mean）分桶。

    分桶仅用于**评估**——统计每个桶内候选的平均 reward 作为 ground truth。
    """
    keys = []
    for r in records:
        s = extract_state(r)
        keys.append(None if s is None else (s[0], s[2], s[5], s[6]))

    valid_k = [k for k in keys if k is not None]
    arr = np.array(valid_k)
    edges_list = []
    for i in range(arr.shape[1]):
        edges_list.append(
            np.unique(np.quantile(arr[:, i], np.linspace(0, 1, num_buckets + 1)))
        )

    buckets = []
    for k in keys:
        if k is None:
            buckets.append(None)
            continue
        b = []
        for i, e in enumerate(edges_list):
            idx = int(np.searchsorted(e, k[i], side="right")) - 1
            b.append(max(0, min(idx, len(e) - 2)))
        buckets.append(tuple(b))
    return buckets


def build_bucket_stats(records: List[Dict], buckets: List,
                        rewards: np.ndarray) -> Dict:
    """每个 state 桶内的 action 平均 reward（评估 ground truth）。"""
    bucket_to_idx = defaultdict(list)
    for i, b in enumerate(buckets):
        if b is not None:
            bucket_to_idx[b].append(i)

    stats = {}
    for b, idxs in bucket_to_idx.items():
        if len(idxs) < CFG.MIN_SAMPLES_PER_BUCKET:
            continue
        action_r = defaultdict(list)
        for k in idxs:
            a = get_action_idx(records[k])
            if a is not None:
                action_r[a].append(rewards[k])
        if len(action_r) < 2:
            continue
        stats[b] = {
            "action_mean": {a: float(np.mean(v)) for a, v in action_r.items()},
            "bucket_mean_reward": float(np.mean([rewards[i] for i in idxs])),
        }
    return stats


def pack_data(records: List[Dict], buckets: List, rewards: np.ndarray,
              bucket_stats: Dict) -> List[Dict]:
    """打包为训练数据。

    每条样本包含：
      state         : (8,)
      cands         : (K, 17)
      valid_actions : List[int]    有效候选的 k 索引
      chosen        : int          behavior policy 实际选择的候选在 cands 中的下标
      bucket_key    : tuple
      reward        : float
    """
    data = []
    for k, rec in enumerate(records):
        b = buckets[k]
        if b is None or b not in bucket_stats:
            continue
        s = extract_state(rec)
        if s is None:
            continue

        cands, valid_actions = extract_all_candidates(rec)
        if not cands:
            continue

        # 实际选择的动作必须是一个有效候选
        a = get_action_idx(rec)
        if a is None or a not in valid_actions:
            continue

        data.append({
            "state": s,
            "cands": np.stack(cands, axis=0),
            "valid_actions": valid_actions,
            "chosen": valid_actions.index(a),
            "bucket_key": b,
            "reward": float(rewards[k]),
        })
    return data


# ==============================================================================
# 模型定义 —— 与 awr1/model.py 一致
# ==============================================================================

class Critic(nn.Module):
    """V(s): 状态价值网络。"""
    def __init__(self, state_dim=CFG.STATE_DIM, hidden=CFG.HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s):
        return self.net(s).squeeze(-1)


class Actor(nn.Module):
    """Q(s, c): 候选打分网络 —— 必须与 awr1/model.py 完全一致。"""
    def __init__(self, state_dim=CFG.STATE_DIM, cand_dim=CFG.CAND_DIM,
                 hidden=CFG.HIDDEN_DIM):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, 16), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(16 + cand_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, c):
        h = self.state_enc(s)
        return self.head(torch.cat([h, c], dim=-1)).squeeze(-1)


# ==============================================================================
# Stage 1: Critic V(s) —— MSE 回归
# ==============================================================================

def train_critic(train_data: List[Dict], val_data: List[Dict],
                 device: torch.device) -> Tuple[Critic, Dict]:
    states_tr = torch.tensor(np.stack([d["state"] for d in train_data]),
                             dtype=torch.float32, device=device)
    rewards_tr = torch.tensor([d["reward"] for d in train_data],
                              dtype=torch.float32, device=device)
    states_va = torch.tensor(np.stack([d["state"] for d in val_data]),
                             dtype=torch.float32, device=device)
    rewards_va = torch.tensor([d["reward"] for d in val_data],
                              dtype=torch.float32, device=device)

    critic = Critic().to(device)
    opt = torch.optim.Adam(critic.parameters(), lr=CFG.LR,
                           weight_decay=CFG.L2)

    hist = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    no_improve = 0

    logging.info("Stage 1: Critic V(s) — MSE regression")
    for epoch in range(CFG.V_EPOCHS):
        critic.train()
        perm = torch.randperm(len(states_tr), device=device)
        ep = 0.0
        nb = 0
        for start in range(0, len(states_tr), CFG.BATCH):
            idx = perm[start:start + CFG.BATCH]
            pred = critic(states_tr[idx])
            loss = ((pred - rewards_tr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep += loss.item()
            nb += 1
        train_loss = ep / max(nb, 1)

        critic.eval()
        with torch.no_grad():
            v = critic(states_va)
            val_loss = ((v - rewards_va) ** 2).mean().item()

        hist["train"].append(train_loss)
        hist["val"].append(val_loss)

        if (epoch + 1) % 10 == 0:
            logging.info("  epoch %3d: train=%.4f val=%.4f",
                         epoch + 1, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in critic.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= CFG.PATIENCE:
                logging.info("  early stop at epoch %d", epoch + 1)
                break

    if best_state is not None:
        critic.load_state_dict(best_state)
    return critic, hist


# ==============================================================================
# Stage 2: Advantage 与 AWR 权重
# ==============================================================================

def compute_awr_weights(train_data: List[Dict], critic: Critic,
                        device: torch.device
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A(s,a) = r - V(s), w = exp(A/β).clamp(w_min, w_max)"""
    states = torch.tensor(np.stack([d["state"] for d in train_data]),
                          dtype=torch.float32, device=device)
    with torch.no_grad():
        v_pred = critic(states).cpu().numpy()

    rewards = np.array([d["reward"] for d in train_data])
    advs = rewards - v_pred
    advs_norm = (advs - advs.mean()) / (advs.std() + 1e-8)

    w = np.clip(np.exp(advs_norm / CFG.BETA),
                CFG.W_CLIP_MIN, CFG.W_CLIP_MAX)
    return w.astype(np.float32), v_pred, advs


# ==============================================================================
# Stage 3: Actor Q(s,c) —— AWR 加权 MSE
# ==============================================================================

def train_actor(train_data: List[Dict], val_data: List[Dict],
                weights: np.ndarray, device: torch.device
                ) -> Tuple[Actor, Dict]:
    states = torch.tensor(np.stack([p["state"] for p in train_data]),
                          dtype=torch.float32, device=device)
    cands = torch.tensor(np.stack([p["cands"] for p in train_data]),
                         dtype=torch.float32, device=device)
    rewards = torch.tensor([p["reward"] for p in train_data],
                           dtype=torch.float32, device=device)
    chosen = torch.tensor([p["chosen"] for p in train_data],
                          dtype=torch.long, device=device)
    w_t = torch.tensor(weights, dtype=torch.float32, device=device)

    B, K, _ = cands.shape
    states_exp = states.unsqueeze(1).expand(-1, K, -1)

    # val tensor
    val_states = torch.tensor(np.stack([p["state"] for p in val_data]),
                              dtype=torch.float32, device=device)
    val_cands = torch.tensor(np.stack([p["cands"] for p in val_data]),
                             dtype=torch.float32, device=device)
    val_rewards = torch.tensor([p["reward"] for p in val_data],
                               dtype=torch.float32, device=device)
    val_chosen = torch.tensor([p["chosen"] for p in val_data],
                              dtype=torch.long, device=device)
    vB, vK, _ = val_cands.shape
    val_states_exp = val_states.unsqueeze(1).expand(-1, vK, -1)

    model = Actor().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG.LR,
                           weight_decay=CFG.L2)

    hist = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    no_improve = 0

    logging.info("Stage 3: Actor Q(s,c) — AWR weighted MSE (β=%.2f)",
                 CFG.BETA)
    for epoch in range(CFG.Q_EPOCHS):
        model.train()
        perm = torch.randperm(len(states), device=device)
        ep = 0.0
        nb = 0
        for start in range(0, len(states), CFG.BATCH):
            idx = perm[start:start + CFG.BATCH]
            S = states_exp[idx].reshape(-1, states_exp.shape[-1])
            C = cands[idx].reshape(-1, cands.shape[-1])
            scores = model(S, C).view(len(idx), K)
            picked = scores.gather(1, chosen[idx].unsqueeze(1)).squeeze(1)
            loss = (w_t[idx] * (picked - rewards[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep += loss.item()
            nb += 1
        train_loss = ep / max(nb, 1)

        model.eval()
        with torch.no_grad():
            S = val_states_exp.reshape(-1, val_states_exp.shape[-1])
            C = val_cands.reshape(-1, val_cands.shape[-1])
            scores = model(S, C).view(vB, vK)
            picked = scores.gather(1, val_chosen.unsqueeze(1)).squeeze(1)
            val_loss = ((picked - val_rewards) ** 2).mean().item()

        hist["train"].append(train_loss)
        hist["val"].append(val_loss)

        if (epoch + 1) % 10 == 0:
            logging.info("  epoch %3d: train=%.4f val=%.4f",
                         epoch + 1, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= CFG.PATIENCE:
                logging.info("  early stop at epoch %d", epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


# ==============================================================================
# 评估
# ==============================================================================

def evaluate(actor: Actor, test_data: List[Dict],
             bucket_stats: Dict, device: torch.device) -> Dict:
    """评估指标：
        · Spearman(Q 排序, 真实 reward 排序)
        · Top-K 命中真实最优
        · Top-K 平均真实 reward
        · Top-K 池多样性
    """
    actor.eval()
    results = {K: {"hit": [], "rw": [], "n_pool": []} for K in CFG.K_LIST}
    spearman_list = []

    for d in test_data:
        b = d["bucket_key"]
        stats = bucket_stats.get(b)
        if stats is None:
            continue
        va = d["valid_actions"]
        K_max = len(va)
        real_r = np.array([stats["action_mean"].get(a, np.nan) for a in va],
                          dtype=np.float32)
        valid_mask = ~np.isnan(real_r)
        if valid_mask.sum() < 2:
            continue
        best_r = np.nanmax(real_r)

        s_t = torch.tensor(d["state"], dtype=torch.float32,
                           device=device).unsqueeze(0).expand(K_max, -1)
        c_t = torch.tensor(d["cands"], dtype=torch.float32, device=device)
        with torch.no_grad():
            scores = actor(s_t, c_t).cpu().numpy()

        if valid_mask.sum() >= 3:
            try:
                rho, _ = spearmanr(scores[valid_mask], real_r[valid_mask])
                if not np.isnan(rho):
                    spearman_list.append(rho)
            except Exception:
                pass

        for K in CFG.K_LIST:
            Keff = min(K, K_max)
            top_idx = np.argsort(-scores)[:Keff]
            top_reals = real_r[top_idx]
            valid_top = top_reals[~np.isnan(top_reals)]
            if len(valid_top) == 0:
                continue
            hit = 1.0 if abs(valid_top.max() - best_r) < 1e-6 else 0.0
            results[K]["hit"].append(hit)
            results[K]["rw"].append(float(np.mean(valid_top)))
            p_pools = set()
            for idx in top_idx:
                p_pools.add(va[idx] // CFG.N)
            results[K]["n_pool"].append(len(p_pools))

    return {
        "spearman": float(np.mean(spearman_list)) if spearman_list else 0.0,
        "results": results,
    }


# ==============================================================================
# 绘图
# ==============================================================================

def plot_curves(critic_hist, actor_hist, v_pred, advs, weights,
                eval_res, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams['axes.unicode_minus'] = False
    except ImportError:
        logging.warning("matplotlib not installed, skipping plots")
        return

    os.makedirs(out_dir, exist_ok=True)

    # Critic loss
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(critic_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(critic_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("Critic V(s) Training")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "critic_loss.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Actor loss
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(actor_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(actor_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch"); ax.set_ylabel("Weighted MSE Loss")
    ax.set_title("Actor Q(s,c) Training (AWR)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "actor_loss.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # V(s) 分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(v_pred, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    ax.set_xlabel("V(s)"); ax.set_ylabel("Count")
    ax.set_title(f"V(s) Distribution (mean={v_pred.mean():.3f})")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "v_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Advantage 分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(advs, bins=50, alpha=0.7, edgecolor='black', color='seagreen')
    ax.axvline(0, color='red', linestyle='--', label='A=0')
    ax.set_xlabel("A(s,a) = r - V(s)"); ax.set_ylabel("Count")
    ax.set_title("Advantage Distribution")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "adv_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # AWR 权重分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(weights, bins=50, alpha=0.7, edgecolor='black', color='coral')
    ax.set_xlabel("AWR Weight"); ax.set_ylabel("Count")
    ax.set_title(f"AWR Weight (max={weights.max():.2f})")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "awr_weight.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Top-K 指标
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    Ks = CFG.K_LIST
    hits = [np.mean(eval_res["results"][K]["hit"]) for K in Ks]
    rws = [np.mean(eval_res["results"][K]["rw"]) for K in Ks]
    nps = [np.mean(eval_res["results"][K]["n_pool"]) for K in Ks]

    axes[0].bar([str(K) for K in Ks], hits, color='steelblue')
    axes[0].set_xlabel("K"); axes[0].set_ylabel("Hit Rate")
    axes[0].set_title("Top-K Hit Best"); axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3)

    axes[1].bar([str(K) for K in Ks], rws, color='seagreen')
    axes[1].set_xlabel("K"); axes[1].set_ylabel("Real Reward")
    axes[1].set_title("Top-K Avg Real Reward"); axes[1].grid(True, alpha=0.3)

    axes[2].bar([str(K) for K in Ks], nps, color='coral')
    axes[2].set_xlabel("K"); axes[2].set_ylabel("Num Pools")
    axes[2].set_title("Top-K Pool Diversity"); axes[2].grid(True, alpha=0.3)

    fig.savefig(os.path.join(out_dir, "topk_metrics.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("曲线已保存到 %s", out_dir)


# ==============================================================================
# 主流程
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=CFG.DATA_PATHS,
                        help="数据路径（可多个）")
    parser.add_argument("--out", default=CFG.MODEL_PATH,
                        help="模型输出路径")
    parser.add_argument("--log_dir", default=CFG.LOG_DIR)
    parser.add_argument("--beta", type=float, default=CFG.BETA)
    parser.add_argument("--lr", type=float, default=CFG.LR)
    parser.add_argument("--batch", type=int, default=CFG.BATCH)
    args = parser.parse_args()

    # 覆盖配置
    CFG.BETA = args.beta
    CFG.LR = args.lr
    CFG.BATCH = args.batch
    CFG.MODEL_PATH = args.out
    CFG.LOG_DIR = args.log_dir

    setup_logging(CFG.LOG_DIR)
    device = get_device()

    logging.info("=" * 80)
    logging.info("PD Scheduler Training")
    logging.info("=" * 80)
    logging.info("Config:")
    logging.info("  data         = %s", args.data)
    logging.info("  out          = %s", CFG.MODEL_PATH)
    logging.info("  lr=%.0e batch=%d β=%.2f", CFG.LR, CFG.BATCH, CFG.BETA)
    logging.info("  V_epochs=%d Q_epochs=%d patience=%d",
                 CFG.V_EPOCHS, CFG.Q_EPOCHS, CFG.PATIENCE)

    # 1. 加载
    all_records = []
    for p in args.data:
        try:
            recs = load_records(p)
            logging.info("Loaded %s: %d records", p, len(recs))
            all_records.extend(recs)
        except Exception as e:
            logging.warning("Load %s failed: %s", p, e)

    valid = [r for r in all_records
             if r.get("collector_name") in CFG.KEEP_COLLECTORS
             and r.get("ttft") is not None
             and r.get("tpot") is not None]
    logging.info("After filter: %d records", len(valid))

    # 2. reward
    rewards = np.array([compute_reward(r) for r in valid])
    logging.info("Reward: mean=%.4f std=%.4f",
                 rewards.mean(), rewards.std())

    # 3. 分桶 + 打包
    buckets = build_buckets(valid)
    bucket_stats = build_bucket_stats(valid, buckets, rewards)
    full_data = pack_data(valid, buckets, rewards, bucket_stats)
    logging.info("Packed: %d samples, %d buckets",
                 len(full_data), len(bucket_stats))

    # 4. 划分
    n = len(full_data)
    rng = np.random.RandomState(CFG.SEED)
    perm = rng.permutation(n)
    n_test = int(n * CFG.TEST_RATIO)
    n_val = int(n * CFG.VAL_RATIO)
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]
    train_data = [full_data[i] for i in train_idx]
    val_data = [full_data[i] for i in val_idx]
    test_data = [full_data[i] for i in test_idx]
    logging.info("Split: train=%d val=%d test=%d",
                 len(train_data), len(val_data), len(test_data))

    # 5. 训练
    critic, critic_hist = train_critic(train_data, val_data, device)
    weights, v_pred, advs = compute_awr_weights(train_data, critic, device)
    logging.info("")
    logging.info("V(s): mean=%.4f std=%.4f", v_pred.mean(), v_pred.std())
    logging.info("A(s,a): mean=%.4f std=%.4f min=%.4f max=%.4f",
                 advs.mean(), advs.std(), advs.min(), advs.max())
    logging.info("w: mean=%.4f max=%.4f", weights.mean(), weights.max())

    actor, actor_hist = train_actor(train_data, val_data, weights, device)

    # 6. 评估
    eval_res = evaluate(actor, test_data, bucket_stats, device)
    logging.info("")
    logging.info("Evaluation:")
    logging.info("  Spearman: %.4f", eval_res["spearman"])
    for K in CFG.K_LIST:
        r = eval_res["results"][K]
        logging.info("  K=%d: hit=%.4f rw=%.4f n_pool=%.2f",
                     K,
                     np.mean(r["hit"]) if r["hit"] else 0,
                     np.mean(r["rw"]) if r["rw"] else 0,
                     np.mean(r["n_pool"]) if r["n_pool"] else 0)

    # 7. 保存模型（格式与 awr1 加载时一致）
    os.makedirs(os.path.dirname(CFG.MODEL_PATH) or ".", exist_ok=True)
    hit_K1 = (np.mean(eval_res["results"][1]["hit"])
              if eval_res["results"][1]["hit"] else 0.0)
    hit_K2 = (np.mean(eval_res["results"][2]["hit"])
              if eval_res["results"][2]["hit"] else 0.0)
    torch.save({
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "config": {
            "state_dim": CFG.STATE_DIM,
            "cand_dim": CFG.CAND_DIM,
            "hidden_dim": CFG.HIDDEN_DIM,
            "top_k": CFG.TOP_K,
            "temperature": CFG.TEMPERATURE,
            "beta": CFG.BETA,
            "lr": CFG.LR,
            "batch": CFG.BATCH,
        },
        "metrics": {
            "spearman": eval_res["spearman"],
            "hit_K1": float(hit_K1),
            "hit_K2": float(hit_K2),
        },
    }, CFG.MODEL_PATH)
    logging.info("Model saved: %s", CFG.MODEL_PATH)

    # 8. 绘图
    plot_curves(critic_hist, actor_hist, v_pred, advs, weights,
                eval_res, CFG.LOG_DIR)

    logging.info("=" * 80)
    logging.info("Training complete")
    logging.info("=" * 80)


if __name__ == "__main__":
    main()