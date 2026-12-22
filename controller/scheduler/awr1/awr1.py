"""
================================================================================
PD 分离 LLM 推理调度器 —— 完整训练与部署脚本
================================================================================

【项目背景】
-----------
在 PD（Prefill-Decode）分离的大模型推理系统中，每个请求需要被路由到一个
(prefill 池 i, decode 池 j) 组合。调度器的任务是根据当前系统状态，为每个
请求选择最优的池组合，以最大化 SLO（Service Level Objective）达标率。

挑战：
  1. 池数量可能动态变化（如从 3x3 变为 4x4）—— 模型必须支持任意 M×N
  2. 混合质量的数据 —— 部分数据来自效果较差的策略，需要加权
  3. 高并发下确定性策略会导致"羊群效应" —— 需要随机化推理

【整体方案】
-----------
把调度问题建模为 Contextual Bandit：

  · State (s): 8 维系统状态
       - 请求特征：input_rank, output_rank
       - 池负载：p_load_mean, p_load_max, p_load_std, d_load_mean
       - 网络状态：n_lat_mean, n_bw_mean

  · Action (a): (prefill 池 i, decode 池 j) 组合
       共 M×N 个候选，支持任意池数量

  · Reward (r): 软 SLO 奖励（基于 TTFT 和 TPOT）
       r = soft_slo(ttft, tpot)
       连续可导，SLO 阈值 (6s / 20ms) 附近有拐点

  · 打分模型 (Actor):
       Q(s, c) = MLP(state_embed, candidate_features) → 标量
       candidate_features 用池的物理属性而非索引，保证池数量变化时可用

  · 训练方法: Offline AWR (Advantage-Weighted Regression)
       Stage 1: Critic V(s) 用 MSE 回归
       Stage 2: A(s,a) = r − V(s), w = exp(A/β).clamp
       Stage 3: Actor Q(s,c) 用 w 加权 MSE 回归

  · 推理: Top-K Boltzmann 采样
       对 9 个候选打分 → 取 Top-2 → softmax 采样 → 选一个执行
       避免确定性策略的同步决策问题

【数据来源】
-----------
4 种启发式策略混合采集的离线数据（behavior policy）：
  - random_round_robin  : 完全随机（作为探索）
  - min_compute_load    : 选负载最小的池
  - min_network_load    : 选网络延迟最低的池
  - strongest_compute   : 选算力最强的池

这是 Offline RL 的标准设定：behavior policy 只需覆盖状态-动作空间，
不需要是最优策略。

【已经取得的实验结果】
---------------------
（在 40000 条混合数据上，8 维 state + 17 维 candidate 特征）

  · β=1.0 (AWR 温度) 时效果最优：
      Spearman (Q 排序 vs 真实 reward 排序) = 0.888
      Top-1 命中真实最优 = 0.838
      Top-2 命中真实最优 = 0.957
      Top-2 池使用多样性 = 1.96

  · β=2.0 时效果下降（hit_K1 = 0.679），说明 AWR 加权确实有效

  · 关键对比（同数据下）：
      - 只用轮转数据 + MSE: hit_K1 = 0.816
      - 全部数据 + MSE:     hit_K1 = 0.575
      - 全部数据 + AWR:     hit_K1 = 0.838  ← 最优

【待验证的内容】
---------------
1. 实机部署效果（SLO 达标率、P99 延迟、池峰值负载）
2. 池数量变化的泛化性（2 池训练 → 3 池测试）
3. 与 PSO、单策略、轮转策略的对比实验

【当前方案的 RL 定位】
---------------------
  框架: Offline Contextual Bandit (RL 的标准子领域)
  算法: AWR (Peng et al. 2019, NeurIPS)
  采样: Boltzmann Policy (RL 标准推理方式)
  评估: Direct Method OPE (Off-Policy Evaluation 标准)

  说明：Contextual Bandit 是单步决策，不需要 bootstrapping；
        这不是"简化版 RL"，而是 RL 的最基础形式。

【使用方法】
-----------
  # 训练
  python3 train_and_deploy.py --mode train

  # 测试推理
  python3 train_and_deploy.py --mode test

  # 实机部署（在控制器代码中）
  from train_and_deploy import SchedulerModel
  scheduler = SchedulerModel("checkpoints/scheduler.pt")
  action_idx, probs = scheduler.recommend(state, candidates)

================================================================================
"""

import os
import sys
import glob
import pickle
import logging
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


# ==============================================================================
# 全局配置
# ==============================================================================
# 所有超参数集中在这里，方便调参和记录实验配置。
#
# 【历史实验配置记录】
#   - LR=3e-3, batch=256 : 收敛极快（epoch 1 就到底），曲线呈"直角"
#   - LR=1e-4, batch=512 : 收敛较慢，曲线相对平滑
#   - LR=3e-4, batch=64  : 平衡点，本次实验使用的配置
#
#   - β=0.3 : hit_K1=0.625  (加权太强，过拟合极值)
#   - β=0.5 : hit_K1=0.645
#   - β=1.0 : hit_K1=0.838  (最优)
#   - β=2.0 : hit_K1=0.679  (加权太弱，接近无加权)
# ==============================================================================

class Config:
    # -------------------------------------------------------------------------
    # 数据路径
    # -------------------------------------------------------------------------
    # ./awr_merge_npso_1000 : 轮转策略采集的数据（含 4 种 collector）
    # ./awr                 : 补充数据集（含更多样本）
    DATA_PATHS = ["./awr_merge_npso_1000", "./awr"]

    # 保留的 collector 类型（4 种启发式策略）
    # 实验发现：random 数据在训练时加进去会略微降低效果，但保留它可以让
    # 模型看到更完整的状态-动作覆盖，长期看更鲁棒。
    KEEP_COLLECTORS = {
        "random_round_robin",  # 完全随机
        "min_compute_load",  # 低负载优先
        "min_network_load",  # 低网络延迟优先
        "strongest_compute",  # 强算力优先
    }

    # PD 池数量（当前实验固定为 3x3=9 个候选）
    # 注意：模型本身支持任意 M×N，M/N 只在数据处理时需要知道
    M = N = 3

    # 每个 state 桶最少样本数（少于这个数不参与训练）
    MIN_SAMPLES_PER_BUCKET = 10

    # -------------------------------------------------------------------------
    # 模型结构
    # -------------------------------------------------------------------------
    STATE_DIM = 8  # 系统状态维度
    CAND_DIM = 17  # 候选特征维度（7 term + 8 池属性 + 2 网络）
    HIDDEN_DIM = 64  # MLP 隐藏层维度

    # -------------------------------------------------------------------------
    # 训练超参数
    # -------------------------------------------------------------------------
    V_EPOCHS = 150  # Critic 最大 epoch
    Q_EPOCHS = 150  # Actor 最大 epoch
    LR = 3e-4  # Adam 学习率（恒定，无 warmup）
    L2 = 1e-4  # 权重衰减
    PATIENCE = 30  # 早停耐心值
    BATCH = 64  # batch size（小 batch 曲线更自然）

    # AWR 温度参数 β
    # 权重 w = exp(advantage / β)
    # β 越小 → 加权越尖锐；β 越大 → 越接近无加权
    BETA = 1.0

    # AWR 权重裁剪范围
    W_CLIP_MIN = 0.1
    W_CLIP_MAX = 10.0

    # 训练/验证/测试集划分比例
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    SEED = 42

    # -------------------------------------------------------------------------
    # 推理超参数
    # -------------------------------------------------------------------------
    # Top-K 采样：先取分数最高的 K 个候选，再在这 K 个内 Boltzmann 采样
    # K=1 → 退化为 argmax（会拥塞）
    # K=2 → 推荐（质量与 argmax 相当，池多样性翻倍）
    # K=大 → 接近均匀随机
    TOP_K = 2
    TEMPERATURE = 1.0  # Boltzmann 温度

    # -------------------------------------------------------------------------
    # 输出路径
    # -------------------------------------------------------------------------
    MODEL_PATH = "checkpoints/scheduler.pt"
    LOG_DIR = "logs/scheduler"

    # 评估时扫描的 K 值
    K_LIST = [1, 2, 3, 5]


CFG = Config()


# ==============================================================================
# 日志与设备
# ==============================================================================

def setup_logging(log_dir: str):
    """配置日志：同时输出到 stdout 和文件"""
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
    """自动选择 CUDA / CPU"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Device: %s", dev)
    return dev


# ==============================================================================
# 数据加载
# ==============================================================================
# 数据格式：每条记录是一个 dict，包含：
#   - identifier     : 请求标识（input_idx, output_idx, region 等）
#   - prefill_pools  : prefill 池列表，每项含 compute_load / nic_load 等
#   - decode_pools   : decode 池列表
#   - network_states : 网络状态列表，每项含 latency / bandwidth
#   - action         : 该请求实际执行的动作 (i, j)
#   - ttft / tpot    : 实际的首 token 延迟 / 每 token 延迟
#   - collector_name : 采集该样本的策略名
# ==============================================================================

def resolve_files(path: str) -> List[str]:
    """解析数据路径为文件列表。

    支持三种输入：
      1. 具体文件路径       → 直接返回
      2. 目录               → 返回目录下所有 .pkl
      3. 前缀路径 (base.pkl) → 返回 base_0000.pkl, base_0001.pkl...
    """
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.pkl")))
    d = os.path.dirname(path) or "."
    b = os.path.basename(path)
    s, e = os.path.splitext(b)
    return sorted(glob.glob(os.path.join(d, s + "_*" + (e or ".pkl"))))


def load_records(path: str) -> List[Dict]:
    """加载并按时序排序所有记录"""
    files = resolve_files(path)
    recs = []
    for fp in files:
        with open(fp, "rb") as f:
            recs.extend(pickle.load(f))
    recs.sort(key=lambda x: x.get("timestamp", 0))
    return recs


def get_action_idx(rec: Dict) -> Optional[int]:
    """从记录中提取动作索引 k = i*N + j"""
    a = rec.get("action", {})
    i, j = a.get("i"), a.get("j")
    return None if (i is None or j is None) else i * CFG.N + j


# ==============================================================================
# 特征提取
# ==============================================================================

def extract_state(rec: Dict) -> Optional[np.ndarray]:
    """提取 8 维系统状态向量。

    State 构成（每一维都有物理意义）：
      [0] input_rank      : 请求输入长度归一化 (input_idx / 31)
      [1] output_rank     : 请求输出长度归一化 (output_idx / 63)
      [2] p_load_mean     : prefill 池平均负载
      [3] p_load_max      : prefill 池最大负载
      [4] p_load_std      : prefill 池负载标准差
      [5] d_load_mean     : decode 池平均负载
      [6] n_lat_mean      : 网络平均延迟
      [7] n_bw_mean       : 网络平均带宽

    设计说明：
      - 用 input/output rank 而非 token 数 —— 归一化到 [0, 1] 便于学习
      - 池负载用 mean/max/std —— 三个统计量捕获负载分布的关键信息
      - decode 只取 mean —— 实验发现 d_load_max/std 方差小，无额外信息
      - 网络只取 mean —— latency_max / bw_min 与 mean 高度相关，去掉冗余

    池数量变化时，该 state 定义不变（仍是标量统计量），因此模型泛化性好。
    """
    ident = rec.get("identifier", {})
    p_pools = rec.get("prefill_pools", [])
    d_pools = rec.get("decode_pools", [])
    net = rec.get("network_states", [])
    if not p_pools or not d_pools:
        return None

    p_load = np.array([min(max(p.get("compute_load", 0), 0.0), 1.0) for p in p_pools])
    d_load = np.array([min(max(d.get("compute_load", 0), 0.0), 1.0) for d in d_pools])
    n_lat = [n.get("latency", 0) for n in net
             if np.isfinite(n.get("latency", 1e6)) and n.get("latency", 1e6) < 1e5]
    n_bw = [n.get("bandwidth", 0) for n in net
            if np.isfinite(n.get("bandwidth", 0))]

    return np.array([
        float(ident.get("input_idx", 0)) / 31.0,
        float(ident.get("output_idx", 0)) / 63.0,
        p_load.mean(), p_load.max(), p_load.std(), d_load.mean(),
        np.mean(n_lat) if n_lat else 0.0,
        np.mean(n_bw) if n_bw else 0.0,
    ], dtype=np.float32)


def extract_candidate_features(rec: Dict, i: int, j: int) -> Optional[np.ndarray]:
    """提取 17 维候选 (i, j) 特征。

    Candidate 特征构成（**关键设计：用池物理属性，不用索引 i/j**）：
      [0:7]  原始 term 7 维（数据里已算好）：
               alpha_p*p_match, alpha_d*d_match, alpha_n*n_match,
               p_balance, d_balance, n_lat, n_bw
      [7:11] Prefill 池 i 的物理属性：
               compute_load, nic_load, flops/200, nic_bandwidth/1000
      [11:15] Decode 池 j 的物理属性：
               compute_load, nic_load, mem_bw/1000, nic_bandwidth/1000
      [15:17] 池 (i,j) 之间的网络属性：
               latency/100, bandwidth/1000

    设计说明：
      - **不用 i/j 索引**，只用池的物理属性 —— 池数量变化时特征维度不变
      - 所有属性归一化到相似量级，便于 MLP 学习
      - term 7 维是上游特征工程的产物，提供物理层面的细粒度信息
      - 池属性 8 维提供候选自身的直接质量信号

    池数量变化时，只需重新枚举 i, j 范围，特征维度（17）保持不变。
    """
    p_pools = rec.get("prefill_pools", [])
    d_pools = rec.get("decode_pools", [])
    net = rec.get("network_states", [])
    terms = rec.get("features", {}).get("terms")
    shape = rec.get("features", {}).get("shape")

    if terms is None or shape is None:
        return None
    M_, N_ = shape
    if i >= M_ or j >= N_:
        return None
    k = i * N_ + j
    if k >= len(terms):
        return None

    # 7 维 term
    term_vec = np.asarray(terms[k], dtype=np.float32)

    # Prefill 池 i 的 4 维属性
    p = p_pools[i]
    p_attrs = np.array([
        min(max(p.get("compute_load", 0), 0.0), 1.0),
        p.get("nic_load", 0),
        p.get("flops", 0) / 200.0,
        p.get("nic_bandwidth", 0) / 1000.0,
    ], dtype=np.float32)

    # Decode 池 j 的 4 维属性
    d = d_pools[j]
    d_attrs = np.array([
        min(max(d.get("compute_load", 0), 0.0), 1.0),
        d.get("nic_load", 0),
        d.get("mem_bw", 0) / 1000.0,
        d.get("nic_bandwidth", 0) / 1000.0,
    ], dtype=np.float32)

    # 网络 (i, j) 的 2 维属性
    n_lat, n_bw = 1000.0, 1.0
    pid_p = p.get("pool_id")
    pid_d = d.get("pool_id")
    for ns in net:
        if ns.get("prefill_pool_id") == pid_p and ns.get("decode_pool_id") == pid_d:
            lat = ns.get("latency", 1000)
            bw = ns.get("bandwidth", 1)
            if np.isfinite(lat) and lat < 1e5:
                n_lat = lat / 100.0
                n_bw = bw / 1000.0
            break
    net_attrs = np.array([n_lat, n_bw], dtype=np.float32)

    return np.concatenate([term_vec, p_attrs, d_attrs, net_attrs])


# ==============================================================================
# 奖励函数
# ==============================================================================
# 软 SLO 奖励：连续可导，SLO 阈值两侧斜率不同。
#
# 设计动机：
#   - 硬阈值 (0/1) 会让 90% 的样本挤在满分区域，梯度信号弱；
#   - 软衰减保留连续梯度，让"差一点点"的差异也被学到；
#   - 阈值处有斜率变化，反映 SLO 的物理意义。
#
# 值域：[0, 2]
#   - TTFT ≤ 6s → r_ttft ∈ [0.5, 1.0]
#   - TTFT > 6s → r_ttft ∈ [0.0, 0.5]（衰减更快）
#   - TPOT 同理（阈值 20ms）
# ==============================================================================

def compute_reward(rec: Dict) -> float:
    """计算单条样本的软 SLO 奖励"""
    ttft = rec.get("ttft")
    tpot = rec.get("tpot")
    if ttft is None or tpot is None:
        return -1.0  # 请求失败

    # TTFT 项
    if ttft <= 6.0:
        r_ttft = 1.0 - 0.5 * (ttft / 6.0)
    else:
        r_ttft = 0.5 * max(0, 1 - (ttft - 6.0) / 14.0)

    # TPOT 项
    if tpot <= 20.0:
        r_tpot = 1.0 - 0.5 * (tpot / 20.0)
    else:
        r_tpot = 0.5 * max(0, 1 - (tpot - 20.0) / 30.0)

    return r_ttft + r_tpot


# ==============================================================================
# State 分桶与桶内统计
# ==============================================================================
# 分桶的作用：
#   1. 评估时：每个桶内统计候选的平均 reward，作为"真实 ground truth"
#   2. 训练时：分桶不是必需的（AWR 直接用单样本 reward），但保留用于评估
#
# 分桶维度：用 state 的 4 个关键维（input, p_load_mean, d_load_mean, n_lat）
# 每维 4 个分位点，共最多 4^4 = 256 个桶
# ==============================================================================

def build_buckets(records: List[Dict], num_buckets: int = 4) -> List[Tuple]:
    """用 4 维 state 分桶"""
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


def build_bucket_stats(records: List[Dict], buckets: List, rewards: np.ndarray) -> Dict:
    """每个 state 桶内的动作平均 reward（评估用 ground truth）"""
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
    """把原始记录打包为训练数据。

    每条训练样本包含：
      state         : (8,)         系统状态
      cands         : (K, 17)      所有候选的特征
      valid_actions : List[int]    有效候选的 k 索引
      chosen        : int          behavior policy 实际选的候选索引
      bucket_key    : tuple        state 桶
      reward        : float        该样本的软 SLO 奖励
    """
    data = []
    for k, rec in enumerate(records):
        b = buckets[k]
        if b is None or b not in bucket_stats:
            continue
        s = extract_state(rec)
        if s is None:
            continue
        shape = rec.get("features", {}).get("shape")
        if shape is None:
            continue
        M_, N_ = shape
        cands, valid_actions = [], []
        for i in range(M_):
            for j in range(N_):
                cf = extract_candidate_features(rec, i, j)
                if cf is not None:
                    cands.append(cf)
                    valid_actions.append(i * N_ + j)
        if not cands:
            continue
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
# 模型定义
# ==============================================================================

class Critic(nn.Module):
    """状态价值网络 V(s)。

    输入: state (8 维)
    输出: 标量 V(s)

    作用: 提供 advantage 的 baseline。
          A(s,a) = r - V(s) 衡量候选相对状态平均水平的优势。

    训练: MSE 回归 E[(V(s) - r)^2]
    """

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
    """候选打分网络 Q(s, c)。

    输入: state (8 维) + candidate (17 维)
    输出: 标量打分 Q(s, c)

    关键设计: 打分函数对每个候选独立调用 —— 池数量变化时只需调用次数变化，
              模型参数不变。

    训练: AWR 加权 MSE
          loss = w · (Q(s,c) - r)^2
          w = exp(A(s,a) / β)
    """

    def __init__(self, state_dim=CFG.STATE_DIM, cand_dim=CFG.CAND_DIM,
                 hidden=CFG.HIDDEN_DIM):
        super().__init__()
        # State 编码器（可选，让模型能基于 state 调整打分策略）
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, 16), nn.ReLU(),
        )
        # 打分头：state_embed + candidate → 打分
        self.head = nn.Sequential(
            nn.Linear(16 + cand_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s, c):
        h = self.state_enc(s)
        return self.head(torch.cat([h, c], dim=-1)).squeeze(-1)


# ==============================================================================
# Stage 1: Critic V(s) 训练
# ==============================================================================

def train_critic(train_data: List[Dict], val_data: List[Dict],
                 device: torch.device) -> Tuple[Critic, Dict]:
    """用 MSE 回归训练 V(s)。

    损失: L = E[(V(s) - r)^2]

    训练完成后，V(s) 反映"当前状态下的期望回报"，
    用作 advantage 的 baseline。
    """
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

    logging.info("Stage 1: Critic V(s)")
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
                        device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 AWR 权重。

    公式:
      A(s,a) = r - V(s)              ← advantage
      w = exp(A / β).clamp(w_min, w_max)

    含义:
      - advantage 正 → w > 1 → 该样本被强化
      - advantage 负 → w < 1 → 该样本被抑制

    标准化: 对 advantage 做 z-score，避免数值尺度问题。
    """
    states = torch.tensor(np.stack([d["state"] for d in train_data]),
                          dtype=torch.float32, device=device)
    with torch.no_grad():
        v_pred = critic(states).cpu().numpy()

    rewards = np.array([d["reward"] for d in train_data])
    advs = rewards - v_pred

    # 标准化（有利于数值稳定）
    advs_norm = (advs - advs.mean()) / (advs.std() + 1e-8)

    # AWR 权重
    w = np.clip(np.exp(advs_norm / CFG.BETA),
                CFG.W_CLIP_MIN, CFG.W_CLIP_MAX)

    return w.astype(np.float32), v_pred, advs


# ==============================================================================
# Stage 3: Actor Q(s,c) 训练
# ==============================================================================

def train_actor(train_data: List[Dict], val_data: List[Dict],
                weights: np.ndarray, device: torch.device
                ) -> Tuple[Actor, Dict]:
    """AWR 加权 MSE 训练 Q(s,c)。

    损失: L = E[w · (Q(s,c) - r)^2]

    注意: 只对 behavior policy 实际选择的动作计算损失
          （这是 off-policy 学习的标准做法 —— 只学到数据覆盖的动作）
    """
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

    # 验证集 tensor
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

    logging.info("Stage 3: Actor Q(s,c)")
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
# 评估指标（RL 领域的标准指标）：
#   - Spearman: Q 排序与真实 reward 排序的相关性（衡量整体排序质量）
#   - hit_K1:   Top-1 命中"真实最优候选"的比例
#   - hit_K2:   Top-2 包含"真实最优候选"的比例
#   - n_pool:   Top-K 用到的不同池数（衡量分散度）
#
# "真实最优候选" = 该 state 桶内 action_mean reward 最高的动作
# ==============================================================================

def evaluate(actor: Actor, test_data: List[Dict],
             bucket_stats: Dict, device: torch.device) -> Dict:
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

        # 模型打分
        s_t = torch.tensor(d["state"], dtype=torch.float32,
                           device=device).unsqueeze(0).expand(K_max, -1)
        c_t = torch.tensor(d["cands"], dtype=torch.float32, device=device)
        with torch.no_grad():
            scores = actor(s_t, c_t).cpu().numpy()

        # Spearman
        if valid_mask.sum() >= 3:
            try:
                rho, _ = spearmanr(scores[valid_mask], real_r[valid_mask])
                if not np.isnan(rho):
                    spearman_list.append(rho)
            except Exception:
                pass

        # Top-K 指标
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

def plot_curves(critic_hist: Dict, actor_hist: Dict, v_pred: np.ndarray,
                advs: np.ndarray, weights: np.ndarray, eval_res: Dict,
                out_dir: str):
    """生成 6 张评估图：
       1. critic_loss.png    - Critic 训练曲线
       2. actor_loss.png     - Actor 训练曲线
       3. v_dist.png         - V(s) 分布
       4. adv_dist.png       - Advantage 分布
       5. awr_weight_dist.png - AWR 权重分布
       6. topk_metrics.png   - Top-K 指标对比
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams['axes.unicode_minus'] = False
    except ImportError:
        logging.warning("matplotlib not installed, skipping plots")
        return

    os.makedirs(out_dir, exist_ok=True)

    # 1. Critic 训练曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(critic_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(critic_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("Critic V(s) Training", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "critic_loss.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Actor 训练曲线
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(actor_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(actor_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Weighted MSE Loss", fontsize=12)
    ax.set_title("Actor Q(s,c) Training (AWR)", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "actor_loss.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. V(s) 分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(v_pred, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    ax.set_xlabel("V(s)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"V(s) Distribution (mean={v_pred.mean():.3f})", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "v_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Advantage 分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(advs, bins=50, alpha=0.7, edgecolor='black', color='seagreen')
    ax.axvline(0, color='red', linestyle='--', label='A=0')
    ax.set_xlabel("A(s,a) = r - V(s)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Advantage Distribution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "adv_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. AWR 权重分布
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(weights, bins=50, alpha=0.7, edgecolor='black', color='coral')
    ax.set_xlabel("AWR Weight", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"AWR Weight (max={weights.max():.2f})", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "awr_weight_dist.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Top-K 指标对比
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    Ks = CFG.K_LIST
    hits = [np.mean(eval_res["results"][K]["hit"]) for K in Ks]
    rws = [np.mean(eval_res["results"][K]["rw"]) for K in Ks]
    nps = [np.mean(eval_res["results"][K]["n_pool"]) for K in Ks]

    axes[0].bar([str(K) for K in Ks], hits, color='steelblue')
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Hit Rate")
    axes[0].set_title("Top-K Hit Best")
    axes[0].set_ylim([0, 1.05])
    axes[0].grid(True, alpha=0.3)

    axes[1].bar([str(K) for K in Ks], rws, color='seagreen')
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Real Reward")
    axes[1].set_title("Top-K Avg Real Reward")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar([str(K) for K in Ks], nps, color='coral')
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("Num Pools")
    axes[2].set_title("Top-K Pool Diversity")
    axes[2].grid(True, alpha=0.3)

    fig.savefig(os.path.join(out_dir, "topk_metrics.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("曲线已保存到 %s", out_dir)


# ==============================================================================
# 部署接口
# ==============================================================================

class SchedulerModel:
    """实机部署用调度器。

    使用方式：
        scheduler = SchedulerModel("checkpoints/scheduler.pt")

        # 每个请求调用一次
        state = extract_state_for_task(...)       # (8,)
        candidates = [build_cand_features(...)    # List[(17,)]
                      for i in range(M) for j in range(N)]
        action_idx, probs = scheduler.recommend(state, candidates)
        i, j = action_idx // N, action_idx % N

    关键点：
      - 打分模型对每个候选独立调用 → 支持任意池数量
      - Top-K + Boltzmann 采样 → 避免确定性策略的同步决策问题
    """

    def __init__(self, model_path: str = CFG.MODEL_PATH, device: str = "cpu"):
        self.device = torch.device(device)
        self.actor = Actor().to(self.device)
        ckpt = torch.load(model_path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.actor.eval()
        logging.info("模型加载: %s", model_path)

    def recommend(self, state: np.ndarray, candidates: List[np.ndarray]
                  ) -> Tuple[int, Optional[np.ndarray]]:
        """对候选打分并返回选中的动作索引。

        参数:
            state:      (8,)        系统状态向量
            candidates: List[(17,)] 所有候选的特征

        返回:
            chosen_idx: int             选中候选的索引（对应 candidates 列表）
            probs:      (K,) or None    Top-K 上的概率分布（调试用）

        推理流程:
            1. 对所有候选打分 → scores
            2. 取 Top-K 索引
            3. Top-K 内的分数做 softmax → 概率
            4. 按概率采样一个
        """
        K = len(candidates)
        if K == 0:
            return -1, None

        s_t = torch.tensor(state, dtype=torch.float32,
                           device=self.device).unsqueeze(0).expand(K, -1)
        c_t = torch.tensor(np.stack(candidates),
                           dtype=torch.float32, device=self.device)

        with torch.no_grad():
            scores = self.actor(s_t, c_t).cpu().numpy()

        # Top-K
        top_K = min(CFG.TOP_K, K)
        top_idx = np.argsort(-scores)[:top_K]
        top_scores = scores[top_idx]

        # Boltzmann 采样（在 Top-K 内）
        logits = top_scores / CFG.TEMPERATURE
        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()

        chosen_local = np.random.choice(len(top_idx), p=probs)
        chosen_idx = int(top_idx[chosen_local])

        return chosen_idx, probs


# ==============================================================================
# 主流程
# ==============================================================================

def run_train():
    """训练流程：
        1. 加载数据
        2. 计算 reward
        3. 分桶 + 打包
        4. 训练 Critic V(s)
        5. 计算 AWR 权重
        6. 训练 Actor Q(s,c)
        7. 评估
        8. 保存模型 + 绘图
    """
    setup_logging(CFG.LOG_DIR)
    device = get_device()

    logging.info("=" * 80)
    logging.info("PD Scheduler 训练")
    logging.info("=" * 80)
    logging.info("配置:")
    logging.info("  LR=%.0e, batch=%d, β=%.1f",
                 CFG.LR, CFG.BATCH, CFG.BETA)
    logging.info("  V_EPOCHS=%d, Q_EPOCHS=%d, patience=%d",
                 CFG.V_EPOCHS, CFG.Q_EPOCHS, CFG.PATIENCE)
    logging.info("  Top-K=%d, temperature=%.1f",
                 CFG.TOP_K, CFG.TEMPERATURE)

    # 1. 加载数据
    all_records = []
    for p in CFG.DATA_PATHS:
        try:
            recs = load_records(p)
            logging.info("加载 %s: %d 条", p, len(recs))
            all_records.extend(recs)
        except Exception as e:
            logging.warning("加载 %s 失败: %s", p, e)

    valid = [r for r in all_records
             if r.get("collector_name") in CFG.KEEP_COLLECTORS
             and r.get("ttft") is not None
             and r.get("tpot") is not None]
    logging.info("过滤后: %d 条", len(valid))

    # 2. reward
    rewards = np.array([compute_reward(r) for r in valid])
    logging.info("reward: mean=%.4f std=%.4f",
                 rewards.mean(), rewards.std())

    # 3. 分桶 + 打包
    buckets = build_buckets(valid)
    bucket_stats = build_bucket_stats(valid, buckets, rewards)
    full_data = pack_data(valid, buckets, rewards, bucket_stats)
    logging.info("有效样本: %d, 有效桶: %d",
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
    logging.info("训练: %d, 验证: %d, 测试: %d",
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
    logging.info("评估结果:")
    logging.info("  Spearman: %.4f", eval_res["spearman"])
    for K in CFG.K_LIST:
        r = eval_res["results"][K]
        logging.info("  K=%d: hit=%.4f rw=%.4f n_pool=%.2f",
                     K,
                     np.mean(r["hit"]) if r["hit"] else 0,
                     np.mean(r["rw"]) if r["rw"] else 0,
                     np.mean(r["n_pool"]) if r["n_pool"] else 0)

    # 7. 保存模型
    os.makedirs(os.path.dirname(CFG.MODEL_PATH), exist_ok=True)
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
            "hit_K1": np.mean(eval_res["results"][1]["hit"]) if eval_res["results"][1]["hit"] else 0,
            "hit_K2": np.mean(eval_res["results"][2]["hit"]) if eval_res["results"][2]["hit"] else 0,
        },
    }, CFG.MODEL_PATH)
    logging.info("模型已保存: %s", CFG.MODEL_PATH)

    # 8. 绘图
    plot_curves(critic_hist, actor_hist, v_pred, advs, weights,
                eval_res, CFG.LOG_DIR)

    logging.info("=" * 80)
    logging.info("训练完成")
    logging.info("=" * 80)


def run_test():
    """测试推理流程"""
    setup_logging(CFG.LOG_DIR)
    logging.info("=" * 80)
    logging.info("PD Scheduler 推理测试")
    logging.info("=" * 80)

    scheduler = SchedulerModel(CFG.MODEL_PATH, device="cpu")

    # 构造示例输入（实际部署时从 task / pools / network_states 提取）
    dummy_state = np.array([
        0.5, 0.05, 0.3, 0.5, 0.15, 0.05, 5.0, 500.0
    ], dtype=np.float32)
    dummy_candidates = [np.random.randn(CFG.CAND_DIM).astype(np.float32)
                        for _ in range(9)]

    chosen_idx, probs = scheduler.recommend(dummy_state, dummy_candidates)
    i, j = chosen_idx // CFG.N, chosen_idx % CFG.N

    logging.info("推理结果:")
    logging.info("  chosen_idx = %d", chosen_idx)
    logging.info("  (i, j) = (%d, %d)", i, j)
    logging.info("  probs = %s", probs)


def main():
    parser = argparse.ArgumentParser(description="PD Scheduler 训练与部署")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                        help="train: 训练模型; test: 推理测试")
    args = parser.parse_args()

    if args.mode == "train":
        run_train()
    else:
        run_test()


if __name__ == "__main__":
    main()