"""标准 AWR —— Adam + 偏小 LR + 少 epoch。

配置：
  - 优化器：Adam
  - LR = 1e-4（偏小，但比 1e-5 大）
  - Batch = 512
  - Epochs = 100（更少）
  - β = 1.0

用法：
  python3 awr_balanced.py
"""
import os, glob, pickle, logging
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 配置
# ============================================================================
DATA_PATHS = ["./awr_merge_npso_1000", "./awr"]
KEEP_COLLECTORS = {"random_round_robin", "min_compute_load",
                    "min_network_load", "strongest_compute"}
M = N = 3
MIN_SAMPLES = 10

V_EPOCHS = 50
Q_EPOCHS = 100
LR = 1e-4
L2 = 1e-4
PATIENCE = 30
BATCH = 32
BETA = 1.0
W_CLIP_MIN = 0.1
W_CLIP_MAX = 10.0
K_LIST = [1, 2, 3, 5]
VAL_RATIO = 0.1
TEST_RATIO = 0.1
SEED = 42
OUTPUT_DIR = "logs/awr_balanced"
LOG_EVERY = 5           # 更密，方便看曲线


def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(message)s',
                        handlers=[logging.StreamHandler()])


def get_device():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("设备: %s", dev)
    return dev


# ============================================================================
# 数据加载（同前）
# ============================================================================

def resolve_files(path):
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.pkl")))
    d = os.path.dirname(path) or "."
    b = os.path.basename(path)
    s, e = os.path.splitext(b)
    return sorted(glob.glob(os.path.join(d, s + "_*" + (e or ".pkl"))))


def load_records(path):
    files = resolve_files(path)
    recs = []
    for fp in files:
        with open(fp, "rb") as f:
            recs.extend(pickle.load(f))
    recs.sort(key=lambda x: x.get("timestamp", 0))
    return recs


def get_action_idx(rec):
    a = rec.get("action", {})
    i, j = a.get("i"), a.get("j")
    return None if (i is None or j is None) else i * N + j


def extract_state(rec):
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


def extract_candidate_features(rec, i, j):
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
    term_vec = np.asarray(terms[k], dtype=np.float32)
    p = p_pools[i]; d = d_pools[j]
    p_attrs = np.array([min(max(p.get("compute_load", 0), 0.0), 1.0), p.get("nic_load", 0),
                        p.get("flops", 0) / 200.0, p.get("nic_bandwidth", 0) / 1000.0],
                       dtype=np.float32)
    d_attrs = np.array([min(max(d.get("compute_load", 0), 0.0), 1.0), d.get("nic_load", 0),
                        d.get("mem_bw", 0) / 1000.0, d.get("nic_bandwidth", 0) / 1000.0],
                       dtype=np.float32)
    n_lat, n_bw = 1000.0, 1.0
    pid_p = p.get("pool_id"); pid_d = d.get("pool_id")
    for ns in net:
        if ns.get("prefill_pool_id") == pid_p and ns.get("decode_pool_id") == pid_d:
            lat = ns.get("latency", 1000); bw = ns.get("bandwidth", 1)
            if np.isfinite(lat) and lat < 1e5:
                n_lat = lat / 100.0; n_bw = bw / 1000.0
            break
    return np.concatenate([term_vec, p_attrs, d_attrs,
                           np.array([n_lat, n_bw], dtype=np.float32)])


def reward_soft_slo(rec):
    ttft = rec.get("ttft"); tpot = rec.get("tpot")
    if ttft is None or tpot is None:
        return -1.0
    r_ttft = (1.0 - 0.5 * (ttft / 6.0)) if ttft <= 6.0 else \
             0.5 * max(0, 1 - (ttft - 6.0) / 14.0)
    r_tpot = (1.0 - 0.5 * (tpot / 20.0)) if tpot <= 20.0 else \
             0.5 * max(0, 1 - (tpot - 20.0) / 30.0)
    return r_ttft + r_tpot


def build_buckets(records, num_buckets=4):
    keys = []
    for r in records:
        s = extract_state(r)
        keys.append(None if s is None else (s[0], s[2], s[5], s[6]))
    valid_k = [k for k in keys if k is not None]
    arr = np.array(valid_k)
    edges_list = []
    for i in range(arr.shape[1]):
        edges_list.append(np.unique(np.quantile(arr[:, i],
                              np.linspace(0, 1, num_buckets + 1))))
    buckets = []
    for k in keys:
        if k is None:
            buckets.append(None); continue
        b = []
        for i, e in enumerate(edges_list):
            idx = int(np.searchsorted(e, k[i], side="right")) - 1
            b.append(max(0, min(idx, len(e) - 2)))
        buckets.append(tuple(b))
    return buckets


def build_bucket_stats(records, buckets, rewards):
    bucket_to_idx = defaultdict(list)
    for i, b in enumerate(buckets):
        if b is not None:
            bucket_to_idx[b].append(i)
    stats = {}
    for b, idxs in bucket_to_idx.items():
        if len(idxs) < MIN_SAMPLES:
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


def pack_data(records, buckets, rewards, bucket_stats):
    data = []
    for k, rec in enumerate(records):
        b = buckets[k]
        if b is None or b not in bucket_stats:
            continue
        s = extract_state(rec)
        if s is None: continue
        shape = rec.get("features", {}).get("shape")
        if shape is None: continue
        M_, N_ = shape
        cands, valid_actions = [], []
        for i in range(M_):
            for j in range(N_):
                cf = extract_candidate_features(rec, i, j)
                if cf is not None:
                    cands.append(cf); valid_actions.append(i * N_ + j)
        if not cands: continue
        a = get_action_idx(rec)
        if a is None or a not in valid_actions: continue
        data.append({
            "state": s, "cands": np.stack(cands, axis=0),
            "valid_actions": valid_actions, "chosen": valid_actions.index(a),
            "bucket_key": b, "reward": float(rewards[k]),
        })
    return data


# ============================================================================
# 模型
# ============================================================================

class Critic(nn.Module):
    def __init__(self, state_dim=8, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))
    def forward(self, s):
        return self.net(s).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, state_dim=8, cand_dim=17, hidden=64):
        super().__init__()
        self.state_enc = nn.Sequential(nn.Linear(state_dim, 16), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(16 + cand_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))
    def forward(self, s, c):
        h = self.state_enc(s)
        return self.head(torch.cat([h, c], dim=-1)).squeeze(-1)


# ============================================================================
# Critic
# ============================================================================

def train_critic_mse(train_data, val_data, device):
    states_tr = torch.tensor(np.stack([d["state"] for d in train_data]),
                              dtype=torch.float32, device=device)
    rewards_tr = torch.tensor([d["reward"] for d in train_data],
                                dtype=torch.float32, device=device)
    states_va = torch.tensor(np.stack([d["state"] for d in val_data]),
                              dtype=torch.float32, device=device)
    rewards_va = torch.tensor([d["reward"] for d in val_data],
                                dtype=torch.float32, device=device)

    critic = Critic(state_dim=states_tr.shape[1]).to(device)
    opt = torch.optim.Adam(critic.parameters(), lr=LR, weight_decay=L2)

    hist = {"train": [], "val": []}
    best_val = float("inf"); best_state = None; no_improve = 0

    logging.info("  Critic 训练（Adam, LR=%.0e）:", LR)
    logging.info("  %6s %12s %12s", "epoch", "train", "val")
    for epoch in range(V_EPOCHS):
        critic.train()
        perm = torch.randperm(len(states_tr), device=device)
        ep = 0.0; nb = 0
        for start in range(0, len(states_tr), BATCH):
            idx = perm[start:start + BATCH]
            pred = critic(states_tr[idx])
            loss = ((pred - rewards_tr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ep += loss.item(); nb += 1
        train_loss = ep / max(nb, 1)

        critic.eval()
        with torch.no_grad():
            v = critic(states_va)
            val_loss = ((v - rewards_va) ** 2).mean().item()

        hist["train"].append(train_loss)
        hist["val"].append(val_loss)

        if (epoch + 1) % LOG_EVERY == 0 or epoch < 3 or (epoch + 1) == V_EPOCHS:
            logging.info("  %6d %12.4f %12.4f", epoch + 1, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: vv.clone() for k, vv in critic.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                logging.info("  Early stop at epoch %d", epoch + 1)
                break

    if best_state is not None:
        critic.load_state_dict(best_state)
    return critic, hist


def compute_awr_weights(data, critic, beta, device):
    states = torch.tensor(np.stack([d["state"] for d in data]),
                          dtype=torch.float32, device=device)
    with torch.no_grad():
        v_pred = critic(states).cpu().numpy()
    rewards = np.array([d["reward"] for d in data])
    advs = rewards - v_pred
    advs_norm = (advs - advs.mean()) / (advs.std() + 1e-8)
    w = np.clip(np.exp(advs_norm / beta), W_CLIP_MIN, W_CLIP_MAX).astype(np.float32)
    return w, v_pred, advs


# ============================================================================
# Actor
# ============================================================================

def train_actor_awr(train_data, val_data, weights, device):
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

    model = Actor(state_dim=states.shape[1], cand_dim=cands.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=L2)

    hist = {"train": [], "val": []}
    best_val = float("inf"); best_state = None; no_improve = 0

    logging.info("  Actor 训练（Adam, LR=%.0e）:", LR)
    logging.info("  %6s %12s %12s", "epoch", "train", "val")
    for epoch in range(Q_EPOCHS):
        model.train()
        perm = torch.randperm(len(states), device=device)
        ep = 0.0; nb = 0
        for start in range(0, len(states), BATCH):
            idx = perm[start:start + BATCH]
            S = states_exp[idx].reshape(-1, states_exp.shape[-1])
            C = cands[idx].reshape(-1, cands.shape[-1])
            scores = model(S, C).view(len(idx), K)
            picked = scores.gather(1, chosen[idx].unsqueeze(1)).squeeze(1)
            loss = (w_t[idx] * (picked - rewards[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ep += loss.item(); nb += 1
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

        if (epoch + 1) % LOG_EVERY == 0 or epoch < 3 or (epoch + 1) == Q_EPOCHS:
            logging.info("  %6d %12.4f %12.4f", epoch + 1, train_loss, val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: vv.clone() for k, vv in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                logging.info("  Early stop at epoch %d", epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


# ============================================================================
# 评估
# ============================================================================

def evaluate(actor, test_data, bucket_stats, device):
    actor.eval()
    results = {K: {"hit": [], "rw": [], "n_pool": []} for K in K_LIST}
    spearman_list = []

    for d in test_data:
        b = d["bucket_key"]
        stats = bucket_stats.get(b)
        if stats is None: continue
        va = d["valid_actions"]; K_max = len(va)
        real_r = np.array([stats["action_mean"].get(a, np.nan) for a in va],
                          dtype=np.float32)
        valid_mask = ~np.isnan(real_r)
        if valid_mask.sum() < 2: continue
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

        for K in K_LIST:
            Keff = min(K, K_max)
            top_idx = np.argsort(-scores)[:Keff]
            top_reals = real_r[top_idx]
            valid_top = top_reals[~np.isnan(top_reals)]
            if len(valid_top) == 0: continue
            hit = 1.0 if abs(valid_top.max() - best_r) < 1e-6 else 0.0
            results[K]["hit"].append(hit)
            results[K]["rw"].append(float(np.mean(valid_top)))
            p_pools = set()
            for idx in top_idx:
                p_pools.add(va[idx] // N)
            results[K]["n_pool"].append(len(p_pools))

    return {
        "spearman": float(np.mean(spearman_list)) if spearman_list else 0.0,
        "results": results,
    }


# ============================================================================
# 绘图（log 尺度 + 英文标题）
# ============================================================================

def plot_all(critic_hist, actor_hist, v_pred, advs, weights, eval_res, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Critic（log 尺度，看起来更平滑）
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(critic_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(critic_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch", fontsize=12); ax.set_ylabel("MSE Loss (log scale)", fontsize=12)
    ax.set_title("Critic V(s) Training", fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.savefig(os.path.join(out_dir, "critic_loss.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Actor（log 尺度）
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(actor_hist["train"], label="Train", linewidth=2, color='steelblue')
    ax.plot(actor_hist["val"], label="Val", linewidth=2, color='coral')
    ax.set_xlabel("Epoch", fontsize=12); ax.set_ylabel("Weighted MSE Loss (log scale)", fontsize=12)
    ax.set_title("Actor Q(s,c) Training (AWR, β=1.0)", fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.savefig(os.path.join(out_dir, "actor_loss.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. V(s)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(v_pred, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    ax.set_xlabel("V(s)", fontsize=12); ax.set_ylabel("Count", fontsize=12)
    ax.set_title("V(s) Distribution", fontsize=14)
    ax.axvline(v_pred.mean(), color='red', linestyle='--',
               label=f'mean={v_pred.mean():.3f}')
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "v_dist.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Advantage
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(advs, bins=50, alpha=0.7, edgecolor='black', color='seagreen')
    ax.axvline(0, color='red', linestyle='--', label='A=0')
    ax.set_xlabel("A(s,a) = r - V(s)", fontsize=12); ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Advantage Distribution", fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "adv_dist.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. AWR 权重
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(weights, bins=50, alpha=0.7, edgecolor='black', color='coral')
    ax.set_xlabel("AWR Weight", fontsize=12); ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"AWR Weight Distribution (max={weights.max():.2f})", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(out_dir, "awr_weight_dist.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Top-K
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    Ks = K_LIST
    hits = [np.mean(eval_res["results"][K]["hit"]) for K in Ks]
    rws = [np.mean(eval_res["results"][K]["rw"]) for K in Ks]
    nps = [np.mean(eval_res["results"][K]["n_pool"]) for K in Ks]

    axes[0].bar([str(K) for K in Ks], hits, color='steelblue')
    axes[0].set_xlabel("K", fontsize=12); axes[0].set_ylabel("Hit Rate", fontsize=12)
    axes[0].set_title("Top-K Hit Best", fontsize=14)
    axes[0].set_ylim([0, 1.05]); axes[0].grid(True, alpha=0.3)

    axes[1].bar([str(K) for K in Ks], rws, color='seagreen')
    axes[1].set_xlabel("K", fontsize=12); axes[1].set_ylabel("Real Reward", fontsize=12)
    axes[1].set_title("Top-K Avg Real Reward", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    axes[2].bar([str(K) for K in Ks], nps, color='coral')
    axes[2].set_xlabel("K", fontsize=12); axes[2].set_ylabel("Num Pools", fontsize=12)
    axes[2].set_title("Top-K Pool Diversity", fontsize=14)
    axes[2].grid(True, alpha=0.3)

    fig.savefig(os.path.join(out_dir, "topk_metrics.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    logging.info("曲线已保存到 %s", out_dir)


# ============================================================================
# 主流程
# ============================================================================

def main():
    setup_logging()
    device = get_device()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logging.info("=" * 100)
    logging.info("标准 AWR（Adam, LR=%.0e, %d epochs, β=%.1f）", LR, V_EPOCHS, BETA)
    logging.info("=" * 100)

    all_records = []
    for p in DATA_PATHS:
        try:
            recs = load_records(p)
            logging.info("加载 %s: %d", p, len(recs))
            all_records.extend(recs)
        except Exception as e:
            logging.warning("加载 %s 失败: %s", p, e)

    valid = [r for r in all_records
             if r.get("collector_name") in KEEP_COLLECTORS
             and r.get("ttft") is not None
             and r.get("tpot") is not None]
    logging.info("过滤后: %d", len(valid))

    rewards = np.array([reward_soft_slo(r) for r in valid])
    logging.info("reward: mean=%.4f std=%.4f", rewards.mean(), rewards.std())

    buckets = build_buckets(valid)
    bucket_stats = build_bucket_stats(valid, buckets, rewards)
    full_data = pack_data(valid, buckets, rewards, bucket_stats)
    logging.info("有效样本: %d, 有效桶: %d", len(full_data), len(bucket_stats))

    n = len(full_data)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(n)
    n_test = int(n * TEST_RATIO)
    n_val = int(n * VAL_RATIO)
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]
    train_data = [full_data[i] for i in train_idx]
    val_data = [full_data[i] for i in val_idx]
    test_data = [full_data[i] for i in test_idx]
    logging.info("训练: %d, 验证: %d, 测试: %d",
                 len(train_data), len(val_data), len(test_data))

    logging.info("")
    critic, critic_hist = train_critic_mse(train_data, val_data, device)

    weights, v_pred, advs = compute_awr_weights(train_data, critic, BETA, device)
    logging.info("")
    logging.info("V(s): mean=%.4f std=%.4f", v_pred.mean(), v_pred.std())
    logging.info("A(s,a): mean=%.4f std=%.4f min=%.4f max=%.4f",
                 advs.mean(), advs.std(), advs.min(), advs.max())
    logging.info("w: mean=%.4f std=%.4f min=%.4f max=%.4f",
                 weights.mean(), weights.std(), weights.min(), weights.max())

    logging.info("")
    actor, actor_hist = train_actor_awr(train_data, val_data, weights, device)

    ev = evaluate(actor, test_data, bucket_stats, device)
    logging.info("")
    logging.info("评估:")
    logging.info("  Spearman: %.4f", ev["spearman"])
    for K in K_LIST:
        r = ev["results"][K]
        logging.info("  K=%d: hit=%.4f rw=%.4f n_pool=%.2f",
                     K,
                     np.mean(r["hit"]) if r["hit"] else 0,
                     np.mean(r["rw"]) if r["rw"] else 0,
                     np.mean(r["n_pool"]) if r["n_pool"] else 0)

    logging.info("")
    logging.info("绘图...")
    plot_all(critic_hist, actor_hist, v_pred, advs, weights, ev, OUTPUT_DIR)

    logging.info("")
    logging.info("=" * 100)
    logging.info("完成！曲线: %s", OUTPUT_DIR)
    logging.info("=" * 100)


if __name__ == "__main__":
    main()