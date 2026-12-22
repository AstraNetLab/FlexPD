"""AWR 离线训练入口。

特点：
  1. 所有配置都用全局变量（不需要命令行参数）。
  2. 支持在离线阶段重新计算 reward，改奖励规则不用重新采集数据。
  3. 自动划分训练集 / 验证集，支持训练中定期验证。
  4. 保存验证损失最低的模型（best checkpoint）。
  5. 绘制训练 + 验证曲线。

【新奖励公式】
  单步奖励 = W_TTFT * r_ttft + W_TPOT * r_tpot + W_TOKEN * r_token
  其中：
    r_ttft   = exp(-ttft / TTFT_SCALE)              软衰减
               - TTFT_PENALTY_COEF * max(0, ttft/TTFT_PENALTY_THRESHOLD - 1)  超标惩罚
    r_tpot   = exp(-tpot / TPOT_SCALE_MS)           软衰减
               - TPOT_PENALTY_COEF * max(0, tpot/TPOT_PENALTY_THRESHOLD - 1)
    r_token  = SLO 达标时 = min(throughput / THROUGHPUT_UPPER_BOUND, 1.0)
               SLO 不达标时 = 0
    throughput = (in_tokens + out_tokens) / E2E_s
    E2E_s = ttft + tpot(ms) * out_tokens / 1000

用法（项目根目录下运行）：
    py -3.12 -m controller.scheduler.awr.offline_train        # Windows
    python3 -m controller.scheduler.awr.offline_train         # Linux
"""
import glob
import logging
import math
import os
import pickle
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# 添加项目根到 path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from controller.scheduler.awr.config import AWRConfig
from controller.scheduler.awr.awr_trainer import AWRTrainer


# ============================================================================
# =========================== 配置区（改这里）================================
# ============================================================================

# ----------------------------------------------------------------------------
# 数据与产物路径
# ----------------------------------------------------------------------------
DATA_PATH = "/workspace/llm-stack/FlexPD/entrypoints/data/merge/collected.pkl"
"""训练数据路径。支持三种形式：
    1. 基础路径：自动展开同目录下 collected_0000.pkl、collected_0001.pkl...
    2. 目录：加载该目录下所有 *.pkl
    3. 具体文件：只训这一个文件
"""

OUTPUT_PATH = "/workspace/llm-stack/FlexPD/checkpoints/awr/model.pt"
"""模型保存路径。训练结束时保存验证损失最低的模型到这个文件。"""

LOG_DIR = "logs/awr"
"""日志与训练曲线图目录。"""

# ----------------------------------------------------------------------------
# 运行设备
# ----------------------------------------------------------------------------
DEVICE = "cuda"
"""训练设备："cpu" 或 "cuda"。"""

# ----------------------------------------------------------------------------
# 训练 / 验证集划分
# ----------------------------------------------------------------------------
VAL_RATIO = 0.1
"""验证集比例。推荐 0.05 ~ 0.2。"""

SPLIT_SEED = 42
"""训练/验证集划分和打乱的随机种子。"""

# ----------------------------------------------------------------------------
# 奖励配置
# ----------------------------------------------------------------------------
RECOMPUTE_REWARD = True
"""是否从 ttft/tpot/tokens 重新计算 reward。
True 表示用下面的 REWARD_* 参数重算，采样数据里的 reward 字段被覆盖。
"""

# ---- SLO 阈值 ----
TTFT_SLO = 6.0
"""TTFT SLO 阈值（秒）。仅用于判断 SLO 是否达标（决定 r_token 是否生效）。"""

TPOT_SLO_MS = 20.0
"""TPOT SLO 阈值（毫秒）。"""

# ---- TTFT 软衰减 ----
TTFT_SCALE = 4.0
"""TTFT 软衰减尺度（秒）。r_ttft = exp(-ttft / TTFT_SCALE)。
越大越宽容（同样的延迟得到更高奖励），越小越严格。
推荐 3.0 ~ 6.0。
"""

TTFT_PENALTY_THRESHOLD = 6.0
"""TTFT 超标惩罚起始点（秒）。超过此值开始扣分。"""

TTFT_PENALTY_COEF = 0.3
"""TTFT 超标惩罚系数。惩罚 = COEF * (ttft / THRESHOLD - 1)。"""

# ---- TPOT 软衰减 ----
TPOT_SCALE_MS = 15.0
"""TPOT 软衰减尺度（毫秒）。r_tpot = exp(-tpot / TPOT_SCALE_MS)。
推荐 10.0 ~ 20.0。
"""

TPOT_PENALTY_THRESHOLD = 20.0
"""TPOT 超标惩罚起始点（毫秒）。"""

TPOT_PENALTY_COEF = 0.2
"""TPOT 超标惩罚系数。"""

# ---- 等效吞吐 ----
THROUGHPUT_UPPER_BOUND = 35.0
"""单请求等效吞吐归一化上界（tokens/s）。

throughput = (in + out) / E2E_s
E2E_s     = ttft + tpot(ms) * out_tokens / 1000

r_token = min(throughput / THROUGHPUT_UPPER_BOUND, 1.0)

【重要】这个值需要根据你的数据分布来定。
建议先跑 analyze_data.py，看 throughput 分布的 P90 值，
把 P90 设置为 THROUGHPUT_UPPER_BOUND。
"""

# ---- 权重 ----
W_TTFT = 0.3
"""TTFT 项权重。推荐 0.2 ~ 0.4。"""

W_TPOT = 0.2
"""TPOT 项权重。推荐 0.1 ~ 0.3。
因为 r_tpot 通过率通常很高（>90%），权重不宜太大。
"""

W_TOKEN = 0.5
"""Token 等效吞吐项权重。推荐 0.4 ~ 0.6。
这一项承载"吞吐"目标，权重较大。
"""

FAILURE_REWARD = -0.5
"""请求失败（ttft/tpot 为 None）时的奖励。
给一个负值让模型学到"避免失败"。
"""

# ----------------------------------------------------------------------------
# AWR 核心超参数
# ----------------------------------------------------------------------------
BETA = 1.0
"""优势加权的温度系数 β。常用 0.5 ~ 1.5。"""

W_CLIP = 50.0
"""权重截断范围 [1/W_CLIP, W_CLIP]。"""

V_EPOCHS = 150
"""V(s) 训练轮数。"""

PI_EPOCHS = 1000
"""AWR 训练轮数。AWR 是监督学习，1000 epoch 通常足够。
如果 loss 曲线还在明显下降，可以调到 2000。
"""

BATCH_SIZE = 512
"""mini-batch 大小。"""

LEARNING_RATE = 1e-4
"""Actor 学习率。"""

CRITIC_LEARNING_RATE = 1e-3
"""Critic 学习率。通常比 Actor 大 5~10 倍。"""

MAX_GRAD_NORM = 0.5
"""梯度裁剪阈值。"""

# ----------------------------------------------------------------------------
# 验证与保存
# ----------------------------------------------------------------------------
EVAL_EVERY = 20
"""每多少个 epoch 在验证集上评估一次。"""

LOG_EVERY = 10
"""每多少个 epoch 打印一次训练日志。"""

SAVE_BEST = True
"""是否保存验证损失最低的模型。"""

# ----------------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------------
ENABLE_PLOTS = True
"""是否绘制训练曲线。需要 matplotlib。
安装：pip install matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple
"""

# ============================================================================
# ========================= 配置区结束 ========================================
# ============================================================================


# ============================================================================
# 日志
# ============================================================================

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


# ============================================================================
# 数据加载与处理
# ============================================================================

def _resolve_data_files(path: str) -> List[str]:
    """把 DATA_PATH 解析成一个或多个分片文件路径（按编号排序）。"""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.pkl"))
        return sorted(files)
    dir_name = os.path.dirname(path) or "."
    base_name = os.path.basename(path)
    stem, ext = os.path.splitext(base_name)
    ext = ext or ".pkl"
    return sorted(glob.glob(os.path.join(dir_name, stem + "_*" + ext)))


# ----------------------------------------------------------------------------
# 新奖励函数
# ----------------------------------------------------------------------------

def _compute_r_ttft(ttft: float) -> float:
    """TTFT 软衰减 + 超标惩罚。"""
    r = math.exp(-ttft / TTFT_SCALE)
    if ttft > TTFT_PENALTY_THRESHOLD:
        r -= TTFT_PENALTY_COEF * (ttft / TTFT_PENALTY_THRESHOLD - 1.0)
    return max(r, 0.0)


def _compute_r_tpot(tpot: float) -> float:
    """TPOT 软衰减 + 超标惩罚。"""
    r = math.exp(-tpot / TPOT_SCALE_MS)
    if tpot > TPOT_PENALTY_THRESHOLD:
        r -= TPOT_PENALTY_COEF * (tpot / TPOT_PENALTY_THRESHOLD - 1.0)
    return max(r, 0.0)


def _compute_r_token(
    ttft: float,
    tpot: float,
    in_tok: int,
    out_tok: int,
) -> float:
    """等效吞吐项：SLO 达标时按吞吐归一化，否则为 0。"""
    if ttft > TTFT_SLO or tpot > TPOT_SLO_MS:
        return 0.0
    tokens = float(in_tok + out_tok)
    e2e_s = ttft + tpot * float(out_tok) / 1000.0
    throughput = tokens / max(e2e_s, 1e-3)
    return min(throughput / max(THROUGHPUT_UPPER_BOUND, 1e-6), 1.0)


def _compute_reward(
    ttft: Optional[float],
    tpot: Optional[float],
    input_tokens: int,
    output_tokens: int,
) -> Tuple[float, Dict[str, float]]:
    """根据 ttft/tpot/tokens 和当前配置计算奖励。

    新公式：
      r_ttft  = exp(-ttft / TTFT_SCALE) - TTFT_PENALTY_COEF * max(0, ttft/THR - 1)
      r_tpot  = exp(-tpot / TPOT_SCALE_MS) - TPOT_PENALTY_COEF * max(0, tpot/THR - 1)
      r_token = SLO 达标时 min(throughput / UPPER, 1.0) 否则 0
      reward  = W_TTFT * r_ttft + W_TPOT * r_tpot + W_TOKEN * r_token

    Returns:
        (reward, info)
    """
    if ttft is None or tpot is None:
        return float(FAILURE_REWARD), {
            "r_ttft": 0.0, "r_tpot": 0.0, "r_token": 0.0,
        }

    r_ttft = _compute_r_ttft(ttft)
    r_tpot = _compute_r_tpot(tpot)
    r_token = _compute_r_token(ttft, tpot, input_tokens, output_tokens)

    reward = W_TTFT * r_ttft + W_TPOT * r_tpot + W_TOKEN * r_token
    return float(reward), {
        "r_ttft": r_ttft,
        "r_tpot": r_tpot,
        "r_token": r_token,
    }


def _recompute_rewards(records: List[Dict]) -> int:
    """对所有记录重新计算 reward，原地修改。"""
    count = 0
    for r in records:
        ttft = r.get("ttft")
        tpot = r.get("tpot")
        in_tok = r.get("input_tokens", 0) or 0
        out_tok = r.get("output_tokens", 0) or 0

        new_reward, new_info = _compute_reward(ttft, tpot, in_tok, out_tok)
        r["reward"] = new_reward
        r["reward_info"] = new_info
        count += 1
    return count


def load_data(path: str) -> List[Dict]:
    """加载数据，可选重新计算 reward。"""
    files = _resolve_data_files(path)
    if not files:
        raise FileNotFoundError(
            "No data file found for DATA_PATH {!r}".format(path)
        )

    records = []
    for fp in files:
        logging.info("Loading shard: %s", fp)
        with open(fp, "rb") as f:
            shard = pickle.load(f)
        records.extend(shard)
    logging.info("Loaded %d shards, %d records in total", len(files), len(records))

    # 过滤：只要有 ttft 就认为有效（重新算 reward 时用得到）
    valid = [r for r in records
             if r.get("reward") is not None or r.get("ttft") is not None]
    logging.info("Valid records: %d", len(valid))

    # 重新计算 reward
    if RECOMPUTE_REWARD:
        n_modified = _recompute_rewards(valid)
        logging.info("Recomputed reward for %d records using new formula", n_modified)

    # 奖励统计
    rewards = [r["reward"] for r in valid]
    logging.info(
        "Reward stats: mean=%.4f std=%.4f min=%.4f max=%.4f",
        float(np.mean(rewards)), float(np.std(rewards)),
        float(np.min(rewards)), float(np.max(rewards))
    )

    # 分量统计
    r_ttfts = [r["reward_info"]["r_ttft"] for r in valid
               if r.get("reward_info")]
    r_tpots = [r["reward_info"]["r_tpot"] for r in valid
               if r.get("reward_info")]
    r_tokens = [r["reward_info"]["r_token"] for r in valid
                if r.get("reward_info")]
    if r_ttfts:
        logging.info("  r_ttft: mean=%.4f std=%.4f",
                     float(np.mean(r_ttfts)), float(np.std(r_ttfts)))
    if r_tpots:
        logging.info("  r_tpot: mean=%.4f std=%.4f",
                     float(np.mean(r_tpots)), float(np.std(r_tpots)))
    if r_tokens:
        logging.info("  r_token: mean=%.4f std=%.4f nonzero_rate=%.1f%%",
                     float(np.mean(r_tokens)), float(np.std(r_tokens)),
                     float(np.mean([1 if x > 0 else 0 for x in r_tokens])) * 100)

    # TTFT / TPOT 分布
    ttfts = [r.get("ttft") for r in valid if r.get("ttft") is not None]
    tpots = [r.get("tpot") for r in valid if r.get("tpot") is not None]
    if ttfts:
        logging.info(
            "TTFT: mean=%.4fs p50=%.4fs p90=%.4fs",
            float(np.mean(ttfts)),
            float(np.percentile(ttfts, 50)),
            float(np.percentile(ttfts, 90))
        )
    if tpots:
        logging.info(
            "TPOT: mean=%.2fms p50=%.2fms p90=%.2fms",
            float(np.mean(tpots)),
            float(np.percentile(tpots, 50)),
            float(np.percentile(tpots, 90))
        )

    # SLO 达标率
    if ttfts and tpots:
        n = min(len(ttfts), len(tpots))
        slo_ttft = sum(1 for t in ttfts[:n] if t <= TTFT_SLO) / n
        slo_tpot = sum(1 for t in tpots[:n] if t <= TPOT_SLO_MS) / n
        slo_both = sum(
            1 for i in range(n)
            if ttfts[i] <= TTFT_SLO and tpots[i] <= TPOT_SLO_MS
        ) / n
        logging.info("SLO pass rate (TTFT): %.1f%%", slo_ttft * 100)
        logging.info("SLO pass rate (TPOT): %.1f%%", slo_tpot * 100)
        logging.info("SLO pass rate (both): %.1f%%", slo_both * 100)

    # 采集器分布
    c = Counter(r.get("collector_name", "unknown") for r in valid)
    logging.info("Collector breakdown: %s", dict(c))

    return valid


def split_train_val(
    records: List[Dict],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    """打乱后按比例划分训练集和验证集。"""
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    n_val = int(len(shuffled) * val_ratio)
    n_val = max(1, min(n_val, len(shuffled) - 1))

    val_records = shuffled[:n_val]
    train_records = shuffled[n_val:]
    return train_records, val_records


# ============================================================================
# 训练循环
# ============================================================================

def _iterate_batches(data: Dict, batch_size: int, device: torch.device):
    """打乱数据并按 batch_size 遍历。"""
    N = data["N"]
    perm = torch.randperm(N, device=device)
    for start in range(0, N, batch_size):
        idx = perm[start:start + batch_size]
        if len(idx) < 2:
            continue
        yield {
            "g": data["g"][idx],
            "p": data["p"][idx],
            "m": data["m"][idx],
            "a": data["a"][idx],
            "r": data["r"][idx],
        }


def train_v(
    trainer: AWRTrainer,
    train_data: Dict,
    v_epochs: int,
    batch_size: int,
    log_every: int,
):
    """训练 V(s) 网络。"""
    logging.info("Stage 1: train V(s) for %d epochs", v_epochs)
    device = trainer.device

    for epoch in range(v_epochs):
        losses = []
        for batch in _iterate_batches(train_data, batch_size, device):
            g = batch["g"]
            r = batch["r"]

            v_pred = trainer.critic(g)
            loss = ((v_pred - r) ** 2).mean()

            trainer.opt_critic.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainer.critic.parameters(), MAX_GRAD_NORM)
            trainer.opt_critic.step()

            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        trainer.history["v_loss"].append(mean_loss)

        if (epoch + 1) % log_every == 0 or epoch == 0:
            logging.info("  V epoch %d/%d: loss=%.6f",
                         epoch + 1, v_epochs, mean_loss)


def evaluate_loss(
    trainer: AWRTrainer,
    val_data: Dict,
    batch_size: int,
) -> float:
    """在验证集上计算加权 CE 损失。"""
    device = trainer.device
    was_training = trainer.actor.training
    trainer.actor.eval()
    trainer.critic.eval()

    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        for batch in _iterate_batches(val_data, batch_size, device):
            g = batch["g"]
            p = batch["p"]
            m = batch["m"]
            a = batch["a"]
            r = batch["r"]

            v = trainer.critic(g)
            adv = r - v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            weight = torch.exp(adv / trainer.config.beta)
            weight = weight.clamp(1.0 / trainer.config.w_clip,
                                  trainer.config.w_clip)

            scores = trainer.actor(g, p)
            scores = scores.masked_fill(~m, -1e9)
            log_probs = torch.log_softmax(scores, dim=-1)
            log_prob_a = log_probs.gather(1, a.unsqueeze(1)).squeeze(1)
            loss = -(weight * log_prob_a).mean()

            total_loss += loss.item() * g.size(0)
            total_n += g.size(0)

    if was_training:
        trainer.actor.train()
        trainer.critic.train()

    return total_loss / max(total_n, 1)


def evaluate_match_rate(
    trainer: AWRTrainer,
    val_data: Dict,
    batch_size: int,
) -> float:
    """验证集上 argmax 预测与存储动作的匹配率。"""
    device = trainer.device
    was_training = trainer.actor.training
    trainer.actor.eval()

    total_match = 0
    total_n = 0

    with torch.no_grad():
        for batch in _iterate_batches(val_data, batch_size, device):
            g = batch["g"]
            p = batch["p"]
            m = batch["m"]
            a = batch["a"]

            scores = trainer.actor(g, p)
            scores = scores.masked_fill(~m, -1e9)
            pred = torch.argmax(scores, dim=-1)

            total_match += (pred == a).sum().item()
            total_n += g.size(0)

    if was_training:
        trainer.actor.train()

    return total_match / max(total_n, 1)


def train_actor(
    trainer: AWRTrainer,
    train_data: Dict,
    val_data: Dict,
    pi_epochs: int,
    batch_size: int,
    log_every: int,
    eval_every: int,
    save_best: bool,
    output_path: str,
):
    """训练 Actor，定期验证，可选保存最佳模型。"""
    logging.info(
        "Stage 2: AWR policy for %d epochs, beta=%.3f, w_clip=%.1f",
        pi_epochs, trainer.config.beta, trainer.config.w_clip
    )
    device = trainer.device

    best_val_loss = float("inf")
    best_epoch = -1
    final_val_loss = None
    final_match_rate = None

    for epoch in range(pi_epochs):
        losses = []
        w_means, w_maxs, w_mins = [], [], []

        for batch in _iterate_batches(train_data, batch_size, device):
            g = batch["g"]
            p = batch["p"]
            m = batch["m"]
            a = batch["a"]
            r = batch["r"]

            with torch.no_grad():
                v = trainer.critic(g)
                adv = r - v
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                weight = torch.exp(adv / trainer.config.beta)
                weight = weight.clamp(
                    1.0 / trainer.config.w_clip, trainer.config.w_clip
                )

            scores = trainer.actor(g, p)
            scores = scores.masked_fill(~m, -1e9)
            log_probs = torch.log_softmax(scores, dim=-1)
            log_prob_a = log_probs.gather(1, a.unsqueeze(1)).squeeze(1)
            loss = -(weight * log_prob_a).mean()

            trainer.opt_actor.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainer.actor.parameters(), MAX_GRAD_NORM)
            trainer.opt_actor.step()

            losses.append(loss.item())
            w_means.append(weight.mean().item())
            w_maxs.append(weight.max().item())
            w_mins.append(weight.min().item())

        mean_loss = float(np.mean(losses))
        trainer.history["pi_loss"].append(mean_loss)
        trainer.history["weight_mean"].append(float(np.mean(w_means)))
        trainer.history["weight_max"].append(float(np.mean(w_maxs)))
        trainer.history["weight_min"].append(float(np.mean(w_mins)))

        # 验证
        if (epoch + 1) % eval_every == 0 or epoch == pi_epochs - 1:
            val_loss = evaluate_loss(trainer, val_data, batch_size)
            match_rate = evaluate_match_rate(trainer, val_data, batch_size)
            trainer.history.setdefault("val_loss", []).append(val_loss)
            trainer.history.setdefault("match_rate", []).append(match_rate)
            final_val_loss = val_loss
            final_match_rate = match_rate

            logging.info(
                "  PI epoch %d/%d: train_loss=%.4f val_loss=%.4f "
                "match_rate=%.3f w_mean=%.3f w_max=%.2f w_min=%.4f",
                epoch + 1, pi_epochs, mean_loss, val_loss,
                match_rate, np.mean(w_means),
                np.mean(w_maxs), np.mean(w_mins)
            )

            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                trainer.save(output_path)
                logging.info(
                    "    -> New best val_loss=%.4f at epoch %d, saved",
                    val_loss, best_epoch
                )
        else:
            if (epoch + 1) % log_every == 0 or epoch == 0:
                logging.info(
                    "  PI epoch %d/%d: train_loss=%.4f "
                    "w_mean=%.3f w_max=%.2f w_min=%.4f",
                    epoch + 1, pi_epochs, mean_loss,
                    np.mean(w_means), np.mean(w_maxs), np.mean(w_mins)
                )

    if not save_best:
        trainer.save(output_path)
        logging.info("Saved final model to %s", output_path)
    elif best_epoch < 0:
        trainer.save(output_path)
        logging.info("Saved model to %s (fallback)", output_path)
    else:
        logging.info(
            "Best model at epoch %d with val_loss=%.4f",
            best_epoch, best_val_loss
        )

    return {
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
        "best_epoch": best_epoch if best_epoch >= 0 else None,
        "final_val_loss": final_val_loss,
        "final_match_rate": final_match_rate,
    }


# ============================================================================
# 绘图
# ============================================================================

def _draw_curves(history: Dict, log_dir: str):
    """绘制训练曲线。缺少 matplotlib 时打印提示并返回。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning(
            "matplotlib not installed, skipping plots. "
            "Install: pip install matplotlib"
        )
        return

    os.makedirs(log_dir, exist_ok=True)

    # V loss
    if history.get("v_loss"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["v_loss"], linewidth=2, color='blue')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("V(s) Training Loss")
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(log_dir, "v_loss.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info("Saved v_loss.png")

    # PI loss + val loss
    if history.get("pi_loss"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["pi_loss"], linewidth=2, color='blue', label='Train')
        if history.get("val_loss"):
            x_val = [(i + 1) * EVAL_EVERY
                     for i in range(len(history["val_loss"]))]
            if x_val and x_val[-1] > len(history["pi_loss"]):
                x_val[-1] = len(history["pi_loss"])
            ax.plot(x_val, history["val_loss"], linewidth=2,
                    color='red', marker='o', label='Validation')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted CE Loss")
        ax.set_title("AWR Policy Loss (Train vs Validation)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(os.path.join(log_dir, "pi_loss.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info("Saved pi_loss.png")

    # Match rate
    if history.get("match_rate"):
        fig, ax = plt.subplots(figsize=(10, 6))
        x = [(i + 1) * EVAL_EVERY
             for i in range(len(history["match_rate"]))]
        if x and x[-1] > len(history["pi_loss"]):
            x[-1] = len(history["pi_loss"])
        ax.plot(x, history["match_rate"], linewidth=2,
                color='purple', marker='o')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Match Rate")
        ax.set_title("Validation Match Rate (argmax vs stored action)")
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        fig.savefig(os.path.join(log_dir, "match_rate.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info("Saved match_rate.png")

    # Weight stats
    if history.get("weight_mean"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["weight_mean"], linewidth=2,
                color='green', label='Mean')
        ax.plot(history["weight_max"], linewidth=2,
                color='red', label='Max')
        ax.plot(history["weight_min"], linewidth=2,
                color='blue', label='Min')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weight")
        ax.set_title("AWR Weight Statistics")
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(os.path.join(log_dir, "weight_stats.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info("Saved weight_stats.png")


# ============================================================================
# 主函数
# ============================================================================

def main():
    setup_logging(LOG_DIR)
    random.seed(SPLIT_SEED)
    np.random.seed(SPLIT_SEED)
    torch.manual_seed(SPLIT_SEED)

    logging.info("=" * 60)
    logging.info("AWR offline training (NEW reward formula)")
    logging.info("  DATA_PATH    = %s", DATA_PATH)
    logging.info("  OUTPUT       = %s", OUTPUT_PATH)
    logging.info("  DEVICE       = %s", DEVICE)
    logging.info("  VAL_RATIO    = %.3f  SPLIT_SEED = %d",
                 VAL_RATIO, SPLIT_SEED)
    logging.info("  RECOMPUTE_REWARD = %s", RECOMPUTE_REWARD)
    logging.info("  -- Reward config --")
    logging.info("  SLO: TTFT<=%.2fs TPOT<=%.1fms",
                 TTFT_SLO, TPOT_SLO_MS)
    logging.info("  TTFT: scale=%.2f penalty_thr=%.2f coef=%.2f",
                 TTFT_SCALE, TTFT_PENALTY_THRESHOLD, TTFT_PENALTY_COEF)
    logging.info("  TPOT: scale=%.2fms penalty_thr=%.2f coef=%.2f",
                 TPOT_SCALE_MS, TPOT_PENALTY_THRESHOLD, TPOT_PENALTY_COEF)
    logging.info("  THROUGHPUT_UPPER_BOUND=%.2f tokens/s",
                 THROUGHPUT_UPPER_BOUND)
    logging.info("  Weights: W_TTFT=%.2f W_TPOT=%.2f W_TOKEN=%.2f",
                 W_TTFT, W_TPOT, W_TOKEN)
    logging.info("  FAILURE_REWARD=%.2f", FAILURE_REWARD)
    logging.info("  -- AWR config --")
    logging.info("  beta=%.3f w_clip=%.1f v_epochs=%d pi_epochs=%d",
                 BETA, W_CLIP, V_EPOCHS, PI_EPOCHS)
    logging.info("  batch_size=%d lr=%g critic_lr=%g",
                 BATCH_SIZE, LEARNING_RATE, CRITIC_LEARNING_RATE)
    logging.info("  EVAL_EVERY=%d SAVE_BEST=%s", EVAL_EVERY, SAVE_BEST)
    logging.info("=" * 60)

    # ---- 构建 config ----
    config = AWRConfig(
        mode="inference",
        device=DEVICE,
        beta=BETA,
        w_clip=W_CLIP,
        v_epochs=V_EPOCHS,
        pi_epochs=PI_EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        critic_learning_rate=CRITIC_LEARNING_RATE,
    )

    device = torch.device(config.device)
    trainer = AWRTrainer(config, device)

    # ---- 加载数据 ----
    records = load_data(DATA_PATH)
    if not records:
        logging.error("No valid records, exiting")
        return

    # ---- 划分训练 / 验证集 ----
    train_records, val_records = split_train_val(records, VAL_RATIO, SPLIT_SEED)
    logging.info(
        "Train/Val split: train=%d val=%d",
        len(train_records), len(val_records)
    )

    train_data = trainer.prepare_tensors(train_records)
    val_data = trainer.prepare_tensors(val_records)
    if train_data is None or val_data is None:
        logging.error("Failed to prepare tensors")
        return

    logging.info("Train dataset: N=%d", train_data["N"])
    logging.info("Val dataset:   N=%d", val_data["N"])

    # ---- 阶段 1: V(s) ----
    train_v(trainer, train_data, V_EPOCHS, BATCH_SIZE, LOG_EVERY)

    # ---- 阶段 2: AWR ----
    result = train_actor(
        trainer=trainer,
        train_data=train_data,
        val_data=val_data,
        pi_epochs=PI_EPOCHS,
        batch_size=BATCH_SIZE,
        log_every=LOG_EVERY,
        eval_every=EVAL_EVERY,
        save_best=SAVE_BEST,
        output_path=OUTPUT_PATH,
    )

    # ---- 总结 ----
    logging.info("=" * 60)
    logging.info("Training summary")
    if result["best_val_loss"] is not None:
        logging.info("  Best val_loss:  %.4f at epoch %d",
                     result["best_val_loss"], result["best_epoch"])
    if result["final_val_loss"] is not None:
        logging.info("  Final val_loss: %.4f", result["final_val_loss"])
    if result["final_match_rate"] is not None:
        logging.info("  Final match rate: %.3f", result["final_match_rate"])
    logging.info("  Model saved to: %s", OUTPUT_PATH)
    logging.info("=" * 60)

    # ---- 绘图 ----
    if ENABLE_PLOTS:
        try:
            _draw_curves(trainer.history, LOG_DIR)
            logging.info("Training curves saved to %s", LOG_DIR)
        except Exception as e:
            logging.exception("Plot failed: %s", e)
    else:
        logging.info("Plots disabled (ENABLE_PLOTS=False)")

    logging.info("Training done.")


if __name__ == "__main__":
    main()