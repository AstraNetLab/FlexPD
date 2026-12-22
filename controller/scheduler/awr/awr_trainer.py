"""AWR 离线训练器。

两阶段：
  1. V(s) 回归：用 MSE 训练 Critic，预测单步奖励
  2. AWR 策略学习：加权交叉熵，权重 = exp(advantage / beta)
"""
import logging
from typing import List, Dict

import numpy as np
import torch
import torch.nn as nn

from .config import AWRConfig
from .model import ContextualScorer, Critic


class AWRTrainer:
    def __init__(self, config: AWRConfig, device: torch.device):
        self.config = config
        self.device = device

        self.actor = ContextualScorer(
            global_dim=config.global_dim,
            term_dim=config.term_dim,
            ctx_dim=config.ctx_dim,
            hidden=config.hidden_dim,
        ).to(device)

        self.critic = Critic(
            global_dim=config.global_dim,
            hidden=config.hidden_dim,
        ).to(device)

        self.opt_actor = torch.optim.Adam(
            self.actor.parameters(), lr=config.learning_rate
        )
        self.opt_critic = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_learning_rate
        )

        self.history = {
            "v_loss": [],
            "pi_loss": [],
            "weight_mean": [],
            "weight_max": [],
            "weight_min": [],
        }

    # ==================== 数据整理 ====================
    def prepare_tensors(self, records: List[Dict]):
        """从记录列表构建张量。

        - 过滤掉没有 reward 的记录
        - 按 K_max 做 padding
        """
        valid = [r for r in records if r.get("reward") is not None]
        if not valid:
            return None

        N = len(valid)
        K_max = max(len(r["features"]["terms"]) for r in valid)

        g = np.zeros((N, self.config.global_dim), dtype=np.float32)
        p = np.zeros((N, K_max, self.config.term_dim), dtype=np.float32)
        m = np.zeros((N, K_max), dtype=bool)
        a = np.zeros(N, dtype=np.int64)
        r = np.zeros(N, dtype=np.float32)

        for bi, rec in enumerate(valid):
            shape = rec["features"]["shape"]
            M, Nn = shape
            g[bi] = rec["features"]["global_state"]
            K = len(rec["features"]["terms"])
            p[bi, :K] = rec["features"]["terms"]
            m[bi, :K] = rec["features"]["mask"]
            a[bi] = rec["action"]["i"] * Nn + rec["action"]["j"]
            r[bi] = rec["reward"]

        return {
            "g": torch.tensor(g, device=self.device),
            "p": torch.tensor(p, device=self.device),
            "m": torch.tensor(m, device=self.device),
            "a": torch.tensor(a, device=self.device),
            "r": torch.tensor(r, device=self.device),
            "N": N,
        }

    def _iterate_batches(self, data: Dict, batch_size: int):
        N = data["N"]
        perm = torch.randperm(N, device=self.device)
        for start in range(0, N, batch_size):
            idx = perm[start:start + batch_size]
            yield {
                "g": data["g"][idx],
                "p": data["p"][idx],
                "m": data["m"][idx],
                "a": data["a"][idx],
                "r": data["r"][idx],
            }

    # ==================== 阶段 1：V(s) ====================
    def train_v(self, data: Dict):
        logging.info(f"[AWR] Stage 1: train V(s) for {self.config.v_epochs} epochs")
        for epoch in range(self.config.v_epochs):
            losses = []
            for batch in self._iterate_batches(data, self.config.batch_size):
                g = batch["g"]
                r = batch["r"]
                v_pred = self.critic(g)
                loss = ((v_pred - r) ** 2).mean()

                self.opt_critic.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )
                self.opt_critic.step()
                losses.append(loss.item())

            mean_loss = float(np.mean(losses))
            self.history["v_loss"].append(mean_loss)
            if (epoch + 1) % max(1, self.config.v_epochs // 10) == 0:
                logging.info(f"[AWR] V epoch {epoch + 1}: loss={mean_loss:.6f}")

    # ==================== 阶段 2：AWR ====================
    def train_actor(self, data: Dict):
        logging.info(
            f"[AWR] Stage 2: AWR policy for {self.config.pi_epochs} epochs, "
            f"beta={self.config.beta}, w_clip={self.config.w_clip}"
        )
        for epoch in range(self.config.pi_epochs):
            losses = []
            w_means, w_maxs, w_mins = [], [], []
            for batch in self._iterate_batches(data, self.config.batch_size):
                g = batch["g"]
                p = batch["p"]
                m = batch["m"]
                a = batch["a"]
                r = batch["r"]

                # 算 advantage 和权重
                with torch.no_grad():
                    v = self.critic(g)
                    adv = r - v
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    weight = torch.exp(adv / self.config.beta)
                    weight = weight.clamp(1.0 / self.config.w_clip, self.config.w_clip)

                # 策略前向
                scores = self.actor(g, p)
                scores = scores.masked_fill(~m, -1e9)
                log_probs = torch.log_softmax(scores, dim=-1)
                log_prob_a = log_probs.gather(1, a.unsqueeze(1)).squeeze(1)

                # 加权交叉熵
                loss = -(weight * log_prob_a).mean()

                self.opt_actor.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.max_grad_norm
                )
                self.opt_actor.step()

                losses.append(loss.item())
                w_means.append(weight.mean().item())
                w_maxs.append(weight.max().item())
                w_mins.append(weight.min().item())

            mean_loss = float(np.mean(losses))
            self.history["pi_loss"].append(mean_loss)
            self.history["weight_mean"].append(float(np.mean(w_means)))
            self.history["weight_max"].append(float(np.mean(w_maxs)))
            self.history["weight_min"].append(float(np.mean(w_mins)))

            if (epoch + 1) % max(1, self.config.pi_epochs // 10) == 0:
                logging.info(
                    f"[AWR] PI epoch {epoch + 1}: loss={mean_loss:.6f} "
                    f"w_mean={np.mean(w_means):.3f} "
                    f"w_max={np.mean(w_maxs):.3f} "
                    f"w_min={np.mean(w_mins):.3f}"
                )

    # ==================== 保存 ====================
    def save(self, path: str):
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)
        logging.info(f"[AWR] Model saved to {path}")