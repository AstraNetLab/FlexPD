"""PPO 训练器。

================================================================================
本次修改说明（供审阅）
================================================================================
【已修改】
  - update() 开头显式调用 self.actor.train() 和 self.critic.train()

【修改理由】
  原代码在 algorithm.select() 中调用了 infer_actor.eval()，
  但没有在 update() 前把模型切回 train 模式。
  当前模型没有 Dropout / BatchNorm，行为上 eval 和 train 相同，
  不影响训练正确性，但为了规范性、以及未来可能的模型扩展，
  显式切换 train/eval 是标准做法。

【未修改】
  - GAE 计算逻辑保持不变。虽然外部 AI 质疑"独立决策不该用 GAE"，
    但本任务是标准 MDP（一步选择会改变池子负载，影响后续状态），
    GAE 是适用的。只是把 gamma 从 0.99 降到 0.95（见 config.py），
    以减轻远距离噪声。
================================================================================
"""
from typing import List, Dict
import numpy as np
import torch
import torch.nn as nn

from .buffer import Transition
from .config import PPOConfig


class PPOTrainer:
    def __init__(self, actor, critic, optimizer, config: PPOConfig):
        self.actor = actor
        self.critic = critic
        self.optimizer = optimizer
        self.config = config
        self.device = next(actor.parameters()).device

    def _compute_gae(self, transitions: List[Transition]):
        """计算 GAE 优势和回报。

        本任务是标准 MDP：选完 (prefill, decode) 后池子负载会变化，
        影响下一个请求的状态。所以 GAE 是适用的。
        用 gamma=0.95 限制远距离影响（见 config.py 修改说明）。
        """
        rewards = [t.reward for t in transitions]
        values = [t.value for t in transitions] + [0.0]
        gamma = self.config.gamma
        lam = self.config.gae_lambda

        advantages = [0.0] * len(transitions)
        gae = 0.0
        for t in reversed(range(len(transitions))):
            delta = rewards[t] + gamma * values[t + 1] - values[t]
            gae = delta + gamma * lam * gae
            advantages[t] = gae
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def _pad_batch(self, transitions: List[Transition], indices):
        K_max = max(len(transitions[i].terms) for i in indices)
        B = len(indices)
        g = np.zeros((B, self.config.global_dim), dtype=np.float32)
        p = np.zeros((B, K_max, self.config.term_dim), dtype=np.float32)
        m = np.zeros((B, K_max), dtype=bool)
        a = np.zeros(B, dtype=np.int64)

        for bi, idx in enumerate(indices):
            t = transitions[idx]
            K = len(t.terms)
            g[bi] = t.global_state
            p[bi, :K] = t.terms
            m[bi, :K] = t.mask
            a[bi] = t.action_idx

        return (
            torch.tensor(g, device=self.device),
            torch.tensor(p, device=self.device),
            torch.tensor(m, device=self.device),
            torch.tensor(a, device=self.device),
        )

    def update(self, transitions: List[Transition]) -> Dict[str, float]:
        # [本次修改] 显式切回训练模式
        # 理由：algorithm.select() 里调用了 eval()，这里必须切回 train()。
        # 虽然当前模型无 Dropout / BatchNorm，但对未来扩展更安全。
        self.actor.train()
        self.critic.train()

        N = len(transitions)
        if N < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = self._compute_gae(transitions)
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=self.device)
        old_lp_t = torch.tensor(
            [t.log_prob for t in transitions], dtype=torch.float32, device=self.device
        )
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        num_updates = 0

        for _ in range(self.config.num_epochs):
            perm = np.random.permutation(N)
            for start in range(0, N, self.config.batch_size):
                batch_idx = perm[start:start + self.config.batch_size]
                if len(batch_idx) < 2:
                    continue

                g_b, p_b, m_b, a_b = self._pad_batch(transitions, batch_idx)
                old_lp_b = old_lp_t[batch_idx]
                adv_b = adv_t[batch_idx]
                ret_b = ret_t[batch_idx]

                scores = self.actor(g_b, p_b)
                scores = scores.masked_fill(~m_b, -1e9)
                probs = torch.softmax(scores, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_lp = dist.log_prob(a_b)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - old_lp_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(
                    ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                ) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                value_pred = self.critic(g_b)
                value_loss = ((value_pred - ret_b) ** 2).mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy.item()
                num_updates += 1

        for k in stats:
            stats[k] /= max(num_updates, 1)
        return stats