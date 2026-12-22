"""CB 训练器。

================================================================================
CB 与 PPO 的差异（供审阅）
================================================================================
【CB 的 advantage 计算】
  advantage = reward - V(s)（单步）
  这是标准的 REINFORCE with baseline。

  为什么不使用 GAE：
    CB 把每个调度决策视为独立的一步 bandit，不做跨请求的时序信用分配。
    这样的假设在"选择影响弱、请求之间近似独立"的场景下更自然，
    也是学术界标准的 Contextual Bandit 建模。

【与 PPO 相同的地方】
  仍然使用 PPO clip 机制来限制策略更新幅度。
  虽然严格意义上 CB 只配 REINFORCE with baseline，
  但 PPO clip 提供了一种更稳定的近似实现（TRPO 是它的严格版本），
  在工业界被广泛接受。
================================================================================
"""
from typing import List, Dict
import numpy as np
import torch
import torch.nn as nn

from .buffer import Transition
from .config import CBConfig


class CBTrainer:
    def __init__(self, actor, critic, optimizer, config: CBConfig):
        self.actor = actor
        self.critic = critic
        self.optimizer = optimizer
        self.config = config
        self.device = next(actor.parameters()).device

    def _compute_advantage(self, transitions: List[Transition]):
        """单步 advantage 和 return。

        advantage = reward - V(s)
        return    = reward
        """
        rewards = [t.reward for t in transitions]
        values = [t.value for t in transitions]
        advantages = [r - v for r, v in zip(rewards, values)]
        returns = list(rewards)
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
        self.actor.train()
        self.critic.train()

        N = len(transitions)
        if N < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        advantages, returns = self._compute_advantage(transitions)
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