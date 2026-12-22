"""PPO 模型：上下文感知打分网络 + Critic。

Actor (ContextualScorer):
    双流结构：
      1. 全局状态 g → MLP_global → 上下文嵌入 h_g
      2. 每个候选的原子特征 term_ij 和 h_g 拼接 → MLP_scorer → 标量 score

Critic:
    全局状态 g → MLP → 标量 V(g)
"""
import numpy as np
import torch
import torch.nn as nn


class ContextualScorer(nn.Module):
    """上下文感知的打分网络。"""

    def __init__(self, global_dim: int = 12, term_dim: int = 7,
                 ctx_dim: int = 32, hidden: int = 64):
        super().__init__()
        self.global_dim = global_dim
        self.term_dim = term_dim
        self.ctx_dim = ctx_dim

        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, ctx_dim),
            nn.ReLU(),
        )

        self.scorer = nn.Sequential(
            nn.Linear(ctx_dim + term_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """特殊初始化，让初始打分接近等权线性组合。"""
        with torch.no_grad():
            # 全局编码器最后一层（-2 是 Linear，因为 -1 是 ReLU）
            last_global = self.global_encoder[-2]
            last_global.weight.mul_(0.1)
            last_global.bias.mul_(0.1)

            # scorer 第一层
            first = self.scorer[0]
            # h_g 部分初始为 0
            first.weight[:, :self.ctx_dim] = 0.0
            # term 部分初始化为小系数的单位映射
            first.weight[:self.term_dim, self.ctx_dim:] = torch.eye(self.term_dim) * 0.3
            first.bias[:] = 0.0

    def forward(self, g: torch.Tensor, terms: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g:     (B, global_dim)
            terms: (B, K, term_dim)
        Returns:
            scores: (B, K)
        """
        h_g = self.global_encoder(g)
        B, K, _ = terms.shape
        h_g_exp = h_g.unsqueeze(1).expand(-1, K, -1)
        x = torch.cat([h_g_exp, terms], dim=-1)
        scores = self.scorer(x).squeeze(-1)
        return scores


class Critic(nn.Module):
    """价值网络。"""

    def __init__(self, global_dim: int = 12, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return self.net(g).squeeze(-1)