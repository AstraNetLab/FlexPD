"""CB 模型：与 PPO 完全相同的结构。

- ContextualScorer: 上下文感知打分网络（Actor）
- Critic:           价值网络，CB 里只用作 baseline
"""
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
        with torch.no_grad():
            last_global = self.global_encoder[-2]
            last_global.weight.mul_(0.1)
            last_global.bias.mul_(0.1)

            first = self.scorer[0]
            first.weight[:, :self.ctx_dim] = 0.0
            first.weight[:self.term_dim, self.ctx_dim:] = torch.eye(self.term_dim) * 0.3
            first.bias[:] = 0.0

    def forward(self, g: torch.Tensor, terms: torch.Tensor) -> torch.Tensor:
        h_g = self.global_encoder(g)
        B, K, _ = terms.shape
        h_g_exp = h_g.unsqueeze(1).expand(-1, K, -1)
        x = torch.cat([h_g_exp, terms], dim=-1)
        scores = self.scorer(x).squeeze(-1)
        return scores


class Critic(nn.Module):
    """价值网络。CB 里作为 baseline。"""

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