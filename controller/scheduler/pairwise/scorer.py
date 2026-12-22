"""Pairwise Scorer 模型定义（与 simulator/controller/pairwise_scorer.py 同结构）。

DDQN 与 bandit 训练产物共用此模型结构，仅权重不同。
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# 特征版本：v3 = 5 维 state + 9 维 pair（与 simulator/controller/pairwise_scorer.py 一致）。
# 旧 checkpoint 直接拒绝加载，避免静默错配。
FEATURE_VERSION = 3
STATE_DIM = 5
PAIR_DIM = 9


class PairwiseScorer(nn.Module):
    """Dueling 结构的 Pairwise Scorer：Q = V(s) + (A(s,a) - mean(A))。"""

    def __init__(self, state_dim: int = STATE_DIM, pair_dim: int = PAIR_DIM, hidden: int = 128):
        super().__init__()
        self.state_dim = state_dim
        self.pair_dim = pair_dim
        self.hidden = hidden

        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.v_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.a_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor, pair_feats: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        g = self.state_enc(state)                                 # (B, H)
        h = self.pair_enc(pair_feats)                             # (B, N, H)
        g_exp = g.unsqueeze(1).expand_as(h)                       # (B, N, H)
        A = self.a_head(torch.cat([g_exp, h], -1)).squeeze(-1)    # (B, N)
        V = self.v_head(g).squeeze(-1)                            # (B,)
        if mask is not None:
            m = mask.float()
            denom = m.sum(-1).clamp(min=1.0)
            A_mean = (A * m).sum(-1, keepdim=True) / denom.unsqueeze(-1)
        else:
            A_mean = A.mean(-1, keepdim=True)
        Q = V.unsqueeze(-1) + (A - A_mean)
        if mask is not None:
            Q = Q.masked_fill(~mask.bool(), float("-inf"))
        return Q


def load_checkpoint(path, map_location: str = "cpu") -> PairwiseScorer:
    payload = torch.load(Path(path), map_location=map_location)
    version = int(payload.get("feature_version", 1))
    if version != FEATURE_VERSION:
        raise ValueError(
            f"checkpoint 特征版本不匹配: {path} 是 v{version}，当前需要 v{FEATURE_VERSION}"
            f"（state_dim={STATE_DIM}, pair_dim={PAIR_DIM}），请用新版 simulator 重新训练"
        )
    model = PairwiseScorer(
        state_dim=int(payload.get("state_dim", STATE_DIM)),
        pair_dim=int(payload.get("pair_dim", PAIR_DIM)),
        hidden=int(payload.get("hidden", 128)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
