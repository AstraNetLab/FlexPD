"""Actor 定义 —— 必须与训练脚本 train_and_deploy.py 里的完全一致。"""
import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, state_dim=8, cand_dim=17, hidden=64):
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