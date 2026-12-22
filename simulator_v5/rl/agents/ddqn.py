"""Pairwise Scorer 模型（v7）：双塔 dueling 结构。

    state = [prompt_norm_ewma, response_norm_ewma,        # 任务难度（慢变）
             p_health_mean, d_health_mean,                # 全局压力（越大越健康）
             backlog_trend,                               # 积压趋势（fast-slow EWMA）
             pair_scale, cap_scale]                       # 规模感知
    pair  = [p_match, n_match, d_match,                   # 6 维，越大越好
             p_health, d_health, net_health]

    g = state_enc(state)
    h = pair_enc(pair)
    A = a_head(cat(g, h))          # 动作优势，显式接收全局状态作为条件
    V = v_head(g)                  # 全局价值，吸收请求级奖励均值
    Q = V + (A - mean_valid(A))    # 有效动作上中心化，保证动作间可比较

为什么用双塔：
- pointwise / DDQN：V(s) 吸收 token 规模、全局拥塞等请求级奖励均值，
  A(s, pair) 只需学习动作间的相对优劣，降低目标方差。
- pairwise：V(s) 在 Q_i - Q_j 中精确抵消，纯 RankNet 下拿不到梯度；
  真正影响排序的是 A 对 state 的条件化（cat(g, h)）。

特征版本 v6 与 v3/v4/v5 不兼容，加载旧 checkpoint 会直接报错。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# 特征版本：v7 = 7 维 state + 6 维 pair，双塔 dueling。
# state 新增 EWMA 任务难度、积压趋势与规模感知（pair_scale / cap_scale）。
# checkpoint 写入该字段，加载时校验避免静默错配。
FEATURE_VERSION = 7
STATE_DIM = 7
PAIR_DIM = 6


class PairwiseScorer(nn.Module):
    """双塔打分器：输入 state (B, 7) 与 pair_feats (B, N, 6)，输出 (B, N)。"""

    def __init__(self, state_dim: int = STATE_DIM, pair_dim: int = PAIR_DIM, hidden: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.pair_dim = int(pair_dim)
        self.hidden = int(hidden)

        self.state_enc = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
        )
        self.pair_enc = nn.Sequential(
            nn.Linear(self.pair_dim, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
        )
        self.v_head = nn.Sequential(
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )
        self.a_head = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, state: torch.Tensor, pair_feats: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """返回 Q，shape (B, N)。"""
        g = self.state_enc(state)                                 # (B, H)
        h = self.pair_enc(pair_feats)                             # (B, N, H)
        g_exp = g.unsqueeze(1).expand_as(h)                       # (B, N, H)
        A = self.a_head(torch.cat([g_exp, h], -1)).squeeze(-1)    # (B, N)
        V = self.v_head(g).squeeze(-1)                            # (B,)
        if mask is not None:
            m = mask.float()
            denom = m.sum(-1).clamp(min=1.0)
            A_mean = (A * m).sum(-1, keepdim=True) / denom.unsqueeze(-1)
            A = A - A_mean
        else:
            A = A - A.mean(-1, keepdim=True)
        Q = V.unsqueeze(-1) + A
        if mask is not None:
            Q = Q.masked_fill(~mask.bool(), float("-inf"))
        return Q

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True, epsilon: float = 0.0) -> int:
        """根据 Observation 选动作索引（使用 7 维 state + 6 维 pair）。"""
        state = torch.from_numpy(np.asarray(obs.state, dtype=np.float32)).unsqueeze(0)
        pair = torch.from_numpy(np.asarray(obs.pair_feats, dtype=np.float32)).unsqueeze(0)
        mask = torch.from_numpy(np.asarray(obs.mask, dtype=bool)).unsqueeze(0)
        valid = np.flatnonzero(np.asarray(obs.mask, dtype=bool))
        if not deterministic and np.random.rand() < epsilon:
            return int(np.random.choice(valid))
        q = self.forward(state, pair, mask)
        return int(q.argmax(-1).item())


def default_checkpoint_path() -> Path:
    return Path(__file__).resolve().parents[2] / "checkpoints" / "latest.pt"


def resolve_checkpoint_path(explicit: Optional[Path] = None) -> Path:
    """按优先级定位权重：显式指定 > 包内 checkpoints/ > 当前工作目录的 checkpoints/。

    优先级固定，保证同一台机器上重复运行结果一致。
    """
    if explicit:
        return Path(explicit)
    package_path = default_checkpoint_path()
    if package_path.exists():
        return package_path
    cwd_path = Path.cwd() / "checkpoints" / "latest.pt"
    if cwd_path.exists():
        return cwd_path
    return package_path


def save_checkpoint(model: PairwiseScorer, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_version": FEATURE_VERSION,
            "state_dim": model.state_dim,
            "pair_dim": model.pair_dim,
            "hidden": model.hidden,
        },
        path,
    )
    return path


def load_checkpoint(path: Path, map_location: str = "cpu") -> PairwiseScorer:
    payload = torch.load(Path(path), map_location=map_location)
    version = int(payload.get("feature_version", 1))
    if version != FEATURE_VERSION:
        raise ValueError(
            f"checkpoint 特征版本不匹配: {path} 是 v{version}，当前需要 v{FEATURE_VERSION}"
            f"（state_dim={STATE_DIM}, pair_dim={PAIR_DIM}），请用新版 simulator_v5 重新训练"
        )
    model = PairwiseScorer(
        state_dim=int(payload.get("state_dim", STATE_DIM)),
        pair_dim=int(payload.get("pair_dim", PAIR_DIM)),
        hidden=int(payload.get("hidden", 128)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
