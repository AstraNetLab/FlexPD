"""Pairwise Scorer 模型：对 (state, pair_feats) 打一个标量分，再做中心化得到 Q 值。

结构参考 dueling 思路：
- V(s)：只依赖全局状态的价值
- A(s, pair)：每个候选 (P,D) 的优势
- Q = V + (A - mean(A))，保证动作间可比较且无常数偏移

参数量约 52k（state_dim=5, pair_dim=10, hidden=128），CPU 训练即可。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class PairwiseScorer(nn.Module):
    def __init__(self, state_dim: int = 5, pair_dim: int = 10, hidden: int = 128):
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
            Q = Q.masked_fill(~mask, float("-inf"))
        return Q

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True, epsilon: float = 0.0) -> int:
        """根据 Observation 选动作索引。"""
        state = torch.from_numpy(np.asarray(obs.state, dtype=np.float32)).unsqueeze(0)
        pair = torch.from_numpy(np.asarray(obs.pair_feats, dtype=np.float32)).unsqueeze(0)
        mask = torch.from_numpy(np.asarray(obs.mask, dtype=bool)).unsqueeze(0)
        valid = np.flatnonzero(np.asarray(obs.mask, dtype=bool))
        if not deterministic and np.random.rand() < epsilon:
            return int(np.random.choice(valid))
        q = self.forward(state, pair, mask)
        return int(q.argmax(-1).item())


def default_checkpoint_path() -> Path:
    return Path(__file__).resolve().parents[1] / "checkpoints" / "latest.pt"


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
            "state_dim": model.state_dim,
            "pair_dim": model.pair_dim,
            "hidden": model.hidden,
        },
        path,
    )
    return path


def load_checkpoint(path: Path, map_location: str = "cpu") -> PairwiseScorer:
    payload = torch.load(Path(path), map_location=map_location)
    model = PairwiseScorer(
        state_dim=int(payload.get("state_dim", 5)),
        pair_dim=int(payload.get("pair_dim", 10)),
        hidden=int(payload.get("hidden", 128)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
