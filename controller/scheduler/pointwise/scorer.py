"""Pointwise Contextual Bandit 打分模型（与 simulator_v5 训练侧结构一致）。

与 Pairwise 双塔模型的区别：输入是**每个候选一行**的扁平特征 [N, D]，
模型逐候选独立打分，输出 logits [N]，参数量与候选数无关。

特征归一化：训练时累积的 running mean/std 作为 buffer 随 checkpoint 一起保存，
前向时先做标准化。因此部署端必须原样加载 checkpoint，不能自行改特征口径。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# 与 simulator_v5/rl/bandit_features.py 的 BANDIT_FEATURE_VERSION / DIM 对齐
FEATURE_VERSION = 6
DEFAULT_FEAT_DIM = 11

# 11 维特征的列名（顺序与 simulator_v5 build_bandit_features 完全一致）
FEATURE_NAMES = [
    "log1p_prompt_tokens",       # 0 请求级
    "log1p_response_tokens",     # 1
    "log1p_p_flops",             # 2 绝对能力（单实例，不乘实例数）
    "log1p_d_mem_bw",            # 3
    "log1p_link_bandwidth",      # 4
    "p_match",                   # 5 匹配度（1 - 非对称容量损失）
    "n_match",                   # 6
    "d_match",                   # 7
    "p_health",                  # 8 负载健康度（1.0 = 完全空闲）
    "d_health",                  # 9
    "net_health",                # 10 链路健康度 1/(1+占用率)
]


class PointwiseBanditScorer(nn.Module):
    """逐候选打分的 MLP：输入 [B, N, D] 或 [N, D]，输出 [B, N] 或 [N]。"""

    def __init__(self, feat_dim: int = DEFAULT_FEAT_DIM, hidden: int = 128):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden = int(hidden)
        self.feature_version = FEATURE_VERSION
        self.net = nn.Sequential(
            nn.Linear(self.feat_dim, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 1),
        )
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))
        self.register_buffer("feat_std", torch.ones(self.feat_dim))
        self.register_buffer("feat_count", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("feat_sum", torch.zeros(self.feat_dim, dtype=torch.float64))
        self.register_buffer("feat_sumsq", torch.zeros(self.feat_dim, dtype=torch.float64))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = (feats - self.feat_mean) / self.feat_std
        return self.net(x).squeeze(-1)

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _check_dim(self, feats) -> None:
        if feats.shape[-1] != self.feat_dim:
            raise ValueError(
                f"pointwise 特征维度不匹配: 输入 {feats.shape[-1]}，模型需要 {self.feat_dim}。"
                f"训练与部署必须使用同一版特征口径（feature_version={FEATURE_VERSION}）。"
            )

    @torch.no_grad()
    def score(self, feats: np.ndarray) -> np.ndarray:
        """numpy [N, D] → numpy [N] 分数。"""
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(self._device())
        self._check_dim(x)
        return self.forward(x).cpu().numpy()

    @torch.no_grad()
    def normalize(self, feats: np.ndarray) -> np.ndarray:
        """返回标准化后的特征 [N, D]（供调度日志记录，不参与决策）。"""
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32))
        return ((x - self.feat_mean.cpu()) / self.feat_std.cpu()).numpy()


def load_checkpoint(path, map_location: str = "cpu") -> PointwiseBanditScorer:
    """加载 checkpoint 并校验特征版本，错配时直接报错避免静默漂移。"""
    payload = torch.load(Path(path), map_location=map_location)
    version = int(payload.get("feature_version", 1))
    if version != FEATURE_VERSION:
        raise ValueError(
            f"pointwise checkpoint 特征版本不匹配: {path} 是 v{version}，"
            f"当前需要 v{FEATURE_VERSION}（{DEFAULT_FEAT_DIM} 维特征）"
        )
    model = PointwiseBanditScorer(
        feat_dim=int(payload.get("feat_dim", DEFAULT_FEAT_DIM)),
        hidden=int(payload.get("hidden", 128)),
    )
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    return model


__all__ = [
    "PointwiseBanditScorer",
    "FEATURE_VERSION",
    "DEFAULT_FEAT_DIM",
    "FEATURE_NAMES",
    "load_checkpoint",
]
