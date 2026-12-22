"""点式（pointwise）Contextual Bandit 打分模型。

与 DDQN 双塔模型的区别：
- 输入是**每个候选配对一行**的扁平特征 [N, D]（含请求级广播 + 候选级绝对能力），
  不再拆 state / pair 双塔；模型逐候选独立打分，输出 logits [N]。
- 训练：softmax 采样 → 策略梯度；部署：同网络取 argmax，无采样（见 train_bandit）。
- softmax 只在当前有效候选上归一化：调用方负责在 log_softmax 前把无效位 mask 成
  -inf，模型本身不做全局归一化，禁止对 padding 位归一化。

checkpoint 写入 feature_version / feat_dim / hidden，加载时校验，避免静默错配。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..bandit_features import BANDIT_FEATURE_VERSION as _DEFAULT_FEAT_VERSION
from ..bandit_features import BANDIT_FEATURE_DIM as _DEFAULT_FEAT_DIM

FEATURE_VERSION = _DEFAULT_FEAT_VERSION
DEFAULT_FEAT_DIM = _DEFAULT_FEAT_DIM


class PointwiseBanditScorer(nn.Module):
    """逐候选打分的 MLP：输入 [B, N, D] 或 [N, D]，输出 [B, N] 或 [N]。

    特征归一化：running mean/std 作为 buffer 随模型保存，前向时先做标准化。
    统计量在训练中由 ``update_feature_stats`` 累积；训练结束后随 checkpoint
    一起落到部署端，保证训练/推理同一套变换。
    """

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
        # running mean/std（非参数，进 state_dict，随 checkpoint 走）
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))
        self.register_buffer("feat_std", torch.ones(self.feat_dim))
        self.register_buffer("feat_count", torch.zeros(1, dtype=torch.float64))
        self.register_buffer("feat_sum", torch.zeros(self.feat_dim, dtype=torch.float64))
        self.register_buffer("feat_sumsq", torch.zeros(self.feat_dim, dtype=torch.float64))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = (feats - self.feat_mean) / self.feat_std
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def update_feature_stats(self, feats: torch.Tensor) -> None:
        """用一批有效候选特征更新 running mean/std（Welford 的累计和实现）。"""
        if feats.numel() == 0:
            return
        f = feats.detach().to(dtype=torch.float64)
        self.feat_count += float(f.shape[0])
        self.feat_sum += f.sum(dim=0)
        self.feat_sumsq += (f * f).sum(dim=0)
        count = float(self.feat_count.item())
        if count <= 0:
            return
        mean = self.feat_sum / count
        var = (self.feat_sumsq / count) - mean * mean
        var = torch.clamp(var, min=0.0)
        std = torch.sqrt(var)
        # 数值下限：常数特征（如单 episode 内固定 QPS）不会被放大成噪声
        self.feat_mean.copy_(mean.to(self.feat_mean.dtype))
        self.feat_std.copy_(torch.clamp(std, min=1e-3).to(self.feat_std.dtype))

    def _check_dim(self, feats) -> None:
        if feats.shape[-1] != self.feat_dim:
            raise ValueError(
                f"bandit 特征维度不匹配: 输入 {feats.shape[-1]}，模型需要 {self.feat_dim}。"
                f"训练与部署必须使用同一版 BANDIT_FEATURE_VERSION 的权重。"
            )

    def _device(self) -> torch.device:
        """模型参数所在设备：推理路径必须把 numpy 张量搬到这里。"""
        return next(self.parameters()).device

    # --------------------------------------------------------------- 推理
    @torch.no_grad()
    def score(self, feats: np.ndarray) -> np.ndarray:
        """numpy [N, D] → numpy [N] 分数（部署 / 探针用）。"""
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(self._device())
        self._check_dim(x)
        return self.forward(x).cpu().numpy()

    @torch.no_grad()
    def act(self, feats, mask, deterministic: bool = True) -> int:
        """贪心选分最高的有效候选（部署行为，无采样）。"""
        dev = self._device()
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(dev)
        self._check_dim(x)
        m = torch.from_numpy(np.asarray(mask, dtype=bool)).to(dev)
        logits = self.forward(x)
        logits = logits.masked_fill(~m, float("-inf"))
        return int(logits.argmax(dim=-1).item())

    @torch.no_grad()
    def sample(self, feats, mask, tau: float, rng: Optional[torch.Generator] = None) -> int:
        """在有效候选内 softmax 采样一个动作（训练行为策略）。

        无效位在 log_softmax 前被 mask 成 -inf，因此归一化只在有效候选内进行，
        不会污染 padding 位。返回整数动作索引。
        """
        dev = self._device()
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(dev)
        self._check_dim(x)
        m = torch.from_numpy(np.asarray(mask, dtype=bool)).to(dev)
        logits = self.forward(x)
        logits = logits.masked_fill(~m, float("-inf"))
        logp = torch.log_softmax(logits / max(float(tau), 1e-6), dim=-1)
        probs = logp.exp()
        if rng is not None:
            return int(torch.multinomial(probs, 1, generator=rng).item())
        return int(torch.multinomial(probs, 1).item())


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------

def default_checkpoint_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "checkpoints_bandit"


def save_checkpoint(model: PointwiseBanditScorer, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_version": FEATURE_VERSION,
            "feat_dim": model.feat_dim,
            "hidden": model.hidden,
        },
        path,
    )
    return path


def load_checkpoint(path: Path, map_location: str = "cpu") -> PointwiseBanditScorer:
    payload = torch.load(Path(path), map_location=map_location)
    version = int(payload.get("feature_version", 1))
    if version != FEATURE_VERSION:
        raise ValueError(
            f"bandit checkpoint 特征版本不匹配: {path} 是 v{version}，当前需要 v{FEATURE_VERSION}"
        )
    model = PointwiseBanditScorer(
        feat_dim=int(payload.get("feat_dim", DEFAULT_FEAT_DIM)),
        hidden=int(payload.get("hidden", 128)),
    )
    # strict=False：兼容未包含归一化统计量的旧权重（此时回落为 mean=0/std=1）
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    return model


__all__ = [
    "PointwiseBanditScorer",
    "FEATURE_VERSION",
    "DEFAULT_FEAT_DIM",
    "save_checkpoint",
    "load_checkpoint",
    "default_checkpoint_dir",
]
