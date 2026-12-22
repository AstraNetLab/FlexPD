"""Prefill 首 token 延迟（TTFT）线性 profile。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .loader import _load_profile_pickle


@dataclass(frozen=True)
class TTFTProfile:
    seconds_per_token: float
    intercept_seconds: float

    def predict_ms(self, tokens: int) -> float:
        return max(0.0, (max(0, int(tokens)) * self.seconds_per_token + self.intercept_seconds) * 1000.0)

    def scaled(self, factor: float) -> "TTFTProfile":
        """按算力倍数缩放时延：factor > 1 更快，时延按比例缩小。"""
        factor = max(1e-6, float(factor))
        return TTFTProfile(
            seconds_per_token=self.seconds_per_token / factor,
            intercept_seconds=self.intercept_seconds / factor,
        )


def load_ttft_profile(path: Path) -> TTFTProfile:
    state = _load_profile_pickle(path)
    coeffs = state.get("coeffs", {}) if isinstance(state, dict) else {}
    return TTFTProfile(float(coeffs["tokens"]), float(coeffs["d"]))
