"""Decode 单步生成耗时（TPOT）四系数线性 profile。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .loader import _load_profile_pickle


@dataclass(frozen=True)
class TPOTProfile:
    d1: float
    d2: float
    d3: float
    d4: float

    def predict_step_ms(self, batch_size: int, context_len: int) -> float:
        pred = (
            self.d1 * max(0, int(batch_size)) * max(0, int(context_len))
            + self.d2 * max(0, int(batch_size))
            + self.d3 * max(0, int(context_len))
            + self.d4
        )
        return max(0.0001, float(pred)) * 1000.0

    def scaled(self, factor: float) -> "TPOTProfile":
        """按算力倍数缩放单步耗时：factor > 1 更快，所有系数等比例缩小。"""
        factor = max(1e-6, float(factor))
        return TPOTProfile(
            d1=self.d1 / factor,
            d2=self.d2 / factor,
            d3=self.d3 / factor,
            d4=self.d4 / factor,
        )


def load_tpot_profile(path: Path) -> TPOTProfile:
    state = _load_profile_pickle(path)
    coeffs = state.get("coeffs", {}) if isinstance(state, dict) else {}
    return TPOTProfile(float(coeffs["d1"]), float(coeffs["d2"]), float(coeffs["d3"]), float(coeffs["d4"]))
