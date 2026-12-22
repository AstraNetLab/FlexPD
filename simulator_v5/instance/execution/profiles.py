"""实例级时延 profile 兼容层：实现位于 ``profile/`` 包。"""
from __future__ import annotations

from ...profile.decode_tpot import TPOTProfile, load_tpot_profile
from ...profile.prefill_ttft import TTFTProfile, load_ttft_profile

__all__ = ["TTFTProfile", "TPOTProfile", "load_ttft_profile", "load_tpot_profile"]
