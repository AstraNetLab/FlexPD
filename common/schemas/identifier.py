# ============================================================
# identifier.py (v3, 128 bit)
#
# 位布局 (MSB -> LSB):
# [24] prefix
# [ 8] type_code
# [ 8] model_series
# [ 8] model_version
# [26] func_req     : 1 task + 1 out_set + 11 input_idx + 13 output_idx
# [ 4] ttft_level
# [ 4] tpot_level
# [ 4] loc1         ★ 6 → 4（腾出比特给 token 位）
# [ 6] loc2         ★ 10 → 6
# [32] session_id
# [ 4] reserved
#
# 合计 24+8+8+8+26+4+4+4+6+32+4 = 128 bit
#
# v3 相对 v2 的变化（目的：减小 token 数误差，并区分"用户是否设定输出长度"）：
#   · input_idx  : 9 bit / 16 token 一档 → 11 bit / 8 token 一档（1~16384，误差 ±8）
#   · output_idx : 10 bit / 4 token 一档 → 13 bit / 1 token 一档（1~8192，精确）
#   · 新增 out_set(1 bit)：1=用户显式设定了输出长度；0=未设定，后续计算用默认输出 token 数
#   · loc1/loc2 压缩（区域仅作粗粒度提示，不影响调度正确性）
#
# 接口兼容旧版：
#   - from_semantic 参数不变（expected_len=0 表示"用户未设定"）
#   - from_display_string / to_display_string 格式不变（32 hex chars）
# ============================================================

from dataclasses import dataclass
from typing import Dict, Optional
from .identifier_config import (
    MODEL_MAP,
    TTFT_MAP,
    TPOT_MAP,
    TTFT_LEVEL_TO_MS,
    TPOT_LEVEL_TO_MS,
)


# ---------- 编码参数（供调度算法反解/归一化使用） ----------
INPUT_TOKENS_PER_STEP = 8        # input_idx 每档代表 8 token
OUTPUT_TOKENS_PER_STEP = 1       # output_idx 每档代表 1 token
MAX_INPUT_IDX = 2047             # 11 bit
MAX_OUTPUT_IDX = 8191            # 13 bit
MAX_INPUT_TOKENS = MAX_INPUT_IDX * INPUT_TOKENS_PER_STEP + INPUT_TOKENS_PER_STEP   # 16384
MAX_OUTPUT_TOKENS = MAX_OUTPUT_IDX * OUTPUT_TOKENS_PER_STEP + OUTPUT_TOKENS_PER_STEP  # 8192
# 用户未设定输出长度时的兜底值；实际取值见 models/model_profiles.yaml: defaults.default_output_tokens
DEFAULT_OUTPUT_TOKENS = 256


@dataclass
class InferenceIdentifier:
    """
    智算推理标识 (128位, 13段式布局, v3)

    func_req (26 bit) = [task_bit(1)] [out_set(1)] [input_idx(11)] [output_idx(13)]
      · input_idx  : 0-2047 (8 token 一档, 覆盖 1~16384)
      · output_idx : 0-8191 (1 token 一档, 覆盖 1~8192)
      · out_set    : 1=用户显式设定 max_tokens；0=未设定（用默认输出 token 数）
    """
    model_series: int
    model_version: int
    task_bit: int
    output_set: int        # 1=用户设定了输出长度，0=未设定
    input_idx: int         # 0-2047
    output_idx: int        # 0-8191
    ttft_level: int
    tpot_level: int
    loc1: int              # 0-15
    loc2: int              # 0-63
    session_id: int
    reserved: int = 0
    prefix: int = 0x200400
    type_code: int = 0x07

    def __post_init__(self):
        if self.prefix != 0x200400 or self.type_code != 0x07:
            raise ValueError("Invalid header")
        bounds = [
            (self.model_series, 0xFF), (self.model_version, 0xFF),
            (self.task_bit, 1), (self.output_set, 1),
            (self.input_idx, MAX_INPUT_IDX),
            (self.output_idx, MAX_OUTPUT_IDX),
            (self.ttft_level, 15), (self.tpot_level, 15),
            (self.loc1, 15), (self.loc2, 63),
            (self.session_id, 0xFFFFFFFF),
            (self.reserved, 0xF),
        ]
        for val, maxv in bounds:
            if not (0 <= val <= maxv):
                raise ValueError(f"Value {val} out of range [0, {maxv}]")

    # ---------- 内部辅助: 打包/解包 ----------
    def _pack_int(self) -> int:
        # func_req = 1 + 1 + 11 + 13 = 26 bit
        func_req = ((self.task_bit << 25)
                    | (self.output_set << 24)
                    | (self.input_idx << 13)
                    | self.output_idx)
        parts = [
            (self.prefix, 24), (self.type_code, 8),
            (self.model_series, 8), (self.model_version, 8),
            (func_req, 26),
            (self.ttft_level, 4), (self.tpot_level, 4),
            (self.loc1, 4), (self.loc2, 6),
            (self.session_id, 32),
            (self.reserved, 4),
        ]
        val = 0
        for v, bits in parts:
            val = (val << bits) | (v & ((1 << bits) - 1))
        return val

    def _pack_bytes(self) -> bytes:
        return self._pack_int().to_bytes(16, byteorder='big')

    @classmethod
    def _from_int(cls, value: int) -> "InferenceIdentifier":
        off = 0
        def extract(bits):
            nonlocal off
            v = (value >> (128 - off - bits)) & ((1 << bits) - 1)
            off += bits
            return v

        prefix = extract(24)
        type_code = extract(8)
        model_series = extract(8)
        model_version = extract(8)
        func_req = extract(26)
        ttft_level = extract(4)
        tpot_level = extract(4)
        loc1 = extract(4)
        loc2 = extract(6)
        session_id = extract(32)
        reserved = extract(4)

        task_bit = (func_req >> 25) & 0x1
        output_set = (func_req >> 24) & 0x1
        input_idx = (func_req >> 13) & 0x7FF       # 11 bit
        output_idx = func_req & 0x1FFF             # 13 bit

        return cls(
            prefix=prefix, type_code=type_code,
            model_series=model_series, model_version=model_version,
            task_bit=task_bit, output_set=output_set,
            input_idx=input_idx, output_idx=output_idx,
            ttft_level=ttft_level, tpot_level=tpot_level,
            loc1=loc1, loc2=loc2,
            session_id=session_id, reserved=reserved
        )

    @classmethod
    def _from_bytes(cls, data: bytes) -> "InferenceIdentifier":
        if len(data) != 16:
            raise ValueError("Must be exactly 16 bytes")
        return cls._from_int(int.from_bytes(data, byteorder='big'))

    # ============================================================
    # 核心公开方法 (仅此三个, 接口不变)
    # ============================================================

    @classmethod
    def from_display_string(cls, s: str) -> "InferenceIdentifier":
        """从显示字符串解析 (接口不变)"""
        clean = s.replace(':', '')
        if len(clean) != 32:
            raise ValueError(f"Expected 32 hex chars, got {len(clean)}")
        return cls._from_bytes(bytes.fromhex(clean))

    def to_display_string(self, with_colon: bool = True) -> str:
        """生成显示字符串 (接口不变, 仍是 32 hex chars)"""
        hex_str = self._pack_bytes().hex()
        if not with_colon:
            return hex_str
        return ':'.join(hex_str[i:i+4] for i in range(0, 32, 4))

    @classmethod
    def from_semantic(
        cls,
        model_name: str,
        task_type: str,
        input_len: int,
        expected_len: int,
        user_ip: str,
        session_id: int,
        ttft_ms: int = 1500,
        tpot_ms: int = 40,
        region: Optional[int] = None,
        model_map: Optional[Dict[str, tuple]] = None,
        ttft_map: Optional[Dict[int, int]] = None,
        tpot_map: Optional[Dict[int, int]] = None,
    ) -> "InferenceIdentifier":
        """从语义参数构建 (接口不变)

        expected_len <= 0 表示用户未设定 max_tokens，此时 output_set=0、
        output_idx 置 0；下游调度计算会改用配置中的默认输出 token 数。
        """
        model_map = model_map or MODEL_MAP
        ttft_map = ttft_map or TTFT_MAP
        tpot_map = tpot_map or TPOT_MAP

        if model_name not in model_map:
            raise ValueError(f"Unknown model: {model_name}")
        series, version = model_map[model_name]

        task_bit = 0 if task_type == "chat/completions" else 1

        out_set = 1 if expected_len and expected_len > 0 else 0
        input_idx = min(max(input_len - 1, 0) // INPUT_TOKENS_PER_STEP, MAX_INPUT_IDX)
        output_idx = (min(expected_len, MAX_OUTPUT_TOKENS) - 1
                      if out_set else 0)
        if out_set:
            output_idx = max(0, min(output_idx, MAX_OUTPUT_IDX))

        ttft_level = ttft_map.get(ttft_ms, 0)
        tpot_level = tpot_map.get(tpot_ms, 0)

        parts = list(map(int, user_ip.split('.')))
        ip_int = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]
        loc1 = (ip_int >> 16) & 0x0F   # 4 bit
        loc2 = (ip_int >> 10) & 0x3F   # 6 bit

        if region is not None:
            if not (0 <= region <= 15):
                raise ValueError(f"region={region} out of range [0, 15]")
            loc1 = int(region)

        return cls(
            model_series=series, model_version=version,
            task_bit=task_bit, output_set=out_set,
            input_idx=input_idx, output_idx=output_idx,
            ttft_level=ttft_level, tpot_level=tpot_level,
            loc1=loc1, loc2=loc2,
            session_id=session_id, reserved=0
        )

    # ============ 反解真实 token 数 ============
    def decode_input_tokens(self) -> int:
        """从 input_idx 反解真实 token 数（区间上界，误差 ±8）"""
        return self.input_idx * INPUT_TOKENS_PER_STEP + INPUT_TOKENS_PER_STEP

    def decode_output_tokens(self) -> int:
        """从 output_idx 反解 token 数（精确）；仅在用户设定输出长度时有意义"""
        return self.output_idx * OUTPUT_TOKENS_PER_STEP + OUTPUT_TOKENS_PER_STEP

    def effective_output_tokens(self, default_tokens: int = DEFAULT_OUTPUT_TOKENS) -> int:
        """调度计算实际使用的输出 token 数

        用户显式设定 → 用反解值；未设定 → 用配置中的默认输出 token 数。
        """
        if self.output_set:
            return self.decode_output_tokens()
        return int(default_tokens)

    # ============ 反解 SLO 阈值（毫秒） ============
    def decode_ttft_ms(self, default: int = 6000) -> int:
        """从 ttft_level 反解 SLO-TTFT 阈值（毫秒）；未命中返回 default。"""
        return int(TTFT_LEVEL_TO_MS.get(self.ttft_level, default))

    def decode_tpot_ms(self, default: int = 20) -> int:
        """从 tpot_level 反解 SLO-TPOT 阈值（毫秒）；未命中返回 default。"""
        return int(TPOT_LEVEL_TO_MS.get(self.tpot_level, default))
