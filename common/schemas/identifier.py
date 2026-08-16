# ============================================================
# identifier.py
# 智算推理标识类 (精简版，仅三个核心公开方法)
# 依赖: identifier_config.py
# ============================================================

from dataclasses import dataclass
from typing import Dict, Optional
from .identifier_config import MODEL_MAP, TTFT_MAP, TPOT_MAP


@dataclass
class InferenceIdentifier:
    """
    智算推理标识 (128位, 13段式布局)

    位布局 (MSB -> LSB):
    [24] prefix       : 0x200400 (固定)
    [ 8] type_code    : 0x07 (固定)
    [ 8] model_series : 模型系列
    [ 8] model_version: 模型版本
    [12] func_req     : 1bit task + 5bit input_idx + 6bit output_idx
    [ 4] ttft_level   : TTFT等级
    [ 4] tpot_level   : TPOT等级
    [ 6] loc1         : 一级定位符
    [10] loc2         : 二级定位符
    [32] session_id   : 会话ID
    [12] reserved     : 保留字段 (默认0)
    """
    model_series: int
    model_version: int
    task_bit: int          # 0=chat, 1=completion
    input_idx: int         # 0-31
    output_idx: int        # 0-63
    ttft_level: int        # 0-15
    tpot_level: int        # 0-15
    loc1: int              # 0-63
    loc2: int              # 0-1023
    session_id: int        # 32-bit
    reserved: int = 0      # 12-bit
    prefix: int = 0x200400
    type_code: int = 0x07

    def __post_init__(self):
        if self.prefix != 0x200400 or self.type_code != 0x07:
            raise ValueError("Invalid header")
        bounds = [
            (self.model_series, 0xFF), (self.model_version, 0xFF),
            (self.task_bit, 1), (self.input_idx, 31), (self.output_idx, 63),
            (self.ttft_level, 15), (self.tpot_level, 15),
            (self.loc1, 63), (self.loc2, 1023),
            (self.session_id, 0xFFFFFFFF), (self.reserved, 0xFFF),
        ]
        for val, maxv in bounds:
            if not (0 <= val <= maxv):
                raise ValueError(f"Value {val} out of range [0, {maxv}]")

    # ---------- 内部辅助: 打包/解包 ----------
    def _pack_int(self) -> int:
        func_req = (self.task_bit << 11) | (self.input_idx << 6) | self.output_idx
        parts = [
            (self.prefix, 24), (self.type_code, 8),
            (self.model_series, 8), (self.model_version, 8),
            (func_req, 12),
            (self.ttft_level, 4), (self.tpot_level, 4),
            (self.loc1, 6), (self.loc2, 10),
            (self.session_id, 32),
            (self.reserved, 12),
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
        prefix = (value >> (128 - 24)) & 0xFFFFFF
        off += 24
        type_code = (value >> (128 - off - 8)) & 0xFF
        off += 8
        model_series = (value >> (128 - off - 8)) & 0xFF
        off += 8
        model_version = (value >> (128 - off - 8)) & 0xFF
        off += 8
        func_req = (value >> (128 - off - 12)) & 0xFFF
        off += 12
        ttft_level = (value >> (128 - off - 4)) & 0xF
        off += 4
        tpot_level = (value >> (128 - off - 4)) & 0xF
        off += 4
        loc1 = (value >> (128 - off - 6)) & 0x3F
        off += 6
        loc2 = (value >> (128 - off - 10)) & 0x3FF
        off += 10
        session_id = (value >> (128 - off - 32)) & 0xFFFFFFFF
        off += 32
        reserved = (value >> (128 - off - 12)) & 0xFFF
        return cls(
            prefix=prefix, type_code=type_code,
            model_series=model_series, model_version=model_version,
            task_bit=(func_req >> 11) & 0x1,
            input_idx=(func_req >> 6) & 0x1F,
            output_idx=func_req & 0x3F,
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
    # 核心公开方法 (仅此三个)
    # ============================================================

    # ---------- 方法1: 从显示字符串解析出标识含义 ----------
    @classmethod
    def from_display_string(cls, s: str) -> "InferenceIdentifier":
        """
        从标识的显示字符串解析回标识类实例。
        支持带冒号 (IPv6风格) 或不带冒号的格式。
        示例: "2004:0007:0102:03FC:..." 或 "20040007010203FC..."
        """
        clean = s.replace(':', '')
        if len(clean) != 32:
            raise ValueError(f"Expected 32 hex chars, got {len(clean)}")
        return cls._from_bytes(bytes.fromhex(clean))

    # ---------- 方法2: 用标识类生成IP地址(带冒号)或无冒号标识 ----------
    def to_display_string(self, with_colon: bool = True) -> str:
        """
        生成标识的显示字符串。
        - with_colon=True  : 返回带冒号的IPv6风格 (如 2004:0007:0102:...)
        - with_colon=False : 返回无冒号的纯十六进制 (32字符)
        """
        hex_str = self._pack_bytes().hex()
        if not with_colon:
            return hex_str
        return ':'.join(hex_str[i:i+4] for i in range(0, 32, 4))

    # ---------- 方法3: 用具体内容构建标识类 ----------
    @classmethod
    def from_semantic(
        cls,
        model_name: str,
        task_type: str,          # "chat/completions" 或 "completions"
        input_len: int,
        expected_len: int,
        user_ip: str,            # IPv4, 如 "192.168.1.100"
        session_id: int,
        ttft_ms: int = 1500,
        tpot_ms: int = 40,
        region: Optional[int] = None,   # 1~63，指定后覆盖原 IP 推断的 loc1；None 则走原逻辑
        model_map: Optional[Dict[str, tuple]] = None,
        ttft_map: Optional[Dict[int, int]] = None,
        tpot_map: Optional[Dict[int, int]] = None,
    ) -> "InferenceIdentifier":
        """
        从语义参数构建标识类实例。
        映射表可外部传入，若不传则使用默认配置。

        参数 region:
          - 指定 region（1~63，为保证与 pool.region 对齐，1~63 合法）：
            标识符的 loc1 字段会被强制设为 region 值，
            state_builder 用 `task.identifier.loc1 == pool.region` 判断同区域亲和
          - 为 None（默认）：region 保持原有逻辑，按 user_ip 推导 loc1
        """
        model_map = model_map or MODEL_MAP
        ttft_map = ttft_map or TTFT_MAP
        tpot_map = tpot_map or TPOT_MAP

        if model_name not in model_map:
            raise ValueError(f"Unknown model: {model_name}")
        series, version = model_map[model_name]

        task_bit = 0 if task_type == "chat/completions" else 1
        input_idx = min((input_len - 1) // 128, 31) if input_len > 0 else 0
        output_idx = min((expected_len - 1) // 64, 63) if expected_len > 0 else 0
        ttft_level = ttft_map.get(ttft_ms, 0)
        tpot_level = tpot_map.get(tpot_ms, 0)

        parts = list(map(int, user_ip.split('.')))
        ip_int = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]
        loc1 = (ip_int >> 16) & 0x3F
        loc2 = (ip_int & 0xFFFF) & 0x3FF

        # 手动指定 region 优先：直接覆盖 loc1
        if region is not None:
            if not (0 <= region <= 63):
                raise ValueError(f"region={region} out of range [0, 63]")
            loc1 = int(region)

        return cls(
            model_series=series,
            model_version=version,
            task_bit=task_bit,
            input_idx=input_idx,
            output_idx=output_idx,
            ttft_level=ttft_level,
            tpot_level=tpot_level,
            loc1=loc1,
            loc2=loc2,
            session_id=session_id,
            reserved=0
        )