# models/__init__.py
"""
KV 传输量模型参数加载器。

控制器在计算 P-D 池对之间的 KV Cache 传输时间时，需要"每 token 的 KV 字节数"。
该值由模型结构决定（层数、KV 头数、head_dim、精度），属固定参数，放在
models/model_profiles.yaml 中，避免散落在算法代码里硬编码。

对外接口：
    DEFAULT_OUTPUT_TOKENS                 # 用户未设定输出长度时的默认值
    get_model_profile(model_name)         # 取某模型的参数字典
    kv_bytes_per_token(model_name)        # 每 token KV 字节数（含压缩系数前）
    estimate_kv_transfer_bytes(...)       # 传输字节数（含压缩系数）
    estimate_transfer_time_ms(...)        # 传输耗时（毫秒，带宽单位 Mbps）
"""
import os
from typing import Dict, Optional

import yaml

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_profiles.yaml")

_cache: Optional[Dict] = None


def _load() -> Dict:
    """加载并缓存 yaml 配置"""
    global _cache
    if _cache is None:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            _cache = yaml.safe_load(f) or {}
    return _cache


def _defaults() -> Dict:
    return _load().get("defaults", {}) or {}


def get_default_output_tokens() -> int:
    """用户未设定输出长度时的默认输出 token 数"""
    return int(_defaults().get("default_output_tokens", 256))


DEFAULT_OUTPUT_TOKENS = get_default_output_tokens()


def get_model_profile(model_name: str) -> Dict:
    """返回指定模型的 KV 参数；未登记则返回兜底参数"""
    models = _load().get("models", {}) or {}
    profile = models.get(model_name)
    if profile:
        return profile
    return {"kv_bytes_per_token": _defaults().get("unknown_kv_bytes_per_token", 57344),
            "compress_factor": 1.0}


def kv_bytes_per_token(model_name: str) -> float:
    """每 token 的 KV 字节数（未应用压缩系数）"""
    profile = get_model_profile(model_name)
    if "kv_bytes_per_token" in profile:
        return float(profile["kv_bytes_per_token"])
    return float(
        int(profile.get("num_hidden_layers", 28))
        * 2
        * int(profile.get("num_kv_heads", 4))
        * int(profile.get("head_dim", 128))
        * int(profile.get("dtype_bytes", 2))
    )


def get_compress_factor(model_name: str) -> float:
    """KV 压缩系数（1.0 = 不压缩，<1 表示压缩后只传一部分）"""
    return float(get_model_profile(model_name).get("compress_factor", 1.0))


def estimate_kv_transfer_bytes(token_len: float, model_name: str,
                               compress_factor: Optional[float] = None) -> float:
    """估算需要传输的 KV 字节数（含压缩系数）"""
    cf = get_compress_factor(model_name) if compress_factor is None else float(compress_factor)
    return max(0.0, float(token_len)) * kv_bytes_per_token(model_name) * max(0.0, cf)


def estimate_transfer_time_ms(token_len: float, model_name: str, bandwidth_mbps: float,
                              compress_factor: Optional[float] = None) -> float:
    """估算 KV 传输耗时（毫秒）。带宽单位 Mbps，<=0 时返回 0"""
    bw = max(0.0, float(bandwidth_mbps))
    if bw <= 0:
        return 0.0
    transfer_bytes = estimate_kv_transfer_bytes(token_len, model_name, compress_factor)
    return (transfer_bytes * 8.0) / (bw * 1000.0)


def kv_tokens_per_second(model_name: str, bandwidth_mbps: float,
                         compress_factor: Optional[float] = None) -> float:
    """把带宽折算成"每秒可传输多少 token 的 KV"，便于与其他耗时项统一量纲"""
    bytes_per_token = estimate_kv_transfer_bytes(1.0, model_name, compress_factor)
    if bytes_per_token <= 0:
        return 0.0
    return (max(0.0, float(bandwidth_mbps)) * 1e6 / 8.0) / bytes_per_token
