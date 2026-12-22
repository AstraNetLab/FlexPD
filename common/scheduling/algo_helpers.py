"""
common/scheduling/algo_helpers.py
=================================
网关二级调度算法的共享辅助函数：配置取值、profile 构造、SLO 默认值、
同步预约量读取、负载计算等，供 jsq / slo_aware_* 算法复用。
"""

from __future__ import annotations

from typing import Any, Optional

from profile import ProfileStore
from common.schemas.identifier import DEFAULT_OUTPUT_TOKENS
from common.utils.token_utils import estimate_input_len


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """兼容 dict 与带属性配置对象的取值。"""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_profiles(cfg: Any) -> ProfileStore:
    """从算法配置构造 ProfileStore（profile 段缺失时返回 disabled store）。"""
    return ProfileStore.from_config(cfg_get(cfg, "profile", None))


def default_ttft_ms(cfg: Any) -> int:
    slo = cfg_get(cfg, "slo", None)
    return int(cfg_get(slo, "default_ttft_ms", 6000)) if slo is not None else 6000


def default_tpot_ms(cfg: Any) -> int:
    slo = cfg_get(cfg, "slo", None)
    return int(cfg_get(slo, "default_tpot_ms", 20)) if slo is not None else 20


def default_output_tokens(cfg: Any) -> int:
    """identifier 或 payload 未指定输出长度时的统一调度估值。"""
    slo = cfg_get(cfg, "slo", None)
    value = cfg_get(slo, "default_output_tokens", DEFAULT_OUTPUT_TOKENS) if slo is not None else DEFAULT_OUTPUT_TOKENS
    return max(1, int(value))


def get_store(cfg: Any):
    """取网关 Store 实例（算法配置中注入的 store 引用）。"""
    return cfg_get(cfg, "store", None)


def reserved_sync(store, instance_id: int, kind: Optional[str] = None) -> float:
    """同步读取某实例的预约量；store 缺失或无方法时返回 0。"""
    if store is None:
        return 0.0
    fn = getattr(store, "reserved_units_sync", None)
    if fn is None:
        return 0.0
    try:
        value = fn(instance_id) if kind is None else fn(instance_id, kind)
        return float(value or 0.0)
    except Exception:  # noqa: BLE001 - 调度主流程不能因账本异常中断
        return 0.0


def queue_count(instance) -> int:
    """实例上报的在途请求数 = running + waiting。"""
    return int(getattr(instance, "running_reqs", 0) or 0) + \
           int(getattr(instance, "waiting_reqs", 0) or 0)


def instance_ip(instance) -> str:
    return str(getattr(instance, "ip", "") or "")


def prompt_tps(instance) -> float:
    return max(float(getattr(instance, "prompt_tps", 0.0) or 0.0), 1.0)


def gen_tps(instance) -> float:
    return max(float(getattr(instance, "gen_tps", 0.0) or 0.0), 1.0)


def extract_prompt_tokens(task, default: int = 0) -> int:
    """优先反解 identifier；缺失时从原始 OpenAI payload 做一致的粗估。"""
    explicit = int(getattr(task, "prompt_tokens", 0) or 0)
    if explicit > 0:
        return explicit
    identifier = getattr(task, "identifier", None)
    decode = getattr(identifier, "decode_input_tokens", None) if identifier is not None else None
    if decode is not None:
        try:
            value = int(decode())
            if value > 0:
                return value
        except Exception:  # noqa: BLE001
            pass
    payload = getattr(task, "original_payload", None) or {}
    try:
        messages = payload.get("messages", [])
        if messages:
            return max(1, int(estimate_input_len(messages)))
        prompt = payload.get("prompt", "")
        if isinstance(prompt, str) and prompt:
            return max(1, len(prompt) // 3)
        if isinstance(prompt, list):
            return max(1, sum(len(str(item)) for item in prompt) // 3)
    except Exception:  # noqa: BLE001
        pass
    return default


def extract_max_tokens(task, default: int = DEFAULT_OUTPUT_TOKENS) -> int:
    """输出长度优先取 payload，其次取 identifier，最后使用有效默认值。"""
    explicit = int(getattr(task, "max_tokens", 0) or 0)
    if explicit > 0:
        return explicit
    payload = getattr(task, "original_payload", None) or {}
    try:
        value = int(payload.get("max_tokens", 0) or 0)
        if value > 0:
            return value
    except (TypeError, ValueError):
        pass
    identifier = getattr(task, "identifier", None)
    effective = getattr(identifier, "effective_output_tokens", None) if identifier is not None else None
    if effective is not None:
        try:
            return max(1, int(effective(default)))
        except Exception:  # noqa: BLE001
            pass
    return max(1, int(default))


def reservation_details_sync(store, kind: str, instance_id: Optional[int] = None):
    """读取详细账本快照；未注入账本时返回空列表而非伪造心跳请求。"""
    if store is None:
        return []
    fn = getattr(store, "reservation_details_sync", None)
    if fn is None:
        return []
    return fn(kind, instance_id)
