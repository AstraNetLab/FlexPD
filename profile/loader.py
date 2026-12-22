"""
profile/loader.py
=================
共享的机器级延迟预测器加载与推断工具，供：
  * 控制器池级调度器（pso_direct 等）按 ``PoolInfo.machine_id`` 取预测；
  * 网关实例级调度器（slo_aware_*）按实例 IP 推断 machine_id 后取预测。

数据约定（与 ``profile/controller/profile_<id>/{TTFT,TPOT}_predictor/artifacts/`` 一致）：
  * TTFT coeffs: ``{"tokens": 秒/token, "d": 截距秒}``
      -> ``ttft_ms = (tokens * n + d) * 1000``
  * TPOT coeffs: ``{"d1","d2","d3","d4"}``
      -> ``step_ms = (d1*bs*ctx + d2*bs + d3*ctx + d4) * 1000``

加载优先级：``coeffs.json``  >  ``*.pkl``（pkl 含 sklearn 对象，跨版本有 warning，
仅作回退）。任一字段缺失 / 文件不存在 -> 返回 ``None``，调用方自行 fallback，
绝不抛异常打断调度主流程。
"""

from __future__ import annotations

import json
import logging
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 本文件位于 <root>/profile/loader.py，上一级即项目根目录，用于解析相对路径
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# 预测模型封装
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TTFTProfile:
    """Prefill 首 token 延迟（TTFT）线性回归参数。"""

    seconds_per_token: float  # 每 token 的 prefill 耗时（秒）
    intercept_seconds: float  # 固定截距（秒）

    def predict_ms(self, tokens: int) -> float:
        """预测给定输入 token 数的 TTFT（毫秒），下限 0。"""
        n = max(0, int(tokens))
        return max(0.0, (n * self.seconds_per_token + self.intercept_seconds) * 1000.0)


@dataclass(frozen=True)
class TPOTProfile:
    """Decode 单步生成耗时（TPOT）四系数回归参数。"""

    d1: float
    d2: float
    d3: float
    d4: float

    def predict_step_ms(self, batch_size: int, context_len: int) -> float:
        """预测单步解码耗时（毫秒），下限 0.0001 避免除零。"""
        bs = max(0, int(batch_size))
        ctx = max(0, int(context_len))
        pred = self.d1 * bs * ctx + self.d2 * bs + self.d3 * ctx + self.d4
        return max(0.0001, float(pred)) * 1000.0


# --------------------------------------------------------------------------- #
# 机器号推断
# --------------------------------------------------------------------------- #
def infer_machine_id(ip_or_host: Optional[str], machine_map: Optional[Dict[str, str]] = None) -> Optional[str]:
    """从 IP / hostname 推断机器 profile 目录名（如 "169"）。

    优先级：
      1. ``machine_map`` 显式映射命中（如 {"172.18.0.169": "169"}）；
      2. IP 末段（"172.18.0.169" -> "169"）；
      3. hostname 末段（"gpu-169" / "169" -> "169"，按下划线/短横切分取最后一段）。
    无法推断返回 None。
    """
    if not ip_or_host:
        return None
    text = str(ip_or_host).strip()
    if not text:
        return None

    if machine_map:
        if text in machine_map:
            mapped = str(machine_map[text]).strip()
            if mapped:
                return mapped
        # 也支持用 IP 末段作为 key 的映射
        tail = text.split(".")[-1]
        if tail in machine_map:
            mapped = str(machine_map[tail]).strip()
            if mapped:
                return mapped

    # IP 末段
    if "." in text:
        tail = text.split(".")[-1]
        if tail:
            return tail
    # hostname 末段
    return text.split("_")[-1].split("-")[-1] or None


# --------------------------------------------------------------------------- #
# ProfileStore：按机器加载、进程内缓存
# --------------------------------------------------------------------------- #
class ProfileStore:
    """进程内共享的机器级 profile 加载器（线程/协程安全靠 GIL + 不可变缓存）。"""

    def __init__(
        self,
        root: str = "profile/controller",
        machine_map: Optional[Dict[str, str]] = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        # 归一化 machine_map：兼容 plain dict 与项目的 Config 包装对象
        self.machine_map: Dict[str, str] = _normalize_dict(machine_map)
        # 解析 root：绝对路径直接用，否则相对项目根
        root_path = Path(root)
        self.root: Path = root_path if root_path.is_absolute() else (PROJECT_ROOT / root_path)

        # 缓存：machine_id -> profile；None 表示已确认缺失，避免重复读盘
        self._ttft: Dict[str, Optional[TTFTProfile]] = {}
        self._tpot: Dict[str, Optional[TPOTProfile]] = {}

        if not self.root.is_dir():
            logger.warning("ProfileStore root 不存在，预测将全部走 fallback: %s", self.root)

    # ---- 配置构造（兼容 dict / 带属性的配置对象） ----
    @classmethod
    def from_config(cls, cfg: Any) -> "ProfileStore":
        """从配置（dict 或带属性的对象）构造 ProfileStore。"""
        if cfg is None:
            return cls(enabled=False)
        enabled = _cfg_get(cfg, "enabled", True)
        root = _cfg_get(cfg, "root", "profile/controller")
        machine_map = _cfg_get(cfg, "machine_map", {}) or {}
        return cls(root=root, machine_map=machine_map, enabled=bool(enabled))

    # ---- 路径 ----
    def _profile_path(self, machine_id: str, kind: str) -> Path:
        sub = "TTFT_predictor" if kind == "ttft" else "TPOT_predictor"
        name = "prefill_ttft_regressor" if kind == "ttft" else "decode_tpot_regressor"
        return self.root / f"profile_{machine_id}" / sub / "artifacts" / name

    # ---- 单模型加载（json 优先，pkl 回退） ----
    def _load_coeffs(self, machine_id: str, kind: str) -> Optional[Dict[str, float]]:
        base = self._profile_path(machine_id, kind)
        json_path = base.with_name("coeffs.json")
        # 1) 优先 coeffs.json
        if json_path.is_file():
            try:
                with json_path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                coeffs = data.get("coeffs") if isinstance(data, dict) else None
                if isinstance(coeffs, dict) and coeffs:
                    return {k: float(v) for k, v in coeffs.items()}
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取 coeffs.json 失败 %s: %s", json_path, exc)
        # 2) 回退 pkl（仅取 coeffs，屏蔽 sklearn 版本 warning）
        pkl_path = base.with_suffix(".pkl")
        if pkl_path.is_file():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with pkl_path.open("rb") as fh:
                        state = pickle.load(fh)
                coeffs = state.get("coeffs") if isinstance(state, dict) else None
                if isinstance(coeffs, dict) and coeffs:
                    return {k: float(v) for k, v in coeffs.items()}
            except Exception as exc:  # noqa: BLE001
                logger.warning("读取 pkl 失败 %s: %s", pkl_path, exc)
        return None

    # ---- 对外取数 ----
    def get_ttft(self, machine_id: Optional[str]) -> Optional[TTFTProfile]:
        if not self.enabled or not machine_id:
            return None
        mid = str(machine_id).strip()
        if not mid:
            return None
        if mid in self._ttft:
            return self._ttft[mid]
        coeffs = self._load_coeffs(mid, "ttft")
        profile: Optional[TTFTProfile] = None
        if coeffs and "tokens" in coeffs and "d" in coeffs:
            profile = TTFTProfile(coeffs["tokens"], coeffs["d"])
        else:
            logger.info("TTFT profile 缺失或字段不全，machine_id=%s 将走 fallback", mid)
        self._ttft[mid] = profile
        return profile

    def get_tpot(self, machine_id: Optional[str]) -> Optional[TPOTProfile]:
        if not self.enabled or not machine_id:
            return None
        mid = str(machine_id).strip()
        if not mid:
            return None
        if mid in self._tpot:
            return self._tpot[mid]
        coeffs = self._load_coeffs(mid, "tpot")
        profile: Optional[TPOTProfile] = None
        if coeffs and all(k in coeffs for k in ("d1", "d2", "d3", "d4")):
            profile = TPOTProfile(coeffs["d1"], coeffs["d2"], coeffs["d3"], coeffs["d4"])
        else:
            logger.info("TPOT profile 缺失或字段不全，machine_id=%s 将走 fallback", mid)
        self._tpot[mid] = profile
        return profile

    # ---- 便捷：给一个 IP/hostname，直接返回 profile ----
    def get_ttft_by_ip(self, ip_or_host: Optional[str]) -> Optional[TTFTProfile]:
        return self.get_ttft(infer_machine_id(ip_or_host, self.machine_map))

    def get_tpot_by_ip(self, ip_or_host: Optional[str]) -> Optional[TPOTProfile]:
        return self.get_tpot(infer_machine_id(ip_or_host, self.machine_map))


# --------------------------------------------------------------------------- #
# 内部辅助
# --------------------------------------------------------------------------- #
def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    """兼容 dict 与带属性对象的取值。"""
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _normalize_dict(value: Any) -> Dict[str, str]:
    """把 machine_map 规范化为 plain dict[str,str]。

    兼容：plain dict、项目的 Config 包装对象（嵌套 dict 存在 ``_data`` 属性）、
    None / 其它类型（返回空 dict）。
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    data = getattr(value, "_data", None)
    if isinstance(data, dict):
        return {str(k): str(v) for k, v in data.items()}
    return {}
