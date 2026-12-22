"""
common/scheduling/adaptive.py
=============================
二级调度自动策略切换控制器（通用组件，当前接入 Prefill 网关）。

职责边界：
- 只负责判断"什么时候该换算法"，不参与派发、不感知实例、不改请求生命周期。
- 采样由调用方提供（主系统当前使用 Decode 首个 chunk 的真实 TTFT）。
- 真正切换仍走 GatewayScheduler/dispatcher.switch()，沿用其锁与 generation 语义。

切换规则（语义对齐 PDSchedule，并做安全收敛）：
- 只在 base_algorithm 与 optimized_algorithm 两个算法之间翻转；
- 当前算法不属于这两者时完全不干预（例如人工已切到 jsq），保证人工优先；
- 高违规：违规率 > violation_threshold 时 base -> optimized；
- 低违规：违规率 < recovery_threshold 时 optimized -> base；
- 两者之间是死区，避免在阈值附近反复抖动；
- 切换成功后清空窗口，用新策略重新观察；
- 两次切换之间有最小冷却时间，避免切换失败后重试风暴。
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

logger = logging.getLogger(__name__)


class AdaptiveSwitchController:
    """基于 SLO 违规率的二级调度自动切换控制器。

    参数中的 ``switcher`` 可以是网关的 PrefillDispatcher，也可以是调度器本身；
    只需提供 ``async switch(name)``，并能通过 ``current_algorithm`` 或
    ``scheduler.current_algorithm`` 读到当前算法名。
    """

    def __init__(
        self,
        switcher,
        *,
        base_algorithm: str,
        optimized_algorithm: str,
        enabled: bool = False,
        window_size: int = 20,
        min_samples: int = 10,
        violation_threshold: float = 0.1,
        recovery_threshold: float = 0.05,
        min_interval_s: float = 5.0,
    ) -> None:
        self._switcher = switcher
        self.base_algorithm = str(base_algorithm)
        self.optimized_algorithm = str(optimized_algorithm)
        self.enabled = bool(enabled)
        self.window_size = max(1, int(window_size))
        self.min_samples = max(1, int(min_samples))
        self.violation_threshold = float(violation_threshold)
        self.recovery_threshold = float(recovery_threshold)
        self.min_interval_s = max(0.0, float(min_interval_s))

        # 回切阈值必须小于切换阈值，否则双阈值滞回失效
        if self.recovery_threshold >= self.violation_threshold:
            self.recovery_threshold = self.violation_threshold / 2.0

        # base 与 optimized 相同则没有可切换的目标，直接禁用并提示
        if self.base_algorithm == self.optimized_algorithm:
            if self.enabled:
                logger.warning(
                    "自适应切换已禁用：base 与 optimized 算法相同 (%s)",
                    self.base_algorithm,
                )
            self.enabled = False

        self._window: Deque[bool] = deque(maxlen=self.window_size)
        self._lock = threading.Lock()
        self._switching = False
        self._last_switch_at = 0.0
        self._last_violation_rate: Optional[float] = None
        self._history: Deque[Dict[str, Any]] = deque(maxlen=20)
        self._total_samples = 0
        self._total_violations = 0

    # ------------------------------------------------------------------ 对外接口

    def feed(self, ttft_ms: float, slo_ttft_ms: float) -> Optional[str]:
        """记录一次真实 TTFT；返回需要切换到的算法名，None 表示无需动作。

        该方法是纯同步判定，不做任何 IO，便于单测覆盖。
        调用方拿到非空返回值后调用 ``await apply(target)`` 执行切换。
        """
        if not self.enabled:
            return None
        try:
            ttft = float(ttft_ms)
            slo = float(slo_ttft_ms)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(ttft) and math.isfinite(slo)) or slo <= 0:
            return None

        violated = ttft > slo
        with self._lock:
            self._window.append(violated)
            self._total_samples += 1
            if violated:
                self._total_violations += 1

            # 样本不足时不判断，避免启动阶段误切
            if len(self._window) < self.min_samples:
                return None

            rate = sum(self._window) / len(self._window)
            self._last_violation_rate = rate
            current = self._current_algorithm()

            # 人工切到其它算法时不干预，保持人工操作优先
            if current not in (self.base_algorithm, self.optimized_algorithm):
                return None
            # 正在切换或仍在冷却期内，不重复触发
            if self._switching:
                return None
            if time.monotonic() - self._last_switch_at < self.min_interval_s:
                return None

            if current == self.base_algorithm and rate > self.violation_threshold:
                return self.optimized_algorithm
            if current == self.optimized_algorithm and rate < self.recovery_threshold:
                return self.base_algorithm
            return None

    async def apply(self, target: str) -> bool:
        """执行一次切换；失败时保留原算法并记录，不向上抛异常。"""
        if not self.enabled:
            return False
        if self._switching:
            return False
        self._switching = True

        with self._lock:
            source = self._current_algorithm()
            rate = self._last_violation_rate
            count = len(self._window)

        record: Dict[str, Any] = {
            "time": time.time(),
            "from": source,
            "to": target,
            "violation_rate": rate,
            "samples": count,
            "success": False,
            "error": None,
        }
        try:
            await self._switcher.switch(target)
            record["success"] = True
            logger.info(
                "自适应调度切换成功: %s -> %s (违规率=%.3f, 样本=%d)",
                source, target, rate or 0.0, count,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - 切换失败不能影响请求转发
            record["error"] = str(exc)
            logger.warning(
                "自适应调度切换失败: %s -> %s，保留原算法: %s",
                source, target, exc,
            )
            return False
        finally:
            self._switching = False
            # 无论成功失败都进入冷却，避免失败时每个请求都触发一次重试
            self._last_switch_at = time.monotonic()
            with self._lock:
                self._history.append(record)
                if record["success"]:
                    # 切换成功后清空窗口，用新策略重新累计样本
                    self._window.clear()
                    self._last_violation_rate = None

    def set_enabled(self, enabled: bool) -> None:
        """运行时启停；变更时清空窗口，避免用旧策略的样本判断新状态。"""
        self.enabled = bool(enabled)
        logger.info("自适应调度已%s", "启用" if self.enabled else "停用")
        with self._lock:
            self._window.clear()
            self._last_violation_rate = None

    def status(self) -> Dict[str, Any]:
        """返回窗口、阈值、冷却与切换历史，供管理接口展示。"""
        with self._lock:
            window = list(self._window)
            rate = self._last_violation_rate
            history = [dict(item) for item in self._history]
            switching = self._switching
        return {
            "enabled": self.enabled,
            "current_algorithm": self._current_algorithm(),
            "base_algorithm": self.base_algorithm,
            "optimized_algorithm": self.optimized_algorithm,
            "window": {
                "size": len(window),
                "capacity": self.window_size,
                "min_samples": self.min_samples,
                "violations": sum(1 for item in window if item),
                "violation_rate": rate,
            },
            "thresholds": {
                "violation": self.violation_threshold,
                "recovery": self.recovery_threshold,
            },
            "cooldown_s": self.min_interval_s,
            "switching": switching,
            "total_samples": self._total_samples,
            "total_violations": self._total_violations,
            "history": history,
        }

    # ------------------------------------------------------------------ 内部辅助

    def _current_algorithm(self) -> str:
        """兼容 switcher 为 dispatcher 或 scheduler 两种情况。"""
        target = getattr(self._switcher, "scheduler", self._switcher)
        return str(getattr(target, "current_algorithm", "") or "")


def build_adaptive_controller(switcher, cfg) -> AdaptiveSwitchController:
    """从配置的 slo 段构造控制器，所有键均可选，缺省即关闭。"""
    from common.scheduling import algo_helpers as H

    slo = getattr(cfg, "slo", None) if not isinstance(cfg, dict) else cfg.get("slo")
    default_algo = str(H.cfg_get(H.cfg_get(cfg, "scheduler", None), "default_algorithm", "round_robin"))
    return AdaptiveSwitchController(
        switcher,
        base_algorithm=str(H.cfg_get(slo, "adaptive_base_algorithm", "round_robin")),
        optimized_algorithm=str(H.cfg_get(slo, "adaptive_optimized_algorithm", default_algo)),
        enabled=bool(H.cfg_get(slo, "adaptive_enabled", False)),
        window_size=int(H.cfg_get(slo, "adaptive_window", 20)),
        min_samples=int(H.cfg_get(slo, "adaptive_min_samples", 10)),
        violation_threshold=float(H.cfg_get(slo, "adaptive_violation_threshold", 0.1)),
        recovery_threshold=float(H.cfg_get(slo, "adaptive_recovery_threshold", 0.05)),
        min_interval_s=float(H.cfg_get(slo, "adaptive_min_interval_s", 5.0)),
    )
