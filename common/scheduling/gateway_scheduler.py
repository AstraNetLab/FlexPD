"""
common/scheduling/gateway_scheduler.py
======================================
网关实例级调度器的共享基类，两侧（prefill / decode）网关通过子类化指定
``MODULE_PATH`` 复用同一套：算法加载 + configure 注入 + 并发安全的热切换 / 状态查询。

特性：
  * 启动加载失败自动回退 ``round_robin``（不中断服务）；
  * ``configure`` 注入：把 store / profile / slo 配置传给支持 configure 的算法
    （jsq / slo_aware_* 等）；不支持 configure 的算法（round_robin）不受影响；
  * ``switch`` 与 ``schedule`` 用同一把 asyncio.Lock 互斥，切换失败保留原算法；
  * ``status`` / ``available_algorithms`` 提供运行时观测与可切换列表。
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import pkgutil
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class GatewayScheduler:
    # 子类覆盖：如 "gateway.prefill.scheduler"
    MODULE_PATH: str = ""

    def __init__(self, store, module_path: str, algorithm_name: str,
                 algorithm_config: Optional[Dict[str, Any]] = None):
        self.store = store
        self.module_path = module_path or self.MODULE_PATH
        # 算法配置：期望是形如 {"profile": ..., "slo": ...} 的 dict；
        # store 由基类统一注入，无需调用方传入。
        self._algorithm_config: Dict[str, Any] = dict(algorithm_config) if algorithm_config else {}
        self._lock = asyncio.Lock()
        self.current_algorithm: str = algorithm_name
        self.algorithm = self._load_algorithm(algorithm_name, strict=False)
        # 仅在热切换成功后递增；Prefill 用它拒绝计算期间已经过期的计划。
        self._generation = 0

    # ---------- 配置 ----------
    def _make_config(self) -> Dict[str, Any]:
        """构造传给 algorithm.configure 的配置（确保含 store）。"""
        cfg = dict(self._algorithm_config)
        cfg["store"] = self.store
        return cfg

    # ---------- 加载 ----------
    def _load_algorithm(self, name: str, strict: bool = False):
        try:
            module = importlib.import_module(f"{self.module_path}.{name}")
            algorithm = module.Algorithm()
        except Exception as exc:
            if strict:
                raise RuntimeError(f"无法加载网关调度器 {name}: {exc}") from exc
            logger.error("加载网关调度器 %s 失败，回退 round_robin: %s", name, exc)
            module = importlib.import_module(f"{self.module_path}.round_robin")
            algorithm = module.Algorithm()
            self.current_algorithm = "round_robin"
        # 注入配置（算法不支持 configure 则跳过）
        if hasattr(algorithm, "configure"):
            try:
                algorithm.configure(self._make_config())
            except Exception as exc:  # noqa: BLE001
                logger.warning("调度器 %s configure 失败，使用默认参数: %s", name, exc)
        return algorithm

    # ---------- 调度 ----------
    async def schedule(self, task, instances):
        async with self._lock:
            return self.algorithm.select(instances, task)

    async def schedule_and_reserve(
        self,
        task,
        instances,
        *,
        kind: str,
        request_id: str,
        metadata: Dict[str, Any],
        units: float = 1.0,
    ):
        """在同一临界区内完成选择与详细登记，避免热切换丢失新 active。"""
        async with self._lock:
            chosen = self.algorithm.select(instances, task)
            if chosen is None:
                return None, None
            reserve_sync = getattr(self.store, "reserve_instance_sync", None)
            if reserve_sync is not None:
                handle = reserve_sync(
                    chosen.instance_id,
                    units,
                    kind=kind,
                    request_id=request_id,
                    metadata=metadata,
                )
            else:
                handle = await self.store.reserve_instance(
                    chosen.instance_id,
                    units,
                    kind=kind,
                    request_id=request_id,
                    metadata=metadata,
                )
            return chosen, handle

    async def snapshot(self) -> Dict[str, Any]:
        """取得 planner 使用的算法快照；算法对象在切换后不会被原地修改。"""
        async with self._lock:
            return {
                "generation": self._generation,
                "name": self.current_algorithm,
                "algorithm": self.algorithm,
            }

    async def validate_snapshot(self, generation: int, name: str) -> bool:
        """提交计划前复核算法代次，失败切换不会使 generation 变化。"""
        async with self._lock:
            return generation == self._generation and name == self.current_algorithm

    # ---------- 热切换 ----------
    async def switch(self, name: str) -> Dict[str, Any]:
        """热切换调度器；失败时保留原调度器并抛出异常。"""
        async with self._lock:
            previous = self.current_algorithm
            try:
                new_algorithm = self._load_algorithm(name, strict=True)
            except Exception as exc:
                logger.error("切换调度器失败，保留原调度器 %s: %s", previous, exc)
                raise
            # 仅在新加载成功后才替换，保证失败时服务不中断
            self.algorithm = new_algorithm
            self.current_algorithm = name
            self._generation += 1
            logger.info("网关调度器切换成功: %s -> %s", previous, name)
            return {"previous": previous, "current": name, "generation": self._generation}

    # ---------- 状态 ----------
    def status(self) -> Dict[str, Any]:
        return {
            "current": self.current_algorithm,
            "generation": self._generation,
            "available": self.available_algorithms(),
        }

    def available_algorithms(self) -> List[str]:
        """列出 scheduler 包下所有可选算法（排除 __init__ 等）。"""
        try:
            pkg = importlib.import_module(self.module_path)
            names = []
            for mod in pkgutil.iter_modules(getattr(pkg, "__path__", [])):
                if not mod.name.startswith("_"):
                    names.append(mod.name)
            return sorted(names)
        except Exception as exc:  # noqa: BLE001
            logger.warning("枚举可用调度器失败: %s", exc)
            return [self.current_algorithm]
