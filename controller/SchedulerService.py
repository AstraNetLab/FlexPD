# controller/SchedulerService.py
import asyncio
import copy
import importlib
import logging
from dataclasses import asdict
from typing import Optional, Tuple

from controller.StoreService import Store
from controller.store.task import SchedulingTask
from controller.store.pool_info import PoolInfo, PoolType


HOT_SWITCH_ALGORITHMS = (
    "round_robin",
    "least_load",
    "max_capability",
    "pso_direct",
    "pairwise",
    "pairwisev2",
    "pairwisev3",
    "pointwise",
)

# 需要预加载模型权重的调度器：包结构一致，均导出配置类 / configure / shutdown
MODEL_ALGORITHMS = ("pairwise", "pairwisev2", "pairwisev3", "pointwise")


class Scheduler:
    def __init__(self, store: Store, algorithm_name: str, algorithm_config=None, profile_config=None):
        self.store = store
        self._lock = asyncio.Lock()
        # profile 配置（顶层 config.profile），供支持 profile 预测的规则算法（如 pso_direct）消费；
        # 模型算法（pairwise 系列）的 configure 签名为 (store, config)，不走这里。
        self._profile_config = profile_config
        self.name, self.module, self.algorithm = self._load_algorithm(algorithm_name)
        self.applied_config = copy.deepcopy(algorithm_config or {})
        if self.name != algorithm_name:
            self.applied_config = {}

    def _configure_profile_algorithm(self, name: str, algorithm) -> None:
        """对支持 profile 的规则算法注入 profile 配置（模型算法跳过，避免签名冲突）。"""
        if name in MODEL_ALGORITHMS:
            return
        if hasattr(algorithm, "configure"):
            try:
                algorithm.configure(self._profile_config)
            except Exception as exc:
                logging.warning("Algorithm %s configure(profile) failed, using defaults: %s", name, exc)

    def _load_algorithm(self, name: str, strict: bool = False):
        """加载算法；热切换严格报错，启动时回退到 round_robin。"""
        try:
            module = importlib.import_module(f"controller.scheduler.{name}")
            algorithm_class = getattr(module, "Algorithm")
            algorithm = algorithm_class()
            self._configure_profile_algorithm(name, algorithm)
            return name, module, algorithm
        except Exception as exc:
            if strict:
                raise RuntimeError(f"无法加载调度器 {name}: {exc}") from exc
            logging.error("Failed to load algorithm %s: %s, using fallback", name, exc)
            module = importlib.import_module("controller.scheduler.round_robin")
            return "round_robin", module, module.Algorithm()

    async def schedule(self, task: SchedulingTask) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        """获取池与网络状态并执行当前算法；与热切换互斥。"""
        async with self._lock:
            prefill_pools = await self.store.get_pools_by_type(PoolType.PREFILL)
            decode_pools = await self.store.get_pools_by_type(PoolType.DECODE)
            network_states = await self.store.get_all_network_states()
            return self.algorithm.select(prefill_pools, decode_pools, network_states, task)

    async def switch(self, name: str, algorithm_config=None) -> dict:
        """准备完成后原子切换；失败时保留当前算法和模型。"""
        if name not in HOT_SWITCH_ALGORITHMS:
            raise ValueError(
                f"调度器 {name} 不支持热切换；可选: {', '.join(HOT_SWITCH_ALGORITHMS)}"
            )

        async with self._lock:
            if self.name not in HOT_SWITCH_ALGORITHMS:
                raise RuntimeError(f"当前调度器 {self.name} 不支持热切换，请重启后更换")

            old_name = self.name
            old_module = self.module
            new_name, new_module, new_algorithm = self._load_algorithm(name, strict=True)
            applied_config = copy.deepcopy(algorithm_config or {})

            if name in MODEL_ALGORITHMS:
                # 各模型调度器包内自带配置类；优先取 CONFIG_CLASS，回退到 PairwiseConfig
                config_module = importlib.import_module(
                    f"controller.scheduler.{name}.config"
                )
                model_config_class = getattr(
                    config_module, "CONFIG_CLASS",
                    getattr(config_module, "PairwiseConfig", None),
                )
                if model_config_class is None:
                    raise RuntimeError(f"调度器 {name} 未导出配置类")
                model_config = model_config_class(**applied_config)
                # configure 使用两阶段发布，失败不会破坏正在服务的旧模型。
                new_module.configure(self.store, model_config)
                applied_config = asdict(model_config)

            self.name = new_name
            self.module = new_module
            self.algorithm = new_algorithm
            self.applied_config = applied_config

            # 同名模型调度器重载不能 shutdown，否则会清空刚发布的新模型。
            if old_name in MODEL_ALGORITHMS and old_name != name:
                try:
                    old_module.shutdown()
                except Exception:
                    logging.exception("Model scheduler shutdown after switch failed")

            logging.info("Scheduler switched: %s -> %s", old_name, name)
            return self._status_unlocked()

    def _status_unlocked(self) -> dict:
        return {
            "name": self.name,
            "applied_config": copy.deepcopy(self.applied_config),
            "hot_switch_algorithms": list(HOT_SWITCH_ALGORITHMS),
            "hot_switch_enabled": self.name in HOT_SWITCH_ALGORITHMS,
        }

    async def status(self) -> dict:
        async with self._lock:
            return self._status_unlocked()

    async def shutdown(self) -> None:
        """释放当前热切换算法的资源；训练型算法仍由原有 lifespan 清理。"""
        async with self._lock:
            if self.name in MODEL_ALGORITHMS:
                self.module.shutdown()
