# controller/StoreService.py
import asyncio
from typing import Dict, List, Optional, Tuple
from controller.store.task import SchedulingTask
from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState

class Store:
    def __init__(self, max_tasks: int):
        self.max_tasks = max_tasks
        self.tasks: Dict[int, SchedulingTask] = {}
        self.task_order: List[int] = []          # 按插入顺序存放 task_id，用于删除最早
        self.pools: Dict[int, PoolInfo] = {}
        self.networks: Dict[Tuple[int, int], PoolNetworkState] = {}  # (prefill_id, decode_id) -> state
        self.pool_history: Dict[int, List[Dict]] = {}  # 池状态历史时序数据（用于 UI 曲线图）
        self.max_history = 60  # 每个池保留最近 60 个数据点
        self.lock = asyncio.Lock()

    # ---------- 任务管理 ----------
    async def add_task(self, task: SchedulingTask):
        async with self.lock:
            if len(self.tasks) >= self.max_tasks:
                oldest_id = self.task_order.pop(0)
                del self.tasks[oldest_id]
            self.tasks[task.task_id] = task
            self.task_order.append(task.task_id)

    async def get_task(self, task_id: int) -> Optional[SchedulingTask]:
        async with self.lock:
            return self.tasks.get(task_id)

    async def get_all_tasks(self) -> List[SchedulingTask]:
        async with self.lock:
            return list(self.tasks.values())

    async def get_tasks_page(self, page: int, page_size: int):
        """分页获取任务（按插入时间倒序，最新在前）。返回 (tasks, total)"""
        async with self.lock:
            total = len(self.tasks)
            if total == 0 or page < 1 or page_size < 1:
                return [], total
            start = (page - 1) * page_size
            if start >= total:
                return [], total
            ids = list(reversed(self.task_order))[start:start + page_size]
            return [self.tasks[tid] for tid in ids], total

    async def get_task_by_identifier(self, identifier_hex: str, user_ip: str) -> Optional[SchedulingTask]:
        async with self.lock:
            for tid in reversed(self.task_order):
                task = self.tasks[tid]
                if task.identifier_hex == identifier_hex and task.user_ip == user_ip:
                    return task
            return None

    # ---------- 池管理 ----------
    async def add_pool(self, pool: PoolInfo):
        async with self.lock:
            self.pools[pool.pool_id] = pool

    async def remove_pool(self, pool_id: int):
        async with self.lock:
            if pool_id in self.pools:
                del self.pools[pool_id]
            self.pool_history.pop(pool_id, None)
            to_remove = [key for key in self.networks if key[0] == pool_id or key[1] == pool_id]
            for key in to_remove:
                del self.networks[key]

    async def get_pool(self, pool_id: int) -> Optional[PoolInfo]:
        async with self.lock:
            return self.pools.get(pool_id)

    async def get_pools_by_type(self, pool_type: PoolType) -> List[PoolInfo]:
        async with self.lock:
            return [p for p in self.pools.values() if p.pool_type == pool_type]

    async def update_pool(self, pool: PoolInfo):
        async with self.lock:
            if pool.pool_id in self.pools:
                self.pools[pool.pool_id] = pool
                # 记录历史时序数据（用于 UI 曲线图）
                hist = self.pool_history.setdefault(pool.pool_id, [])
                hist.append({
                    "timestamp": pool.last_heartbeat,
                    "compute_load": pool.compute_load,
                    "nic_load": pool.nic_load,
                    "nic_bandwidth": pool.nic_bandwidth,
                    "instance_count": pool.instance_count,
                })
                if len(hist) > self.max_history:
                    self.pool_history[pool.pool_id] = hist[-self.max_history:]

    async def get_all_pools(self) -> List[PoolInfo]:
        async with self.lock:
            return list(self.pools.values())

    async def get_pool_history(self, pool_id: int) -> List[Dict]:
        async with self.lock:
            return list(self.pool_history.get(pool_id, []))

    # ---------- 网络状态管理 ----------
    async def add_network_state(self, state: PoolNetworkState):
        async with self.lock:
            self.networks[(state.prefill_pool_id, state.decode_pool_id)] = state

    async def remove_network_state(self, prefill_id: int, decode_id: int):
        async with self.lock:
            key = (prefill_id, decode_id)
            if key in self.networks:
                del self.networks[key]

    async def get_network_state(self, prefill_id: int, decode_id: int) -> Optional[PoolNetworkState]:
        async with self.lock:
            return self.networks.get((prefill_id, decode_id))

    async def get_all_network_states(self) -> Dict[Tuple[int, int], PoolNetworkState]:
        """返回网络状态字典的副本，供调度算法使用"""
        async with self.lock:
            return self.networks.copy()