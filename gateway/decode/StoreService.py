import asyncio
from typing import Dict, List, Optional
from gateway.decode.store.task import DecodeTask
from gateway.decode.store.instance_state import InstanceInfo
from common.scheduling import ReservationStoreMixin

class Store(ReservationStoreMixin):
    def __init__(self, max_tasks: int = 1000000):
        self.max_tasks = max_tasks
        self.tasks: Dict[int, DecodeTask] = {}
        self.task_order: List[int] = []
        self.instances: Dict[int, InstanceInfo] = {}
        self.instance_history: Dict[int, List[Dict]] = {}  # 实例状态历史时序数据（用于 UI 曲线图）
        self.max_history = 60  # 每个实例保留最近 60 个数据点
        self.lock = asyncio.Lock()
        self._init_ledger()  # 二级调度预约账本（reserve/release/reserved_units）

    # ---------- 任务管理 ----------
    async def add_task(self, task: DecodeTask):
        async with self.lock:
            if len(self.tasks) >= self.max_tasks:
                oldest_id = self.task_order.pop(0)
                del self.tasks[oldest_id]
            self.tasks[task.task_id] = task
            self.task_order.append(task.task_id)

    async def get_task(self, task_id: int) -> Optional[DecodeTask]:
        async with self.lock:
            return self.tasks.get(task_id)

    async def get_all_tasks(self) -> List[DecodeTask]:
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

    # ---------- 实例管理 ----------
    async def add_instance(self, instance: InstanceInfo):
        async with self.lock:
            self.instances[instance.instance_id] = instance

    async def remove_instance(self, instance_id: int):
        async with self.lock:
            if instance_id in self.instances:
                del self.instances[instance_id]
            self.instance_history.pop(instance_id, None)
            self.release_instance_records_sync(instance_id)

    async def get_instance(self, instance_id: int) -> Optional[InstanceInfo]:
        async with self.lock:
            return self.instances.get(instance_id)

    async def update_instance(self, instance: InstanceInfo):
        async with self.lock:
            if instance.instance_id in self.instances:
                self.instances[instance.instance_id] = instance
                # 记录历史时序数据（用于 UI 曲线图）
                hist = self.instance_history.setdefault(instance.instance_id, [])
                hist.append({
                    "timestamp": instance.last_heartbeat,
                    "prompt_tps": instance.prompt_tps,
                    "gen_tps": instance.gen_tps,
                    "kv_cache_usage": instance.kv_cache_usage,
                    "running_reqs": instance.running_reqs,
                    "waiting_reqs": instance.waiting_reqs,
                })
                if len(hist) > self.max_history:
                    self.instance_history[instance.instance_id] = hist[-self.max_history:]

    async def get_all_instances(self) -> List[InstanceInfo]:
        async with self.lock:
            return list(self.instances.values())

    async def get_alive_instances(self, heartbeat_timeout: float) -> List[InstanceInfo]:
        import time
        now = time.time()
        async with self.lock:
            return [inst for inst in self.instances.values() if now - inst.last_heartbeat <= heartbeat_timeout]

    async def get_instance_history(self, instance_id: int) -> List[Dict]:
        async with self.lock:
            return list(self.instance_history.get(instance_id, []))