"""
gateway/prefill/dispatch.py
===========================
所有 Prefill 二级算法共用的 pending / lease / dispatcher。

非 SLO 算法按 IMMEDIATE 逐请求 select；SLO-aware 在锁外运行纯 PSO planner，
再按 FULL_OR_IDLE_WAIT 提交队首 batch_order=1 的计划。只有真实派发时才向
Ledger 登记 prefill_inflight，handler 读取完 Prefill 响应后 complete/release。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from gateway.prefill.scheduler.slo_aware_prefill import PlanningRequest
from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.task import PrefillTask

logger = logging.getLogger(__name__)


class DispatchError(RuntimeError):
    """排队、规划或派发失败，调用方应结束请求而不是继续转发。"""


@dataclass
class DispatchLease:
    task: PrefillTask
    instance: InstanceInfo
    handle_id: int
    dispatch_group_id: int
    metadata: Dict[str, Any]
    completed: bool = False


@dataclass
class _PendingEntry:
    task: PrefillTask
    waiter: asyncio.Future
    state: str = "pending"
    # waiter 已完成但 submit 尚未恢复时若发生取消，仍可通过该句柄释放 inflight。
    lease: Optional[DispatchLease] = None


class PrefillDispatcher:
    """单 worker 串行规划/派发，scheduler 热切换由 coordination lock 协调。"""

    SLO_ALGORITHMS = frozenset({"slo_aware_prefill", "slo_balance"})

    def __init__(self, store, scheduler, heartbeat_timeout: float):
        self.store = store
        self.scheduler = scheduler
        self.heartbeat_timeout = float(heartbeat_timeout)
        self._pending: Dict[int, _PendingEntry] = {}
        self._last_plan: Dict[int, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self._coordination_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._worker: Optional[asyncio.Task] = None
        self._closed = False
        self._dispatch_group_seq = 0

    async def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._closed = False
            self._worker = asyncio.create_task(self._run(), name="prefill-dispatcher")

    async def stop(self) -> None:
        self._closed = True
        self._wake.set()
        worker = self._worker
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            self._worker = None
        async with self._lock:
            entries = list(self._pending.values())
            self._pending.clear()
            self._last_plan.clear()
        for entry in entries:
            entry.state = "cancelled"
            entry.task.dispatch_status = "cancelled"
            if not entry.waiter.done():
                entry.waiter.set_exception(DispatchError("Prefill dispatcher 已关闭"))

    async def submit(self, task: PrefillTask) -> DispatchLease:
        """请求进入统一 pending；取消等待不会留下预约或悬挂 Future。"""
        await self.start()
        loop = asyncio.get_running_loop()
        entry = _PendingEntry(task=task, waiter=loop.create_future())
        async with self._lock:
            if self._closed:
                raise DispatchError("Prefill dispatcher 已关闭")
            if task.task_id in self._pending:
                raise DispatchError(f"重复的 Prefill task_id: {task.task_id}")
            task.dispatch_status = "pending"
            task.batch_order = 0
            task.ready_to_dispatch = False
            self._pending[task.task_id] = entry
        self._wake.set()
        try:
            return await entry.waiter
        except asyncio.CancelledError:
            await self.cancel(task.task_id)
            # 派发线程可能已登记账本并生成 lease，但取消先于调用方拿到返回值。
            # 此时 pending 已移除，仅 cancel 不够，必须按 entry 中保存的 lease 回滚。
            if entry.lease is not None:
                await self.complete(entry.lease, failed=True)
            raise

    async def cancel(self, task_id: int) -> None:
        async with self._lock:
            entry = self._pending.pop(int(task_id), None)
            self._last_plan.pop(int(task_id), None)
        if entry is not None:
            entry.state = "cancelled"
            entry.task.dispatch_status = "cancelled"
            if not entry.waiter.done():
                entry.waiter.cancel()
        self._wake.set()

    async def complete(self, lease: DispatchLease, failed: bool = False) -> None:
        """Prefill 实际响应结束后释放 inflight；重复完成安全幂等。"""
        if lease is None or lease.completed:
            return
        lease.completed = True
        self.store.release_instance_sync(lease.handle_id)
        lease.task.dispatch_status = "failed" if failed else "completed"
        self._wake.set()

    def notify_instances_changed(self) -> None:
        self._wake.set()

    async def switch(self, name: str) -> Dict[str, Any]:
        """切换成功才废弃未派发计划；失败时 pending 和旧计划完全保留。"""
        async with self._coordination_lock:
            result = await self.scheduler.switch(name)
            async with self._lock:
                self._last_plan.clear()
                for entry in self._pending.values():
                    task = entry.task
                    task.batch_order = 0
                    task.schedule_id = None
                    task.prefill_instance_id = None
                    task.ready_to_dispatch = False
            self._wake.set()
            return result

    async def status(self) -> Dict[str, Any]:
        async with self._lock:
            return {
                "pending": len(self._pending),
                "planned": sum(1 for entry in self._pending.values() if entry.task.batch_order > 0),
                "closed": self._closed,
            }

    async def _run(self) -> None:
        while not self._closed:
            await self._wake.wait()
            self._wake.clear()
            if self._closed:
                break
            try:
                await self._process_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("Prefill dispatcher 处理失败")
                await self._fail_pending(exc)

    async def _fail_pending(self, exc: Exception) -> None:
        async with self._lock:
            entries = list(self._pending.values())
            self._pending.clear()
            self._last_plan.clear()
        for entry in entries:
            entry.state = "failed"
            entry.task.dispatch_status = "failed"
            if not entry.waiter.done():
                entry.waiter.set_exception(DispatchError(str(exc)))

    async def _process_once(self) -> None:
        snapshot = await self.scheduler.snapshot()
        instances = await self.store.get_alive_instances(self.heartbeat_timeout)
        async with self._lock:
            if not self._pending:
                return
            entries = list(self._pending.values()) if instances else []
        if not instances:
            # 所有实例在 pending 期间下线时显式结束等待，不能留下永久悬挂的 Future。
            await self._fail_pending(DispatchError("没有可用 Prefill 实例"))
            return

        if snapshot["name"] not in self.SLO_ALGORITHMS:
            async with self._coordination_lock:
                # IMMEDIATE：沿用原同步 select，但 inflight 登记仍统一在这里完成。
                for entry in entries:
                    if self._closed:
                        return
                    async with self._lock:
                        if self._pending.get(entry.task.task_id) is not entry:
                            continue
                    chosen = await self.scheduler.schedule(entry.task, instances)
                    if chosen is None:
                        await self._fail_pending(DispatchError("没有可用 Prefill 实例"))
                        return
                    async with self._lock:
                        if self._pending.get(entry.task.task_id) is entry:
                            self._dispatch_groups_locked([[(entry, chosen)]], planned=False)
            return

        planning_requests = [
            PlanningRequest(
                task_id=entry.task.task_id,
                arrival_time=entry.task.arrival_time,
                prompt_tokens=max(1, int(entry.task.prompt_tokens)),
                slo_ttft_ms=float(entry.task.slo_ttft_ms),
            )
            for entry in entries
        ]
        last_plan = dict(self._last_plan)
        inflight = self.store.reservation_details_sync("prefill_inflight")
        instance_ids = {inst.instance_id for inst in instances}

        # PSO 不持 dispatcher/scheduler/store 锁，也不阻塞事件循环。
        plans = await asyncio.to_thread(
            snapshot["algorithm"].plan,
            planning_requests,
            last_plan,
            inflight,
            instances,
            time.time(),
        )
        if self._closed:
            return

        async with self._coordination_lock:
            fresh_instances = await self.store.get_alive_instances(self.heartbeat_timeout)
            fresh_ids = {inst.instance_id for inst in fresh_instances}
            valid = await self.scheduler.validate_snapshot(snapshot["generation"], snapshot["name"])
            if not valid or fresh_ids != instance_ids:
                self._wake.set()
                return
            instance_by_id = {inst.instance_id: inst for inst in fresh_instances}
            async with self._lock:
                applicable = {
                    task_id: plan for task_id, plan in plans.items()
                    if task_id in self._pending
                }
                if not applicable:
                    return
                for task_id, plan in applicable.items():
                    task = self._pending[task_id].task
                    for key, value in plan.items():
                        setattr(task, key, value)
                    # planner 使用通用 instance_id；dispatcher 的队首分组字段与其显式衔接。
                    task.prefill_instance_id = int(plan["instance_id"])
                self._last_plan = applicable
                self._pending = dict(sorted(
                    self._pending.items(),
                    key=lambda item: (
                        item[1].task.batch_order if item[1].task.batch_order > 0 else 9999,
                        item[1].task.plan_position,
                        item[1].task.arrival_time,
                    ),
                ))
                groups = self._front_dispatch_groups_locked(instance_by_id)
                if groups:
                    self._dispatch_groups_locked(groups, planned=True)
                if self._pending:
                    # 有真实派发后需要重排剩余批；未派发时这次唤醒会在下轮稳定等待。
                    if groups:
                        self._wake.set()

    def _front_dispatch_groups_locked(self, instance_by_id):
        """仅检查队首 order=1，按实例独立决定满批/idle/watermark。"""
        if not self._pending:
            return []
        entries = list(self._pending.values())
        if entries[0].task.batch_order != 1:
            return []
        front = []
        for entry in entries:
            if entry.task.batch_order != 1:
                break
            front.append(entry)

        grouped = defaultdict(list)
        for entry in front:
            grouped[entry.task.prefill_instance_id].append(entry)
        dispatch_groups = []
        for instance_id, group in grouped.items():
            instance = instance_by_id.get(instance_id)
            if instance is None:
                continue
            ready = all(entry.task.ready_to_dispatch for entry in group)
            tokens = sum(max(1, int(entry.task.prompt_tokens)) for entry in group)
            group_is_full = any(entry.task.batch_is_full for entry in group) or tokens >= 4096
            inflight_tokens = self.store.reserved_units_sync(instance_id, "prefill_inflight")
            instance_busy = inflight_tokens > 0
            can_dispatch = ready and (
                group_is_full or not instance_busy or inflight_tokens < 4096
            )
            if can_dispatch:
                dispatch_groups.append([(entry, instance) for entry in group])
        return dispatch_groups

    def _dispatch_groups_locked(self, groups, planned: bool) -> None:
        """同步提交账本和 waiter；任一步失败都先回滚本组已登记记录。"""
        for group in groups:
            group = [item for item in group if self._pending.get(item[0].task.task_id) is item[0]]
            if not group:
                continue
            self._dispatch_group_seq += 1
            group_id = self._dispatch_group_seq
            sent_time = time.time()
            reserved = []
            leases = []
            try:
                for request_order, (entry, instance) in enumerate(group):
                    task = entry.task
                    planned_start = task.planned_start
                    planned_finish = task.planned_finish
                    planned_batch_finish = task.planned_batch_finish
                    duration = (
                        max(0.0, planned_finish - planned_start)
                        if planned_start is not None and planned_finish is not None else 0.0
                    )
                    batch_duration = (
                        max(0.0, planned_batch_finish - planned_start)
                        if planned_start is not None and planned_batch_finish is not None else duration
                    )
                    metadata = {
                        "request_id": str(task.task_id),
                        "prompt_tokens": max(1, int(task.prompt_tokens)),
                        "dispatch_group_id": group_id,
                        "sent_time": sent_time,
                        "request_order": request_order,
                        "schedule_id": task.schedule_id,
                        "planned_start": planned_start,
                        "planned_finish": planned_finish,
                        "planned_batch_order": task.planned_batch_order,
                        "planned_step_order": task.planned_step_order,
                        "dispatch_predicted_finish": sent_time + duration,
                        "dispatch_batch_predicted_finish": sent_time + batch_duration,
                        "dispatch_policy": "FULL_OR_IDLE_WAIT" if planned else "IMMEDIATE",
                    }
                    handle = self.store.reserve_instance_sync(
                        instance.instance_id,
                        max(1, int(task.prompt_tokens)),
                        kind="prefill_inflight",
                        request_id=str(task.task_id),
                        metadata=metadata,
                    )
                    reserved.append(handle)
                    leases.append((entry, instance, handle, metadata))
            except Exception:
                for handle in reserved:
                    self.store.release_instance_sync(handle)
                raise

            for entry, instance, handle, metadata in leases:
                task = entry.task
                task.prefill_instance_id = instance.instance_id
                task.prefill_instance_ip = instance.ip
                task.prefill_instance_port = instance.port
                task.dispatch_status = "dispatched"
                entry.state = "dispatched"
                self._pending.pop(task.task_id, None)
                lease = DispatchLease(
                    task=task,
                    instance=instance,
                    handle_id=handle,
                    dispatch_group_id=group_id,
                    metadata=metadata,
                )
                entry.lease = lease
                if not entry.waiter.done():
                    entry.waiter.set_result(lease)
            logger.info(
                "Prefill 派发 group=%s instance=%s size=%d tokens=%d policy=%s",
                group_id,
                group[0][1].instance_id,
                len(group),
                sum(max(1, int(entry.task.prompt_tokens)) for entry, _ in group),
                "FULL_OR_IDLE_WAIT" if planned else "IMMEDIATE",
            )
