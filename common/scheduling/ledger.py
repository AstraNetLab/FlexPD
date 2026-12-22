"""
common/scheduling/ledger.py
===========================
网关二级调度的统一 active / inflight 账本。

每条记录由 handle 唯一标识，同时保存实例、类型、请求号和调度元数据：
  * Decode 使用 ``decode_active``，覆盖整个生成流；
  * Prefill 使用 ``prefill_inflight``，仅在真实派发后登记，响应结束释放；
  * 旧的聚合预约接口保持不变，供 JSQ 等算法复用。

TTL 按“最近活动时间”清理空闲遗留记录；Decode 流有输出时 touch，避免长请求
仅因总寿命超过 TTL 而被误删。所有快照均深拷贝，调用方不能修改账本内部状态。
"""

from __future__ import annotations

import copy
import threading
import time
from typing import Any, Dict, List, Optional


class ReservationLedger:
    """线程安全的逐请求预约账本，handle 是生命周期主键。"""

    TTL_SECONDS: float = 240.0

    def __init__(self) -> None:
        self._handles: Dict[int, Dict[str, Any]] = {}
        self._next_handle: int = 1
        self._lock = threading.Lock()

    def reserve(
        self,
        instance_id: int,
        units: float = 1.0,
        *,
        kind: str = "reservation",
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """登记一条详细预约；未传新参数时与旧聚合预约行为一致。"""
        now = time.time()
        with self._lock:
            handle = self._next_handle
            self._next_handle += 1
            self._handles[handle] = {
                "instance_id": int(instance_id),
                "units": float(units),
                "kind": str(kind),
                "request_id": str(request_id) if request_id is not None else "",
                "metadata": copy.deepcopy(metadata or {}),
                "ts": now,
                "last_activity": now,
            }
            return handle

    def release(self, handle_id: int) -> None:
        """释放一笔预约；重复释放、已过期释放均安全忽略。"""
        with self._lock:
            self._handles.pop(int(handle_id), None)

    def release_for_instance(self, instance_id: int, kind: Optional[str] = None) -> None:
        """实例下线时清除其账本记录，防止失效实例残留负载。"""
        target = int(instance_id)
        with self._lock:
            stale = [
                handle for handle, record in self._handles.items()
                if record["instance_id"] == target
                and (kind is None or record["kind"] == kind)
            ]
            for handle in stale:
                self._handles.pop(handle, None)

    def touch(self, handle_id: int) -> None:
        """刷新最近活动时间；只延长空闲 TTL，不改变预约语义。"""
        with self._lock:
            record = self._handles.get(int(handle_id))
            if record is not None:
                record["last_activity"] = time.time()

    def reserved_units(self, instance_id: int, kind: Optional[str] = None) -> float:
        """查询实例累计预约量，可按类型过滤。"""
        target = int(instance_id)
        with self._lock:
            self._gc_locked()
            return sum(
                record["units"] for record in self._handles.values()
                if record["instance_id"] == target
                and (kind is None or record["kind"] == kind)
            )

    def snapshot(self, kind: Optional[str] = None) -> Dict[int, float]:
        """返回 ``{instance_id: reserved_units}`` 聚合快照。"""
        with self._lock:
            self._gc_locked()
            out: Dict[int, float] = {}
            for record in self._handles.values():
                if kind is not None and record["kind"] != kind:
                    continue
                iid = record["instance_id"]
                out[iid] = out.get(iid, 0.0) + record["units"]
            return out

    def detailed_snapshot(
        self,
        kind: Optional[str] = None,
        instance_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """返回逐请求只读快照，供 Decode 候选批与 Prefill PSO 使用。"""
        target = int(instance_id) if instance_id is not None else None
        with self._lock:
            self._gc_locked()
            result = []
            for handle, record in self._handles.items():
                if kind is not None and record["kind"] != kind:
                    continue
                if target is not None and record["instance_id"] != target:
                    continue
                item = copy.deepcopy(record)
                item["handle_id"] = handle
                result.append(item)
            return result

    def _gc_locked(self) -> None:
        """清理超过空闲 TTL 的记录（调用方必须持锁）。"""
        now = time.time()
        expired = [
            handle for handle, record in self._handles.items()
            if now - record["last_activity"] > self.TTL_SECONDS
        ]
        for handle in expired:
            self._handles.pop(handle, None)


class ReservationStoreMixin:
    """向网关 Store 注入统一账本；同步方法供调度临界区使用。"""

    def _init_ledger(self) -> None:
        self._reservation_ledger = ReservationLedger()

    def reserve_instance_sync(
        self,
        instance_id: int,
        units: float = 1.0,
        **kwargs: Any,
    ) -> int:
        return self._reservation_ledger.reserve(instance_id, units, **kwargs)

    def release_instance_sync(self, handle_id: int) -> None:
        self._reservation_ledger.release(handle_id)

    def touch_instance_sync(self, handle_id: int) -> None:
        self._reservation_ledger.touch(handle_id)

    def release_instance_records_sync(
        self,
        instance_id: int,
        kind: Optional[str] = None,
    ) -> None:
        self._reservation_ledger.release_for_instance(instance_id, kind)

    async def reserve_instance(
        self,
        instance_id: int,
        units: float = 1.0,
        **kwargs: Any,
    ) -> int:
        async with self.lock:
            return self.reserve_instance_sync(instance_id, units, **kwargs)

    async def release_instance(self, handle_id: int) -> None:
        async with self.lock:
            self.release_instance_sync(handle_id)

    async def touch_instance(self, handle_id: int) -> None:
        async with self.lock:
            self.touch_instance_sync(handle_id)

    async def reserved_units(self, instance_id: int, kind: Optional[str] = None) -> float:
        async with self.lock:
            return self._reservation_ledger.reserved_units(instance_id, kind)

    async def reservation_snapshot(self, kind: Optional[str] = None) -> Dict[int, float]:
        async with self.lock:
            return self._reservation_ledger.snapshot(kind)

    async def reservation_details(
        self,
        kind: Optional[str] = None,
        instance_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        async with self.lock:
            return self._reservation_ledger.detailed_snapshot(kind, instance_id)

    def reserved_units_sync(self, instance_id: int, kind: Optional[str] = None) -> float:
        return self._reservation_ledger.reserved_units(instance_id, kind)

    def reservation_snapshot_sync(self, kind: Optional[str] = None) -> Dict[int, float]:
        return self._reservation_ledger.snapshot(kind)

    def reservation_details_sync(
        self,
        kind: Optional[str] = None,
        instance_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self._reservation_ledger.detailed_snapshot(kind, instance_id)
