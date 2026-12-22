"""
gateway/prefill/scheduler/slo_aware_prefill.py
==============================================
PDSchedule Prefill SLO-aware 的纯数据 PSO planner。

planner 不修改 Store、任务或 Ledger：输入 pending/last_plan/inflight/instance
快照，输出 ``task_id -> 计划字段``。真实派发由 prefill.dispatch 统一提交。

与参考实现一致的核心参数和公式：
  * 30 粒子、20 迭代，w=0.7，c1=c2=1.4；
  * 每批 4096 token，首批扣除 inflight token；
  * score = -goodput + 0.001*lateness + 0.000001*latency；
  * deadline = arrival + SLO_TTFT，slack = deadline - now - solo_time；
  * 历史计划、least-slack、SJF、FCFS 粒子与 last-plan sticky 分配。
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from common.scheduling import algo_helpers as H
from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.task import PrefillTask

logger = logging.getLogger(__name__)

MAX_PREFILL_WAITING_TOKENS = 4096
LATENESS_WEIGHT = 0.001
LATENCY_WEIGHT = 0.000001


@dataclass(frozen=True)
class PlanningRequest:
    """PSO 所需的最小请求快照，避免携带完整 payload 跨线程复制。"""

    task_id: int
    arrival_time: float
    prompt_tokens: int
    slo_ttft_ms: float


@dataclass
class _SchedulableRequest:
    req: PlanningRequest
    deadline: float = 0.0
    solo_time: float = 0.0
    slack: float = 0.0

    @property
    def prompt_length(self) -> int:
        return max(0, int(self.req.prompt_tokens))

    @property
    def request_id(self) -> int:
        return self.req.task_id

    @property
    def ttft_slo_sec(self) -> float:
        return max(0.001, float(self.req.slo_ttft_ms) / 1000.0)


class _Particle:
    def __init__(self, dim, bounds, rng, initial_position=None):
        self.dim = dim
        self.bounds = bounds
        self.position = (
            list(initial_position) if initial_position is not None
            else [rng.uniform(bounds[0], bounds[1]) for _ in range(dim)]
        )
        self.velocity = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        self.best_position = list(self.position)
        self.best_score = float("inf")


def calculate_batch_token_goodput(batch_reqs, finish_time: float) -> int:
    return sum(req.prompt_length for req in batch_reqs if finish_time <= req.deadline)


def calculate_batch_lateness_penalty(batch_reqs, finish_time: float) -> float:
    penalty = 0.0
    for req in batch_reqs:
        lateness = max(0.0, finish_time - req.deadline)
        if lateness > 0:
            penalty += lateness / max(0.001, req.ttft_slo_sec)
    return penalty


class Algorithm:
    """同步、可放入 ``asyncio.to_thread`` 的多实例 PSO planner。"""

    def __init__(self):
        self._store = None
        self._profiles = None
        self._default_ttft_ms = 6000
        self.pso_particles = 30
        self.pso_iterations = 20
        self.w = 0.7
        self.c1 = 1.4
        self.c2 = 1.4
        self.max_num_batched_tokens = MAX_PREFILL_WAITING_TOKENS
        self.random_seed: Optional[int] = None
        self._prediction_cache: Dict[int, float] = {}
        self._profile = None

    def configure(self, cfg) -> None:
        self._store = H.get_store(cfg)
        self._profiles = H.build_profiles(cfg)
        slo = H.cfg_get(cfg, "slo", None)
        self._default_ttft_ms = H.default_ttft_ms(cfg)
        self.pso_particles = max(1, int(H.cfg_get(slo, "pso_particles", 30)))
        self.pso_iterations = max(1, int(H.cfg_get(slo, "pso_iterations", 20)))
        self.w = float(H.cfg_get(slo, "pso_w", 0.7))
        self.c1 = float(H.cfg_get(slo, "pso_c1", 1.4))
        self.c2 = float(H.cfg_get(slo, "pso_c2", 1.4))
        self.max_num_batched_tokens = max(
            1, int(H.cfg_get(slo, "max_prefill_waiting_tokens", 4096)),
        )
        seed = H.cfg_get(slo, "pso_random_seed", None)
        self.random_seed = int(seed) if seed is not None else None

    def select(self, instances: List[InstanceInfo], task: PrefillTask):
        """兼容旧同步接口；完整 SLO 路径由 dispatcher 调用 ``plan``。"""
        if not instances:
            return None
        return min(
            instances,
            key=lambda inst: (
                H.reserved_sync(self._store, inst.instance_id, "prefill_inflight"),
                H.queue_count(inst),
                inst.instance_id,
            ),
        )

    def _get_prediction(self, total_tokens: int) -> float:
        """返回秒；profile 缺失或异常时使用参考实现的线性兜底。"""
        total_tokens = max(0, int(total_tokens))
        if total_tokens in self._prediction_cache:
            return self._prediction_cache[total_tokens]
        if self._profile is not None:
            try:
                value = float(self._profile.predict_ms(total_tokens)) / 1000.0
                if math.isfinite(value) and value > 0:
                    self._prediction_cache[total_tokens] = value
                    return value
            except Exception as exc:  # noqa: BLE001
                logger.warning("Prefill TTFT profile 预测失败，使用线性兜底: %s", exc)
        value = 0.0002 * total_tokens
        self._prediction_cache[total_tokens] = value
        return value

    @staticmethod
    def _inflight_tokens(inflight_prefill) -> int:
        return sum(max(0, int((meta.get("metadata") or {}).get("prompt_tokens", 0) or 0))
                   for meta in inflight_prefill or [])

    def _estimate_inflight_finish(self, inflight_prefill, now: float, availability: float) -> float:
        """预测仅用于规划；Ledger 的真实 release 才表示 Prefill 完成。"""
        entries = []
        for meta in inflight_prefill or []:
            data = meta.get("metadata") or {}
            group_id = data.get("dispatch_group_id", f"handle:{meta.get('handle_id')}")
            entries.append((
                float(data.get("sent_time", now) or now),
                group_id,
                int(data.get("request_order", 0) or 0),
                meta,
                data,
            ))
        if not entries:
            return max(now, availability)

        grouped = defaultdict(list)
        for sent_time, group_id, request_order, meta, data in entries:
            grouped[group_id].append((sent_time, request_order, meta, data))
        groups = []
        for group_id, items in grouped.items():
            items.sort(key=lambda item: (item[0], item[1]))
            groups.append((items[0][0], group_id, items))
        groups.sort(key=lambda item: item[0])

        cursor = max(now, availability)
        for _, _, items in groups:
            batch_tokens = sum(
                max(0, int((meta.get("metadata") or {}).get("prompt_tokens", 0) or 0))
                for _, _, meta, _ in items
            )
            predicted_finishes = []
            for _, _, _, data in items:
                for key in (
                    "dispatch_batch_predicted_finish",
                    "dispatch_predicted_finish",
                    "planned_finish",
                ):
                    value = data.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        predicted_finishes.append(float(value))
            if predicted_finishes:
                cursor = max(cursor, max(predicted_finishes))
            else:
                cursor += max(0.0, self._get_prediction(batch_tokens))
        return max(now, cursor)

    def _split_ordered_requests(self, ordered_requests, first_batch_budget=None):
        """保留参考边界：零预算回退 4096，超预算单请求仍独立成批。"""
        batches = []
        current = []
        current_tokens = 0
        current_budget = first_batch_budget or self.max_num_batched_tokens
        if current_budget <= 0:
            current_budget = self.max_num_batched_tokens

        for req in ordered_requests:
            req_tokens = req.prompt_length
            over_budget = current_tokens + req_tokens > current_budget
            if current and over_budget:
                batches.append(current)
                current = []
                current_tokens = 0
                current_budget = self.max_num_batched_tokens
            current.append(req)
            current_tokens += req_tokens
            if current_tokens >= current_budget:
                batches.append(current)
                current = []
                current_tokens = 0
                current_budget = self.max_num_batched_tokens
        if current:
            batches.append(current)
        return batches

    def _evaluate_particle(self, requests, position, start_time, first_batch_budget=None):
        indexed = [(position[idx], requests[idx]) for idx in range(len(requests))]
        indexed.sort(key=lambda item: item[0])
        batches_map = defaultdict(list)
        for value, req in indexed:
            batches_map[int(value)].append(req)
        ordered = []
        for batch_id in sorted(batches_map):
            ordered.extend(batches_map[batch_id])
        physical_batches = self._split_ordered_requests(ordered, first_batch_budget)

        schedule_plan = []
        total_goodput = 0.0
        lateness = 0.0
        latency = 0.0
        current_time = start_time
        for batch in physical_batches:
            batch_tokens = sum(req.prompt_length for req in batch)
            duration = max(0.0, self._get_prediction(batch_tokens))
            finish_time = current_time + duration
            total_goodput += calculate_batch_token_goodput(batch, finish_time)
            lateness += calculate_batch_lateness_penalty(batch, finish_time)
            latency += len(batch) * max(0.0, finish_time - start_time)
            schedule_plan.append((batch, finish_time, duration))
            current_time = finish_time
        score = -float(total_goodput) + LATENESS_WEIGHT * lateness + LATENCY_WEIGHT * latency
        return score, schedule_plan

    def _generate_heuristic_particle(self, requests, sort_key):
        sorted_indices = sorted(range(len(requests)), key=lambda idx: sort_key(requests[idx]))
        position = [0.0] * len(requests)
        batch_idx = 0
        batch_tokens = 0
        for idx in sorted_indices:
            req_tokens = requests[idx].prompt_length
            if batch_tokens > 0 and batch_tokens + req_tokens > self.max_num_batched_tokens:
                batch_idx += 1
                batch_tokens = 0
            position[idx] = float(batch_idx) + 0.5
            batch_tokens += req_tokens
        return position

    def _assign_pending_to_instances(
        self,
        queue: List[PlanningRequest],
        active_ids,
        availability,
        inflight_load,
        last_plan,
    ):
        sticky = {
            int(task_id): int(plan["instance_id"])
            for task_id, plan in (last_plan or {}).items()
            if int(plan.get("instance_id", -1)) in active_ids
        }
        pending_by_instance = defaultdict(list)
        virtual_load = {iid: int(inflight_load.get(iid, 0)) for iid in active_ids}
        for req in queue:
            target = sticky.get(int(req.task_id))
            if target not in active_ids:
                target = min(
                    active_ids,
                    key=lambda iid: (virtual_load.get(iid, 0), availability.get(iid, 0.0), iid),
                )
            pending_by_instance[target].append(req)
            virtual_load[target] += max(0, int(req.prompt_tokens))
        return pending_by_instance

    def _schedule_single_instance(
        self,
        queue,
        target_id,
        avail_time,
        last_plan,
        inflight_prefill,
        now,
        schedule_id,
        plan_position_start,
        rng,
    ):
        if not queue:
            return {}, plan_position_start

        reqs = [_SchedulableRequest(req=req) for req in queue]
        for req in reqs:
            req.deadline = req.req.arrival_time + req.ttft_slo_sec
            req.solo_time = self._get_prediction(req.prompt_length) or 0.1
            req.slack = req.deadline - now - req.solo_time

        inflight_finish = self._estimate_inflight_finish(inflight_prefill, now, avail_time)
        start_time = max(now, avail_time, inflight_finish)
        inflight_tokens = self._inflight_tokens(inflight_prefill)
        available_waiting = max(0, self.max_num_batched_tokens - inflight_tokens)
        first_batch_budget = available_waiting if available_waiting > 0 else None
        first_batch_order = 1 if available_waiting > 0 or not inflight_prefill else 2

        dim = len(reqs)
        bounds = (0.0, float(dim) + 1.0)
        swarm = []
        history = {
            int(task_id): int(plan.get("batch_order", 0) or 0)
            for task_id, plan in (last_plan or {}).items()
        }
        if history:
            valid_batches = [value for value in history.values() if value > 0]
            max_previous = max(valid_batches) if valid_batches else 0
            warm = [0.0] * dim
            found = False
            new_increment = 0
            for idx, req in enumerate(reqs):
                if req.request_id in history:
                    warm[idx] = float(history[req.request_id]) + 0.5
                    found = True
                else:
                    warm[idx] = float(max_previous + 1) + new_increment * 0.01
                    new_increment += 1
            if found:
                swarm.append(_Particle(dim, bounds, rng, warm))

        swarm.extend([
            _Particle(dim, bounds, rng, self._generate_heuristic_particle(reqs, lambda req: req.slack)),
            _Particle(dim, bounds, rng, self._generate_heuristic_particle(reqs, lambda req: req.prompt_length)),
            _Particle(dim, bounds, rng, self._generate_heuristic_particle(reqs, lambda req: 0)),
        ])
        while len(swarm) < self.pso_particles:
            swarm.append(_Particle(dim, bounds, rng))

        global_best_score = float("inf")
        global_best_plan = []
        for iteration in range(self.pso_iterations):
            if iteration > 0:
                g_best_pos = min(swarm, key=lambda particle: particle.best_score).best_position
            else:
                g_best_pos = swarm[0].best_position
            for particle in swarm:
                score, schedule_plan = self._evaluate_particle(
                    reqs, particle.position, start_time, first_batch_budget,
                )
                if score < particle.best_score:
                    particle.best_score = score
                    particle.best_position = list(particle.position)
                if score < global_best_score:
                    global_best_score = score
                    global_best_plan = schedule_plan
                for dim_idx in range(dim):
                    r1, r2 = rng.random(), rng.random()
                    particle.velocity[dim_idx] = (
                        self.w * particle.velocity[dim_idx]
                        + self.c1 * r1 * (particle.best_position[dim_idx] - particle.position[dim_idx])
                        + self.c2 * r2 * (g_best_pos[dim_idx] - particle.position[dim_idx])
                    )
                    particle.velocity[dim_idx] = max(-2.0, min(2.0, particle.velocity[dim_idx]))
                    particle.position[dim_idx] += particle.velocity[dim_idx]
                    particle.position[dim_idx] = max(bounds[0], min(bounds[1], particle.position[dim_idx]))

        plans = {}
        real_batch_order = first_batch_order
        plan_position = plan_position_start
        for batch_reqs, finish_time, duration in global_best_plan:
            batch_tokens = sum(req.prompt_length for req in batch_reqs)
            batch_start = finish_time - duration
            batch_is_full = batch_tokens >= self.max_num_batched_tokens
            # inflight 已占满 4096 时，普通新批从 order=2 开始等待；但若首个新批
            # 自身已经满批，则必须保留 FULL_OR_IDLE_WAIT 的“满批可忙时派发”语义，
            # 否则它永远等不到 order=1，形成队首死锁。非满批仍按参考逻辑等待。
            if not plans and first_batch_order == 2 and batch_is_full:
                real_batch_order = 1
            for step_order, req in enumerate(batch_reqs):
                plans[req.request_id] = {
                    "instance_id": target_id,
                    "batch_order": real_batch_order,
                    "schedule_id": schedule_id,
                    "planned_batch_order": real_batch_order,
                    "planned_step_order": step_order,
                    "planned_start": batch_start,
                    "planned_finish": finish_time,
                    "planned_batch_finish": finish_time,
                    "planned_duration": duration,
                    "batch_tokens": batch_tokens,
                    "batch_is_full": batch_is_full,
                    "ready_to_dispatch": True,
                    "plan_position": plan_position,
                }
                plan_position += 1
            real_batch_order += 1
        logger.info(
            "Prefill PSO instance=%s queue=%d inflight=%d available=%d start=%.6f score=%.4f",
            target_id, len(queue), inflight_tokens, available_waiting, start_time, global_best_score,
        )
        return plans, plan_position

    def plan(
        self,
        pending: List[PlanningRequest],
        last_plan: Dict[int, Dict[str, Any]],
        inflight_prefill: List[Dict[str, Any]],
        instances: List[InstanceInfo],
        now: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """规划完整 pending 队列；返回值可直接用于幂等提交和 stale 检查。"""
        if not pending or not instances:
            return {}
        now = time.time() if now is None else float(now)
        rng = random.Random(self.random_seed if seed is None else seed)
        active_ids = {inst.instance_id for inst in instances}
        instance_by_id = {inst.instance_id: inst for inst in instances}
        inflight_by_instance = defaultdict(list)
        for meta in inflight_prefill or []:
            iid = int(meta.get("instance_id", -1))
            if iid in active_ids:
                inflight_by_instance[iid].append(meta)
        inflight_load = {iid: self._inflight_tokens(inflight_by_instance.get(iid, [])) for iid in active_ids}

        availability = {iid: now for iid in active_ids}
        for iid in active_ids:
            for meta in inflight_by_instance.get(iid, []):
                data = meta.get("metadata") or {}
                for key in ("dispatch_batch_predicted_finish", "dispatch_predicted_finish", "planned_finish"):
                    value = data.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        availability[iid] = max(availability[iid], float(value))

        pending_by_instance = self._assign_pending_to_instances(
            pending, active_ids, availability, inflight_load, last_plan,
        )
        last_plan_by_instance = defaultdict(dict)
        for task_id, plan_data in (last_plan or {}).items():
            iid = int(plan_data.get("instance_id", -1))
            if iid in active_ids:
                last_plan_by_instance[iid][int(task_id)] = plan_data

        schedule_id = f"slo_aware_prefill-{int(now * 1000)}"
        final_plans = {}
        plan_position = 0
        for target_id in sorted(
            pending_by_instance,
            key=lambda iid: (inflight_load.get(iid, 0), availability.get(iid, 0.0), iid),
        ):
            # 每台机器使用独立 profile 与局部 prediction cache。
            self._profile = self._profiles.get_ttft_by_ip(H.instance_ip(instance_by_id[target_id])) if self._profiles else None
            self._prediction_cache = {}
            plans, plan_position = self._schedule_single_instance(
                queue=pending_by_instance[target_id],
                target_id=target_id,
                avail_time=availability.get(target_id, now),
                last_plan=last_plan_by_instance.get(target_id, {}),
                inflight_prefill=inflight_by_instance.get(target_id, []),
                now=now,
                schedule_id=schedule_id,
                plan_position_start=plan_position,
                rng=rng,
            )
            final_plans.update(plans)

        return dict(sorted(
            final_plans.items(),
            key=lambda item: (
                item[1]["batch_order"],
                item[1]["plan_position"],
                next(req.arrival_time for req in pending if req.task_id == item[0]),
            ),
        ))
