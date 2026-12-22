"""
gateway/prefill/scheduler/slo_balance.py
========================================
slo_balance：TTFT 安全过滤 + token 负载均衡（二级 Prefill 实例选择）。

算法（与 simulator_v3 的 ``slo_balance`` 对齐）：
  * 按到达顺序逐个处理 pending 请求；
  * 对每个实例，用 ``_split_batches`` + TTFT profile 预测“追加到队尾后的完成时刻”，
    得到 ``margin = deadline - finish``；
  * 先过滤出 ``margin >= 0`` 的安全实例；安全集合内优先选“加入后待处理 token 最少”
    的实例，实现 token 负载均衡；并列时取 margin 更大、instance_id 更小；
  * 全部不安全时，选违约最少（margin 最大）的，其次才是 token 均衡；
  * 每选中一个请求就追加到该实例的克隆队列，后续请求能看到累积负载。

输出字段与 ``slo_aware_prefill`` 一致，直接复用 prefill.dispatch 的
FULL_OR_IDLE_WAIT 提交路径。
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common.scheduling import algo_helpers as H
from gateway.prefill.scheduler.slo_aware_prefill import PlanningRequest
from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.task import PrefillTask

logger = logging.getLogger(__name__)

MAX_PREFILL_WAITING_TOKENS = 4096
FALLBACK_MS_PER_TOKEN = 0.2
RESULTABLE_FINISH_KEYS = (
    "dispatch_batch_predicted_finish",
    "dispatch_predicted_finish",
    "planned_finish",
)


@dataclass
class _BalRequest:
    """以毫秒为单位的规划快照。"""

    task_id: int
    arrival_ms: float
    prompt_tokens: int
    slo_ms: float

    @property
    def deadline_ms(self) -> float:
        return self.arrival_ms + self.slo_ms


class _Particle:
    __slots__ = ("position", "velocity", "best_position", "best_score")

    def __init__(self, position: Sequence[float], velocity: Sequence[float]):
        self.position = list(position)
        self.velocity = list(velocity)
        self.best_position = list(position)
        self.best_score: Optional[int] = None


class _SimInstance:
    """克隆的实例状态：只用于规划，不触碰 Store / Ledger。"""

    __slots__ = ("instance_id", "profile", "available_ms", "inflight_tokens", "assigned")

    def __init__(self, instance_id: int, profile, available_ms: float, inflight_tokens: int):
        self.instance_id = instance_id
        self.profile = profile
        self.available_ms = available_ms
        self.inflight_tokens = inflight_tokens
        self.assigned: List[_BalRequest] = []


class Algorithm:
    """同步 planner，由 dispatcher 放入 ``asyncio.to_thread`` 执行。"""

    def __init__(self):
        self._store = None
        self._profiles = None
        self._default_ttft_ms = 6000
        self.pso_particles = 20
        self.pso_iterations = 15
        self.w = 0.72
        self.c1 = 1.49
        self.c2 = 1.49
        self.eval_budget = 240
        self.window = 64
        self.eval_requests = 128
        self.max_num_batched_tokens = MAX_PREFILL_WAITING_TOKENS
        self.random_seed: Optional[int] = None
        self._prediction_cache: Dict[Tuple[int, int], float] = {}

    # ---------- 配置 / 兼容接口 ----------
    def configure(self, cfg) -> None:
        self._store = H.get_store(cfg)
        self._profiles = H.build_profiles(cfg)
        slo = H.cfg_get(cfg, "slo", None)
        self._default_ttft_ms = H.default_ttft_ms(cfg)
        self.pso_particles = max(1, int(H.cfg_get(slo, "slo_balance_particles", 20)))
        self.pso_iterations = max(1, int(H.cfg_get(slo, "slo_balance_iterations", 15)))
        self.w = float(H.cfg_get(slo, "slo_balance_w", 0.72))
        self.c1 = float(H.cfg_get(slo, "slo_balance_c1", 1.49))
        self.c2 = float(H.cfg_get(slo, "slo_balance_c2", 1.49))
        self.eval_budget = max(1, int(H.cfg_get(slo, "slo_balance_eval_budget", 240)))
        self.window = max(1, int(H.cfg_get(slo, "slo_balance_window", 64)))
        self.eval_requests = max(
            self.window, max(1, int(H.cfg_get(slo, "slo_balance_eval_requests", 128))),
        )
        self.max_num_batched_tokens = max(
            1, int(H.cfg_get(slo, "max_prefill_waiting_tokens", MAX_PREFILL_WAITING_TOKENS)),
        )
        seed = H.cfg_get(slo, "slo_balance_random_seed", None)
        self.random_seed = int(seed) if seed is not None else None

    def select(self, instances: List[InstanceInfo], task: PrefillTask):
        """兼容非 SLO 路径的同步选择；完整规划走 ``plan``。"""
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

    # ---------- 预测 ----------
    def _predict_ms(self, profile, tokens: int) -> float:
        tokens = max(0, int(tokens))
        key = (id(profile), tokens)
        cached = self._prediction_cache.get(key)
        if cached is not None:
            return cached
        value = 0.0
        if profile is not None:
            try:
                value = float(profile.predict_ms(tokens))
            except Exception as exc:  # noqa: BLE001 - profile 异常不能中断规划
                logger.warning("Prefill profile 预测失败，使用线性兜底: %s", exc)
                value = 0.0
        if not (math.isfinite(value) and value > 0):
            value = FALLBACK_MS_PER_TOKEN * tokens
        self._prediction_cache[key] = value
        return value

    # ---------- 选实例：SA 的 next_batch_penalty ----------
    def _next_batch_penalty(self, sim: _SimInstance, candidate: _BalRequest, now_ms: float):
        """复刻 PrefillInstanceState.next_batch_penalty，但候选请求位于队尾。"""
        cap = self.max_num_batched_tokens
        first = sim.assigned[0].arrival_ms if sim.assigned else candidate.arrival_ms
        start_ms = max(now_ms, sim.available_ms, first)
        budget = cap
        scheduled = 0
        completed: List[_BalRequest] = []
        for req in sim.assigned:
            if req.arrival_ms > start_ms or budget <= 0:
                break
            take = min(req.prompt_tokens, budget)
            if take <= 0:
                continue
            budget -= take
            scheduled += take
            if req.prompt_tokens <= take:
                completed.append(req)
            if budget <= 0:
                break
        if budget > 0 and candidate.arrival_ms <= start_ms:
            take = min(candidate.prompt_tokens, budget)
            budget -= take
            scheduled += take
            if candidate.prompt_tokens <= take:
                completed.append(candidate)
        finish_ms = start_ms + self._predict_ms(sim.profile, scheduled)
        penalty = 0.0
        for req in completed:
            penalty += max(0.0, finish_ms - req.deadline_ms) / max(1.0, req.slo_ms)
        return penalty, finish_ms

    def _assign(self, order: Sequence[_BalRequest], sims: Sequence[_SimInstance], now_ms: float) -> None:
        for sim in sims:
            sim.assigned = []
        for req in order:
            best = None
            best_key = None
            for sim in sims:
                penalty, finish_ms = self._next_batch_penalty(sim, req, now_ms)
                key = (penalty, finish_ms, len(sim.assigned), sim.instance_id)
                if best_key is None or key < best_key:
                    best_key = key
                    best = sim
            best.assigned.append(req)

    # ---------- 评估：逐批复刻真实执行 ----------
    def _instance_goodput(self, sim: _SimInstance, now_ms: float) -> int:
        if not sim.assigned:
            return 0
        cap = self.max_num_batched_tokens
        entries = [(r.arrival_ms, r.prompt_tokens, r.deadline_ms) for r in sim.assigned]
        remaining = [e[1] for e in entries]
        n = len(entries)
        avail_ms = max(now_ms, sim.available_ms)
        index = 0
        goodput = 0
        guard = 0
        while index < n:
            guard += 1
            if guard > 4 * n + 64:
                break
            start_ms = max(avail_ms, entries[index][0])
            budget = cap
            scheduled = 0
            cursor = index
            completed: List[int] = []
            while cursor < n and budget > 0:
                if entries[cursor][0] > start_ms:
                    break
                take = min(remaining[cursor], budget)
                if take <= 0:
                    cursor += 1
                    continue
                remaining[cursor] -= take
                budget -= take
                scheduled += take
                if remaining[cursor] == 0:
                    completed.append(cursor)
                    cursor += 1
                else:
                    break
            if scheduled <= 0:
                break
            finish_ms = start_ms + self._predict_ms(sim.profile, scheduled)
            for idx in completed:
                if finish_ms <= entries[idx][2]:
                    goodput += entries[idx][1]
            avail_ms = finish_ms
            index = cursor
        return goodput

    def _score(self, order: Sequence[_BalRequest], sims: Sequence[_SimInstance], now_ms: float) -> int:
        self._assign(order, sims, now_ms)
        return sum(self._instance_goodput(sim, now_ms) for sim in sims)

    # ---------- PSO ----------
    def _search(
        self,
        requests: Sequence[_BalRequest],
        sims: Sequence[_SimInstance],
        now_ms: float,
        rng: random.Random,
    ) -> List[_BalRequest]:
        ordered = sorted(requests, key=lambda r: (r.arrival_ms, r.task_id))
        head = ordered[: self.window]
        eval_tail = ordered[self.window : self.eval_requests]
        rest = ordered[self.eval_requests :]
        if len(head) <= 2:
            return list(ordered)

        dim = len(head)
        bounds = (0.0, 1.0)

        def decode(keys: Sequence[float]) -> List[_BalRequest]:
            pairs = sorted(zip(keys, head), key=lambda item: (item[0], item[1].task_id))
            return [req for _, req in pairs]

        def encode(order: Sequence[_BalRequest]) -> List[float]:
            size = max(1, len(order))
            return [(idx + 0.5) / size for idx in range(size)]

        def score(keys: Sequence[float]) -> int:
            # 只评估前 eval_requests 个请求：尾部按到达顺序追加，不参与 PSO，
            # 但最终分配仍会覆盖全部 pending，保证规划延迟有上界。
            return self._score(decode(keys) + list(eval_tail), sims, now_ms)

        seeds = [
            sorted(head, key=lambda r: (r.deadline_ms, -r.prompt_tokens, r.task_id)),   # LS
            sorted(head, key=lambda r: (r.prompt_tokens, r.task_id)),                  # SJF
            list(head),                                                                 # FCFS
            sorted(head, key=lambda r: (-r.prompt_tokens, r.task_id)),                 # LPT
        ]
        unique_seeds: List[List[_BalRequest]] = []
        seen = set()
        for seed in seeds:
            signature = tuple(req.task_id for req in seed)
            if signature not in seen:
                seen.add(signature)
                unique_seeds.append(seed)

        count = max(min(self.pso_particles, max(4, dim)), len(unique_seeds))
        positions = [encode(seed) for seed in unique_seeds]
        while len(positions) < count:
            base = positions[rng.randrange(len(positions))]
            mutated = list(base)
            if len(mutated) >= 2:
                a, b = rng.sample(range(len(mutated)), 2)
                mutated[a], mutated[b] = mutated[b], mutated[a]
            positions.append(mutated)
        velocities = [[rng.uniform(-0.05, 0.05) for _ in range(dim)] for _ in positions]

        swarm = [_Particle(pos, vel) for pos, vel in zip(positions, velocities)]
        best_score: Optional[int] = None
        best_order: Optional[List[_BalRequest]] = None
        evaluations = 0

        for iteration in range(self.pso_iterations):
            improved = False
            for particle in swarm:
                if evaluations >= self.eval_budget:
                    break
                value = score(particle.position)
                evaluations += 1
                if particle.best_score is None or value > particle.best_score:
                    particle.best_score = value
                    particle.best_position = list(particle.position)
                if best_score is None or value > best_score:
                    best_score = value
                    best_order = decode(particle.position)
                    improved = True
            if evaluations >= self.eval_budget or not improved or iteration + 1 >= self.pso_iterations:
                break

            guide = None
            for particle in swarm:
                if particle.best_score == best_score:
                    guide = particle
                    break
            guide = guide or swarm[0]
            for particle in swarm:
                for idx in range(dim):
                    r1, r2 = rng.random(), rng.random()
                    particle.velocity[idx] = (
                        self.w * particle.velocity[idx]
                        + self.c1 * r1 * (particle.best_position[idx] - particle.position[idx])
                        + self.c2 * r2 * (guide.best_position[idx] - particle.position[idx])
                    )
                    particle.velocity[idx] = max(-2.0, min(2.0, particle.velocity[idx]))
                    particle.position[idx] = max(
                        bounds[0], min(bounds[1], particle.position[idx] + particle.velocity[idx]),
                    )

        head_order = best_order if best_order is not None else decode(encode(unique_seeds[0]))
        return head_order + list(eval_tail) + list(rest)

    # ---------- 选实例：TTFT 安全过滤 + token 均衡 ----------
    def _estimate_finish_ms(self, sim: _SimInstance, candidate: _BalRequest, now_ms: float) -> float:
        """预测候选请求追加到该实例队尾后的完成时刻。

        使用与 ``_emit_plan`` 完全相同的 ``_split_batches`` 口径，保证
        “选实例时用的预测”和“最终写出的 planned_finish”一致。
        """
        batches = self._split_batches(list(sim.assigned) + [candidate])
        cursor_ms = max(now_ms, sim.available_ms)
        for batch in batches:
            tokens = sum(max(1, int(req.prompt_tokens)) for req in batch)
            cursor_ms += self._predict_ms(sim.profile, tokens)
        return cursor_ms

    def _plan_greedy(
        self,
        requests: Sequence[_BalRequest],
        sims: Sequence[_SimInstance],
        now_ms: float,
    ) -> None:
        """按到达顺序逐个请求做 TTFT 安全过滤 + token 均衡分配。"""
        for sim in sims:
            sim.assigned = []
        if not sims:
            return
        for req in sorted(requests, key=lambda item: (item.arrival_ms, item.task_id)):
            records: List[Tuple[float, int, _SimInstance]] = []
            for sim in sims:
                finish_ms = self._estimate_finish_ms(sim, req, now_ms)
                margin_ms = req.deadline_ms - finish_ms
                outstanding = sim.inflight_tokens + sum(
                    max(1, int(item.prompt_tokens)) for item in sim.assigned
                )
                after_tokens = outstanding + max(1, int(req.prompt_tokens))
                records.append((margin_ms, after_tokens, sim))
            safe = [item for item in records if item[0] >= 0.0]
            if safe:
                # 安全优先；安全集合内先均衡 token，再保留更大的 TTFT 余量
                _, _, chosen = min(
                    safe,
                    key=lambda item: (item[1], -item[0], item[2].instance_id),
                )
            else:
                # 全部超时：选违约最少（余量最大）的，其次均衡 token
                _, _, chosen = min(
                    records,
                    key=lambda item: (-item[0], item[1], item[2].instance_id),
                )
            chosen.assigned.append(req)

    # ---------- 输出 plan ----------
    def _split_batches(self, assigned: Sequence[_BalRequest]) -> List[List[_BalRequest]]:
        cap = self.max_num_batched_tokens
        batches: List[List[_BalRequest]] = []
        current: List[_BalRequest] = []
        tokens = 0
        for req in assigned:
            req_tokens = max(1, int(req.prompt_tokens))
            if current and tokens + req_tokens > cap:
                batches.append(current)
                current = []
                tokens = 0
            current.append(req)
            tokens += req_tokens
            if tokens >= cap:
                batches.append(current)
                current = []
                tokens = 0
        if current:
            batches.append(current)
        return batches

    def _emit_plan(
        self,
        sim: _SimInstance,
        schedule_id: str,
        plan_position: int,
        now_ms: float,
    ) -> Tuple[Dict[int, Dict[str, Any]], int]:
        cap = self.max_num_batched_tokens
        plans: Dict[int, Dict[str, Any]] = {}
        if not sim.assigned:
            return plans, plan_position

        batches = self._split_batches(sim.assigned)
        cursor_ms = max(now_ms, sim.available_ms)
        batch_order = 1 if sim.inflight_tokens < cap else 2
        first_batch = True
        for batch in batches:
            tokens = sum(max(1, int(req.prompt_tokens)) for req in batch)
            duration_ms = self._predict_ms(sim.profile, tokens)
            start_ms = cursor_ms
            finish_ms = start_ms + duration_ms
            cursor_ms = finish_ms
            is_full = tokens >= cap
            # inflight 占满时普通新批等待 order=1；但满批必须保留派发机会，避免死锁。
            if first_batch and batch_order == 2 and is_full:
                batch_order = 1
            first_batch = False
            for step_order, req in enumerate(batch):
                plans[req.task_id] = {
                    "instance_id": sim.instance_id,
                    "batch_order": batch_order,
                    "schedule_id": schedule_id,
                    "planned_batch_order": batch_order,
                    "planned_step_order": step_order,
                    "planned_start": start_ms / 1000.0,
                    "planned_finish": finish_ms / 1000.0,
                    "planned_batch_finish": finish_ms / 1000.0,
                    "planned_duration": duration_ms / 1000.0,
                    "batch_tokens": tokens,
                    "batch_is_full": is_full,
                    "ready_to_dispatch": True,
                    "plan_position": plan_position,
                }
                plan_position += 1
            batch_order += 1
        return plans, plan_position

    # ---------- 主入口 ----------
    def plan(
        self,
        pending: List[PlanningRequest],
        last_plan: Dict[int, Dict[str, Any]],
        inflight_prefill: List[Dict[str, Any]],
        instances: List[InstanceInfo],
        now: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[int, Dict[str, Any]]:
        del last_plan  # 不做粘性：每次规划按当前全局顺序重新选实例
        if not pending or not instances:
            return {}
        now_s = time.time() if now is None else float(now)
        now_ms = now_s * 1000.0
        self._prediction_cache = {}

        active_ids = {inst.instance_id for inst in instances}
        inflight_by_instance = defaultdict(list)
        for meta in inflight_prefill or []:
            iid = int(meta.get("instance_id", -1))
            if iid in active_ids:
                inflight_by_instance[iid].append(meta)

        sims: List[_SimInstance] = []
        for inst in sorted(instances, key=lambda item: item.instance_id):
            metas = inflight_by_instance.get(inst.instance_id, [])
            inflight_tokens = sum(
                max(0, int((meta.get("metadata") or {}).get("prompt_tokens", 0) or 0))
                for meta in metas
            )
            available_ms = now_ms
            for meta in metas:
                data = meta.get("metadata") or {}
                for key in RESULTABLE_FINISH_KEYS:
                    value = data.get(key)
                    if isinstance(value, (int, float)) and value > 0:
                        available_ms = max(available_ms, float(value) * 1000.0)
            profile = (
                self._profiles.get_ttft_by_ip(H.instance_ip(inst)) if self._profiles else None
            )
            sims.append(_SimInstance(inst.instance_id, profile, available_ms, inflight_tokens))

        requests = [
            _BalRequest(
                task_id=int(req.task_id),
                arrival_ms=float(req.arrival_time) * 1000.0,
                prompt_tokens=max(1, int(req.prompt_tokens)),
                slo_ms=max(1.0, float(req.slo_ttft_ms)),
            )
            for req in pending
        ]
        self._plan_greedy(requests, sims, now_ms)

        schedule_id = f"slo_balance-{int(now_s * 1000)}"
        plans: Dict[int, Dict[str, Any]] = {}
        plan_position = 0
        for sim in sims:
            emitted, plan_position = self._emit_plan(sim, schedule_id, plan_position, now_ms)
            plans.update(emitted)

        arrival_by_id = {req.task_id: req.arrival_time for req in pending}
        logger.info(
            "Prefill slo_balance pending=%d instances=%d planned=%d schedule=%s",
            len(pending), len(instances), len(plans), schedule_id,
        )
        return dict(sorted(
            plans.items(),
            key=lambda item: (
                item[1]["batch_order"],
                item[1]["plan_position"],
                arrival_by_id.get(item[0], 0.0),
            ),
        ))
