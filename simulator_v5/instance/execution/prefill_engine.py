"""Prefill 实例执行引擎：批量组批、token 预算推进与完成记录。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random
from typing import Deque, Dict, List, Optional, Tuple

from .profiles import TTFTProfile
from .vllm_continuous_batching import PrefillBatch, PrefillRuntimeRequest

@dataclass
class PrefillCompletion:
    request_id: str
    instance_id: str
    arrival_ms: float
    complete_ms: float
    ttft_ms: float
    prompt_tokens: int


@dataclass
class StartedPrefillBatch:
    instance_id: str
    start_ms: float
    end_ms: float
    request_ids: List[str]
    completions: List[PrefillCompletion]


@dataclass
class PrefillInstanceState:
    instance_id: str
    profile: TTFTProfile
    max_num_batched_tokens: int = 4096
    queue: Deque[PrefillRuntimeRequest] = field(default_factory=deque)
    available_time_ms: float = 0.0
    busy_ms: float = 0.0
    prompt_throughput: float = 0.0
    batches: List[PrefillBatch] = field(default_factory=list)
    completed: Dict[str, PrefillCompletion] = field(default_factory=dict)
    running_request_ids: set[str] = field(default_factory=set)
    # 已完成 prefill、但 KV 尚未交接完成的 token 数（对调度器仍算作在途负载）
    inflight_kv_tokens: int = 0
    # True 时按请求自身 TTFT deadline 排序组批（PDSchedule 的轻量版；RR 保持 FIFO）
    priority: bool = False
    deadlines: Dict[str, float] = field(default_factory=dict)
    # 该实例已排队 KV 传输的预计结束时刻（stream NIC 模式下由 env 维护）
    kv_busy_until_ms: float = 0.0

    def enqueue(self, request_id: str, arrival_ms: float, prompt_tokens: int,
                slo_ttft_ms: Optional[float] = None) -> None:
        if slo_ttft_ms is not None:
            self.deadlines[request_id] = float(arrival_ms) + float(slo_ttft_ms)
        self.queue.append(
            PrefillRuntimeRequest(
                request_id=request_id,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                remaining_tokens=prompt_tokens,
            )
        )

    def _ordered_queue(self, start_ms: Optional[float] = None) -> List[PrefillRuntimeRequest]:
        """执行顺序：partial chunk 固定队首，其余按 PDSchedule 的 PSO 排序。

        PSO 的目标与 temp/FlexPD-PDSchedule 一致：最大化 deadline 前完成的
        prompt token 数，再叠加迟到惩罚和平均完成时间做 tie-break。
        队列长度 <=1 时直接返回（此时排序无意义）。
        """
        items = list(self.queue)
        if not self.priority:
            return items
        partial = [r for r in items if r.remaining_tokens < r.prompt_tokens]
        full = [r for r in items if r.remaining_tokens >= r.prompt_tokens]
        if len(full) <= 1:
            return partial + full
        start = max(float(start_ms or 0.0), self.available_time_ms)
        return partial + self._pso_order(full, start)

    def _plan_batches(self, reqs: List[PrefillRuntimeRequest], start_ms: float):
        batches = []
        current: List[PrefillRuntimeRequest] = []
        tokens = 0
        current_ms = start_ms
        for req in reqs:
            need = max(0, int(req.remaining_tokens))
            if current and tokens + need > self.max_num_batched_tokens:
                duration = self.profile.predict_ms(tokens)
                current_ms += duration
                batches.append((current, current_ms))
                current, tokens = [], 0
            current.append(req)
            tokens += need
            if tokens >= self.max_num_batched_tokens:
                duration = self.profile.predict_ms(tokens)
                current_ms += duration
                batches.append((current, current_ms))
                current, tokens = [], 0
        if current:
            duration = self.profile.predict_ms(tokens)
            current_ms += duration
            batches.append((current, current_ms))
        return batches

    def _order_score(self, order: List[PrefillRuntimeRequest], start_ms: float):
        met_tokens = 0
        lateness = 0.0
        latency = 0.0
        for batch, finish_ms in self._plan_batches(order, start_ms):
            for req in batch:
                deadline = self.deadlines.get(req.request_id, float("inf"))
                if finish_ms <= deadline:
                    met_tokens += max(0, int(req.remaining_tokens))
                else:
                    lateness += (finish_ms - deadline) / max(
                        1.0, deadline - req.arrival_ms,
                    )
            latency += len(batch) * max(0.0, finish_ms - start_ms)
        score = -float(met_tokens) + 1e-3 * lateness + 1e-6 * latency
        return score

    def _pso_order(self, reqs: List[PrefillRuntimeRequest],
                   start_ms: float) -> List[PrefillRuntimeRequest]:
        """PDSchedule 同款请求级 PSO：粒子位置=批次顺序，目标=deadline 内 token 数。"""
        dim = len(reqs)
        if dim <= 1:
            return list(reqs)
        seed = (hash(tuple(r.request_id for r in reqs)) ^ int(start_ms * 1000)) & 0xFFFFFFFF
        rng = random.Random(seed)
        bounds = (0.0, float(dim) + 1.0)

        def clamp(value: float) -> float:
            return min(bounds[1], max(bounds[0], value))

        def score_of(position: List[float]):
            indexed = sorted(range(dim), key=lambda i: position[i])
            return self._order_score([reqs[i] for i in indexed], start_ms)

        def heuristic(key) -> List[float]:
            order = sorted(range(dim), key=lambda i: key(reqs[i]))
            position = [0.0] * dim
            batch_idx = 0
            tokens = 0
            for i in order:
                need = max(0, int(reqs[i].remaining_tokens))
                if tokens and tokens + need > self.max_num_batched_tokens:
                    batch_idx += 1
                    tokens = 0
                position[i] = batch_idx + 0.5
                tokens += need
            return position

        particles = [
            heuristic(lambda r: self.deadlines.get(r.request_id, float("inf"))),
            heuristic(lambda r: r.remaining_tokens),
            heuristic(lambda r: r.arrival_ms),
        ]
        while len(particles) < 15:
            particles.append([rng.uniform(bounds[0], bounds[1]) for _ in range(dim)])

        velocities = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in particles]
        best_positions = [list(p) for p in particles]
        best_scores = [score_of(p) for p in particles]
        global_idx = min(range(len(best_scores)), key=lambda i: best_scores[i])
        global_best = list(best_positions[global_idx])
        global_score = best_scores[global_idx]

        for _ in range(8):
            for i, position in enumerate(particles):
                for d in range(dim):
                    r1, r2 = rng.random(), rng.random()
                    velocities[i][d] = (
                        0.7 * velocities[i][d]
                        + 1.4 * r1 * (best_positions[i][d] - position[d])
                        + 1.4 * r2 * (global_best[d] - position[d])
                    )
                    velocities[i][d] = max(-2.0, min(2.0, velocities[i][d]))
                    position[d] = clamp(position[d] + velocities[i][d])
                score = score_of(position)
                if score < best_scores[i]:
                    best_scores[i] = score
                    best_positions[i] = list(position)
                if score < global_score:
                    global_score = score
                    global_best = list(position)

        order = sorted(range(dim), key=lambda i: global_best[i])
        return [reqs[i] for i in order]

    def has_work(self) -> bool:
        return bool(self.queue)

    def effective_request_load(self) -> int:
        """Count unique queued and currently executing requests."""
        return len({req.request_id for req in self.queue} | self.running_request_ids)

    def complete_running_batch(self, request_ids: List[str]) -> None:
        self.running_request_ids.difference_update(request_ids)

    def can_start_batch(self, now_ms: float) -> bool:
        return bool(self.queue) and self.available_time_ms <= now_ms and self.queue[0].arrival_ms <= now_ms

    def estimate_next_batch(self, now_ms: float) -> Tuple[float, float, List[str]]:
        if not self.queue:
            return 0.0, self.available_time_ms, []
        start_ms = max(now_ms, self.available_time_ms, self.queue[0].arrival_ms)
        budget = self.max_num_batched_tokens
        scheduled_tokens = 0
        completed_ids: List[str] = []
        request_ids: List[str] = []
        for req in self._ordered_queue(start_ms):
            if req.arrival_ms > start_ms or budget <= 0:
                break
            tokens = min(req.remaining_tokens, budget)
            if tokens <= 0:
                continue
            budget -= tokens
            scheduled_tokens += tokens
            request_ids.append(req.request_id)
            if req.remaining_tokens <= tokens:
                completed_ids.append(req.request_id)
            if budget <= 0:
                break
        end_ms = start_ms + self.profile.predict_ms(scheduled_tokens)
        return scheduled_tokens, end_ms, completed_ids

    def estimate_completion_ms(self, now_ms: float, prompt_tokens: int) -> float:
        """预测把新请求追加到本实例队尾后，该请求自身的完成时刻（TTFT 口径）。

        按 ``max_num_batched_tokens`` 逐批推进，长 prompt 会被切分到多个 chunk，
        因此与真实 ``run_next_batch`` 的执行顺序一致。队列中的请求都已经到达，
        所以这里只需要从实例最早可用时刻开始累加每批的预测耗时。
        """
        pending = [req.remaining_tokens for req in self._ordered_queue()]
        pending.append(max(1, int(prompt_tokens)))
        current_ms = max(now_ms, self.available_time_ms)
        index = 0
        budget_cap = max(1, self.max_num_batched_tokens)
        while index < len(pending):
            budget = budget_cap
            scheduled_tokens = 0
            while index < len(pending) and budget > 0:
                take = min(pending[index], budget)
                pending[index] -= take
                scheduled_tokens += take
                budget -= take
                if pending[index] <= 0:
                    index += 1
                else:
                    # 当前请求被 token 预算截断，本批到此为止，剩余 token 留到下一批
                    break
            if scheduled_tokens <= 0:
                break
            current_ms += self.profile.predict_ms(scheduled_tokens)
        # 实例级 KV 串行通道（stream NIC）会推迟首 token，二级需要把它算进 TTFT
        return max(current_ms, self.kv_busy_until_ms)

    def next_batch_penalty(self, now_ms: float, slo_ttft_ms: float) -> Tuple[float, float]:
        _tokens, finish_ms, completed_ids = self.estimate_next_batch(now_ms)
        if not completed_ids:
            return 0.0, finish_ms
        by_id = {req.request_id: req for req in self.queue}
        penalty = 0.0
        for rid in completed_ids:
            req = by_id[rid]
            deadline = self.deadlines.get(rid, req.arrival_ms + slo_ttft_ms)
            penalty += max(0.0, finish_ms - deadline) / max(1.0, slo_ttft_ms)
        return penalty, finish_ms

    def candidate_evaluation(
        self, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
    ) -> Dict[str, float]:
        """把新请求追加到队尾后，评估整个队列的 TTFT 余量（decode 侧同款思路）。

        按 ``max_num_batched_tokens`` 逐批推进 FIFO 队列（长 prompt 会跨批），
        对本批内完成的每个请求计算 ``deadline - finish``：
        - ``violation_count``：加入新请求后，本实例上 TTFT 违约的请求数；
        - ``min_margin``：所有受影响请求里的最小余量（毫秒，可为负）。

        与 ``estimate_completion_ms`` 的区别：后者只看新请求自身的完成时刻，
        这里同时惩罚「新请求把队列里已有请求挤超时」的实例。
        """
        ordered = self._ordered_queue(max(arrival_ms, self.available_time_ms))
        remaining = [max(0, int(req.remaining_tokens)) for req in ordered]
        deadlines = [
            self.deadlines.get(req.request_id, req.arrival_ms + slo_ttft_ms)
            for req in ordered
        ]
        remaining.append(max(1, int(prompt_tokens)))
        deadlines.append(arrival_ms + slo_ttft_ms)

        current_ms = max(arrival_ms, self.available_time_ms)
        budget_cap = max(1, self.max_num_batched_tokens)
        index = 0
        count = len(remaining)
        violation_count = 0
        min_margin = float("inf")

        while index < count:
            budget = budget_cap
            scheduled = 0
            completed: List[int] = []
            while index < count and budget > 0:
                take = min(remaining[index], budget)
                remaining[index] -= take
                scheduled += take
                budget -= take
                if remaining[index] <= 0:
                    completed.append(index)
                    index += 1
                else:
                    # 当前请求被 token 预算截断，本批到此为止
                    break
            if scheduled <= 0:
                break
            finish_ms = current_ms + self.profile.predict_ms(scheduled)
            for idx in completed:
                margin = deadlines[idx] - finish_ms
                if margin < 0.0:
                    violation_count += 1
                if margin < min_margin:
                    min_margin = margin
            current_ms = finish_ms

        if min_margin == float("inf"):
            # 队列为空时退化为「新请求能否在 deadline 前完成」
            finish_ms = self.profile.predict_ms(max(1, int(prompt_tokens)))
            min_margin = slo_ttft_ms - finish_ms
        return {"violation_count": violation_count, "min_margin": min_margin}

    def run_next_batch(self, now_ms: float, slo_ttft_ms: float) -> List[PrefillCompletion]:
        if not self.queue:
            return []
        start_ms = max(now_ms, self.available_time_ms,
                       min(req.arrival_ms for req in self.queue))
        if self.priority:
            self.queue = deque(self._ordered_queue(start_ms))
            start_ms = max(now_ms, self.available_time_ms, self.queue[0].arrival_ms)
        budget = self.max_num_batched_tokens
        scheduled_tokens = 0
        request_ids: List[str] = []
        completed_runtime: List[PrefillRuntimeRequest] = []

        while self.queue and budget > 0 and self.queue[0].arrival_ms <= start_ms:
            req = self.queue[0]
            tokens = min(req.remaining_tokens, budget)
            if tokens <= 0:
                break
            req.remaining_tokens -= tokens
            req.processed_tokens += tokens
            budget -= tokens
            scheduled_tokens += tokens
            request_ids.append(req.request_id)
            if req.remaining_tokens == 0:
                completed_runtime.append(self.queue.popleft())
            else:
                break

        duration_ms = self.profile.predict_ms(scheduled_tokens)
        end_ms = start_ms + duration_ms
        self.available_time_ms = end_ms
        self.busy_ms += duration_ms
        self.prompt_throughput = scheduled_tokens / max(duration_ms / 1000.0, 1e-9)

        completions = [
            PrefillCompletion(
                request_id=req.request_id,
                instance_id=self.instance_id,
                arrival_ms=req.arrival_ms,
                complete_ms=end_ms,
                ttft_ms=end_ms - req.arrival_ms,
                prompt_tokens=req.prompt_tokens,
            )
            for req in completed_runtime
        ]
        for item in completions:
            self.completed[item.request_id] = item

        self.batches.append(
            PrefillBatch(
                instance_id=self.instance_id,
                start_ms=start_ms,
                end_ms=end_ms,
                scheduled_tokens=scheduled_tokens,
                request_ids=request_ids,
                completed_request_ids=[item.request_id for item in completions],
            )
        )
        self.running_request_ids = set(request_ids)
        return completions

    def start_next_batch(self, now_ms: float, slo_ttft_ms: float) -> Optional[StartedPrefillBatch]:
        if not self.can_start_batch(now_ms):
            return None
        completions = self.run_next_batch(now_ms, slo_ttft_ms)
        if not self.batches:
            return None
        batch = self.batches[-1]
        return StartedPrefillBatch(
            instance_id=self.instance_id,
            start_ms=batch.start_ms,
            end_ms=batch.end_ms,
            request_ids=list(batch.request_ids),
            completions=completions,
        )
