"""Offline gateway-level SLO-aware instance schedulers.

The schedulers here mirror the target behavior of the real gateway schedulers:

- Prefill follows the objective used by ``slo_aware_prefill``: batch-level lateness
  penalty with predicted availability and inflight prefill taken into account.
- Decode follows ``decode/slo_aware_decode.py``: prefer safe
  candidate batches, otherwise minimize violations and maximize worst margin.
"""

from __future__ import annotations

import pickle
import sys
import types
import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from .vllm_continuous_batching import (
    DecodeRuntimeRequest,
    DecodeStep,
    PrefillBatch,
    PrefillRuntimeRequest,
)


@dataclass(frozen=True)
class TTFTProfile:
    seconds_per_token: float
    intercept_seconds: float

    def predict_ms(self, tokens: int) -> float:
        return max(0.0, (max(0, int(tokens)) * self.seconds_per_token + self.intercept_seconds) * 1000.0)


@dataclass(frozen=True)
class TPOTProfile:
    d1: float
    d2: float
    d3: float
    d4: float

    def predict_step_ms(self, batch_size: int, context_len: int) -> float:
        pred = (
            self.d1 * max(0, int(batch_size)) * max(0, int(context_len))
            + self.d2 * max(0, int(batch_size))
            + self.d3 * max(0, int(context_len))
            + self.d4
        )
        return max(0.0001, float(pred)) * 1000.0


@dataclass
class PrefillCompletion:
    request_id: str
    instance_id: str
    arrival_ms: float
    complete_ms: float
    ttft_ms: float
    prompt_tokens: int


@dataclass
class DecodeCompletion:
    request_id: str
    instance_id: str
    start_ms: float
    complete_ms: float
    decode_ms: float
    tpot_ms: float
    # 首个生成 token 的完成时刻，用于客户端视角 TTFT
    first_token_ms: float = 0.0


@dataclass
class StartedPrefillBatch:
    instance_id: str
    start_ms: float
    end_ms: float
    request_ids: List[str]
    completions: List[PrefillCompletion]


@dataclass
class StartedDecodeStep:
    instance_id: str
    start_ms: float
    end_ms: float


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

    def enqueue(self, request_id: str, arrival_ms: float, prompt_tokens: int) -> None:
        self.queue.append(
            PrefillRuntimeRequest(
                request_id=request_id,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                remaining_tokens=prompt_tokens,
            )
        )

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
        for req in self.queue:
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
        pending = [req.remaining_tokens for req in self.queue]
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
        return current_ms

    def next_batch_penalty(self, now_ms: float, slo_ttft_ms: float) -> Tuple[float, float]:
        _tokens, finish_ms, completed_ids = self.estimate_next_batch(now_ms)
        if not completed_ids:
            return 0.0, finish_ms
        by_id = {req.request_id: req for req in self.queue}
        penalty = 0.0
        for rid in completed_ids:
            req = by_id[rid]
            deadline = req.arrival_ms + slo_ttft_ms
            penalty += max(0.0, finish_ms - deadline) / max(1.0, slo_ttft_ms)
        return penalty, finish_ms

    def run_next_batch(self, now_ms: float, slo_ttft_ms: float) -> List[PrefillCompletion]:
        if not self.queue:
            return []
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


class SLOAwarePrefillPoolSimulator:
    def __init__(
        self,
        pool_name: str,
        profile: TTFTProfile,
        instance_count: int = 2,
        max_num_batched_tokens: int = 4096,
        policy: str = "slo_aware",
    ):
        self.pool_name = pool_name
        self.policy = policy
        self._rr_index = 0
        self.instances = [
            PrefillInstanceState(f"{pool_name}-P{i + 1}", profile, max_num_batched_tokens=max_num_batched_tokens)
            for i in range(instance_count)
        ]

    def enqueue(self, request_id: str, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float) -> str:
        best = self._select_instance(arrival_ms, prompt_tokens, slo_ttft_ms)
        best.enqueue(request_id, arrival_ms, prompt_tokens)
        return best.instance_id

    def enqueue_to_instance(
        self,
        instance_id: str,
        request_id: str,
        arrival_ms: float,
        prompt_tokens: int,
    ) -> None:
        self.get_instance(instance_id).enqueue(request_id, arrival_ms, prompt_tokens)

    def get_instance(self, instance_id: str) -> PrefillInstanceState:
        for instance in self.instances:
            if instance.instance_id == instance_id:
                return instance
        raise ValueError(f"unknown prefill instance: {instance_id}")

    def complete_batch(self, instance_id: str, request_ids: List[str]) -> None:
        self.get_instance(instance_id).complete_running_batch(request_ids)

    def _select_instance(self, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float) -> PrefillInstanceState:
        if self.policy == "round_robin":
            target = self.instances[self._rr_index % len(self.instances)]
            self._rr_index += 1
            return target
        if self.policy == "least_load":
            return min(self.instances, key=lambda inst: (inst.prompt_throughput, inst.instance_id))
        if self.policy == "slo_aware_simple":
            # 简化版 SLO-aware：只预测“当前请求加入该实例后”的完成时刻，
            # 盈余 = deadline - 预测完成时刻。全部达标时选盈余最大者，
            # 全部违约时同一指标等价于选择违约量最小者。
            deadline_ms = arrival_ms + slo_ttft_ms
            return min(
                self.instances,
                key=lambda inst: (
                    -(deadline_ms - inst.estimate_completion_ms(arrival_ms, prompt_tokens)),
                    len(inst.queue),
                    inst.instance_id,
                ),
            )
        if self.policy == "slo_balance":
            # 二级 Prefill 均衡策略：
            #   1) 用 estimate_completion_ms 预测新请求的 TTFT，按 deadline 划出 safe；
            #   2) safe 内优先选“加入后待处理 token 最少”的实例，实现 token 负载均衡；
            #   3) 全部超时时，先尽量接近达标，再按 token 负载均衡。
            deadline_ms = arrival_ms + slo_ttft_ms
            scored = []
            for inst in self.instances:
                finish_ms = inst.estimate_completion_ms(arrival_ms, prompt_tokens)
                margin_ms = deadline_ms - finish_ms
                outstanding = sum(max(0, q.remaining_tokens) for q in inst.queue)
                after_tokens = outstanding + max(1, int(prompt_tokens))
                scored.append((margin_ms, after_tokens, inst))
            safe = [item for item in scored if item[0] >= 0.0]
            if safe:
                # 安全优先；安全集合内先均衡 token，再保留更大的 TTFT 余量
                _, _, inst = min(
                    safe,
                    key=lambda item: (item[1], -item[0], item[2].instance_id),
                )
            else:
                # 全部超时：选违约最少（余量最大）的，其次均衡 token
                _, _, inst = min(
                    scored,
                    key=lambda item: (-item[0], item[1], item[2].instance_id),
                )
            return inst
        if self.policy != "slo_aware":
            raise ValueError(f"unknown prefill instance policy: {self.policy}")
        best = min(
            self.instances,
            key=lambda inst: (
                inst.next_batch_penalty(arrival_ms, slo_ttft_ms)[0],
                inst.next_batch_penalty(arrival_ms, slo_ttft_ms)[1],
                len(inst.queue),
            ),
        )
        return best

    def drain_until_idle(self, slo_ttft_ms: float) -> List[PrefillCompletion]:
        completions: List[PrefillCompletion] = []
        while any(inst.has_work() for inst in self.instances):
            candidates = [inst for inst in self.instances if inst.has_work()]
            inst = min(candidates, key=lambda item: (item.available_time_ms, item.queue[0].arrival_ms))
            now_ms = max(inst.available_time_ms, inst.queue[0].arrival_ms)
            completions.extend(inst.run_next_batch(now_ms, slo_ttft_ms))
            inst.complete_running_batch(inst.batches[-1].request_ids)
        return completions

    def start_ready_batches(self, now_ms: float, slo_ttft_ms: float) -> List[StartedPrefillBatch]:
        started: List[StartedPrefillBatch] = []
        for inst in self.instances:
            batch = inst.start_next_batch(now_ms, slo_ttft_ms)
            if batch is not None:
                started.append(batch)
        return started


@dataclass
class DecodeInstanceState:
    instance_id: str
    profile: TPOTProfile
    max_active: int
    waiting: Deque[DecodeRuntimeRequest] = field(default_factory=deque)
    active: List[DecodeRuntimeRequest] = field(default_factory=list)
    next_time_ms: float = 0.0
    busy_ms: float = 0.0
    generate_throughput: float = 0.0
    steps: List[DecodeStep] = field(default_factory=list)
    completed: Dict[str, DecodeCompletion] = field(default_factory=dict)
    running_step: Optional[DecodeStep] = None
    # 复刻 distserve.py 的 gen_tps：累计生成 token 数 + 1s 采样、3s 滑动窗口
    gen_tokens_total: int = 0
    gen_samples: Deque[Tuple[float, int]] = field(default_factory=deque)
    gen_tps: Optional[float] = None

    def candidate_evaluation(self, request: DecodeRuntimeRequest, slo_tpot_ms: float) -> Dict[str, float]:
        candidate = [*self.active, request]
        batch_size = max(1, len(candidate))
        violation_count = 0
        min_margin = float("inf")
        for item in candidate:
            context_len = item.prompt_tokens + item.generated_tokens
            pred_tpot_ms = self.profile.predict_step_ms(batch_size, context_len)
            margin = slo_tpot_ms - pred_tpot_ms
            if margin < 0:
                violation_count += 1
            min_margin = min(min_margin, margin)
        return {"violation_count": violation_count, "min_margin": min_margin}

    def slo_balance_evaluation(
        self, request: DecodeRuntimeRequest, slo_tpot_ms: float,
    ) -> Dict[str, float]:
        """复现 PDSchedule ``slo_aware_decode`` 的候选批评估。

        - 候选批 = active + waiting + 新请求（等价于账本里的全部在途请求）；
        - context_len = prompt_tokens + response_tokens（生成到底的最坏上下文）；
        - 每个请求使用各自的 ``slo_tpot_ms``；缺失时回退到新请求的 SLO。
        """
        candidate = [*self.active, *self.waiting, request]
        batch_size = max(1, len(candidate))
        violation_count = 0
        min_margin = float("inf")
        for item in candidate:
            slo = float(getattr(item, "slo_tpot_ms", 0.0) or 0.0)
            if slo <= 0.0:
                slo = float(slo_tpot_ms)
            context_len = max(0, int(item.prompt_tokens)) + max(0, int(item.response_tokens))
            predicted_ms = float(self.profile.predict_step_ms(batch_size, context_len))
            margin = slo - predicted_ms
            if margin < 0.0:
                violation_count += 1
            min_margin = min(min_margin, margin)
        return {
            "batch_size": batch_size,
            "violation_count": violation_count,
            "min_margin": min_margin,
        }

    def estimate_tpot_if_added(self, request: DecodeRuntimeRequest, slo_tpot_ms: float) -> Tuple[float, float]:
        """预测把请求加入本实例后的单步耗时，以及它相对 TPOT SLO 的盈余（毫秒）。

        批大小保守地取 active + waiting + 1，把排队中的请求也计入下一轮
        continuous batching，避免只看 active 而低估积压实例的 TPOT。
        """
        batch_size = max(1, len(self.active) + len(self.waiting) + 1)
        context_len = request.prompt_tokens + request.generated_tokens
        predicted_ms = self.profile.predict_step_ms(batch_size, context_len)
        return predicted_ms, slo_tpot_ms - predicted_ms

    def load_score(self) -> int:
        running_batch_size = len(self.running_step.request_ids) if self.running_step is not None else 0
        return len(self.active) + len(self.waiting) + running_batch_size

    def effective_request_load(self) -> int:
        """Count each active/waiting/running request exactly once."""
        request_ids = {req.request_id for req in self.active}
        request_ids.update(req.request_id for req in self.waiting)
        if self.running_step is not None:
            request_ids.update(self.running_step.request_ids)
        return len(request_ids)

    # ---- DistServe 口径的 gen_tps（/metrics 1s 轮询 + 3s 窗口） ----
    def record_generated_tokens(self, count: int, now_ms: float) -> None:
        """一个 decode step 完成后累计新增生成的 token 数。"""
        self.gen_tokens_total += max(0, int(count))
        self._ensure_gen_samples(now_ms)
        if self.gen_samples:
            t, _ = self.gen_samples[-1]
            self.gen_samples[-1] = (t, self.gen_tokens_total)
        else:
            self.gen_samples.append((now_ms, self.gen_tokens_total))
        self._refresh_gen_tps()

    def _ensure_gen_samples(self, now_ms: float) -> None:
        """按 1s 采样点补齐窗口内的累计值，模拟后台轮询（空闲时速率自然衰减）。"""
        if not self.gen_samples:
            self.gen_samples.append((now_ms, self.gen_tokens_total))
            return
        while self.gen_samples[-1][0] + 1000.0 <= now_ms:
            last_t, _ = self.gen_samples[-1]
            self.gen_samples.append((last_t + 1000.0, self.gen_tokens_total))
        while self.gen_samples and now_ms - self.gen_samples[0][0] > 3000.0:
            self.gen_samples.popleft()

    def _refresh_gen_tps(self) -> None:
        if len(self.gen_samples) >= 2:
            t0, v0 = self.gen_samples[0]
            t1, v1 = self.gen_samples[-1]
            dt = (t1 - t0) / 1000.0
            self.gen_tps = max(0.0, (v1 - v0) / dt) if dt > 0 else 0.0

    def gen_tps_at(self, now_ms: float) -> Optional[float]:
        """返回选择时刻的 gen_tps；无样本时返回 None（主脚本用 active 兜底）。"""
        self._ensure_gen_samples(now_ms)
        self._refresh_gen_tps()
        return self.gen_tps

    def enqueue(self, req: DecodeRuntimeRequest) -> None:
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.running_step or self.waiting or self.active)

    def can_start_step(self, now_ms: float) -> bool:
        if self.running_step is not None:
            return False
        if not self.active and self.waiting and self.waiting[0].kv_ready_ms > now_ms:
            return False
        return bool(self.active or self.waiting)

    def start_next_step(self, now_ms: float) -> Optional[StartedDecodeStep]:
        if not self.can_start_step(now_ms):
            return None
        if not self.active and self.waiting:
            self.next_time_ms = max(self.next_time_ms, self.waiting[0].kv_ready_ms, now_ms)
        else:
            self.next_time_ms = max(self.next_time_ms, now_ms)

        while (
            self.waiting
            and self.waiting[0].kv_ready_ms <= self.next_time_ms
        ):
            req = self.waiting.popleft()
            req.start_ms = self.next_time_ms
            self.active.append(req)

        if not self.active:
            return None

        batch_size = len(self.active)
        step_ms = max(
            self.profile.predict_step_ms(batch_size, req.prompt_tokens + req.generated_tokens)
            for req in self.active
        )
        start_ms = self.next_time_ms
        end_ms = start_ms + step_ms
        self.busy_ms += step_ms
        self.generate_throughput = batch_size / max(step_ms / 1000.0, 1e-9)
        self.running_step = DecodeStep(
            instance_id=self.instance_id,
            start_ms=start_ms,
            end_ms=end_ms,
            batch_size=batch_size,
            request_ids=[req.request_id for req in self.active],
        )
        self.steps.append(self.running_step)
        self.next_time_ms = end_ms
        return StartedDecodeStep(self.instance_id, start_ms, end_ms)

    def complete_running_step(self) -> List[DecodeCompletion]:
        if self.running_step is None:
            return []
        step = self.running_step
        self.running_step = None
        # 本步每条 active 请求各生成 1 个 token，用于 gen_tps 统计
        self.record_generated_tokens(len(step.request_ids), step.end_ms)
        completions: List[DecodeCompletion] = []
        still_active: List[DecodeRuntimeRequest] = []
        step_ms = step.end_ms - step.start_ms
        step_ids = set(step.request_ids)
        for req in self.active:
            if req.request_id not in step_ids:
                still_active.append(req)
                continue
            req.generated_tokens += 1
            if req.first_token_ms is None:
                # 第一个 token 在本步结束时产出，即客户端看到首 token 的时刻
                req.first_token_ms = step.end_ms
            req.tpot_sum_ms += step_ms
            req.tpot_steps += 1
            if req.generated_tokens >= req.response_tokens:
                complete = DecodeCompletion(
                    request_id=req.request_id,
                    instance_id=self.instance_id,
                    start_ms=req.start_ms if req.start_ms is not None else step.start_ms,
                    complete_ms=step.end_ms,
                    decode_ms=step.end_ms - (req.start_ms if req.start_ms is not None else step.start_ms),
                    tpot_ms=req.tpot_sum_ms / max(1, req.tpot_steps),
                    first_token_ms=req.first_token_ms or step.end_ms,
                )
                self.completed[req.request_id] = complete
                completions.append(complete)
            else:
                still_active.append(req)
        self.active = still_active
        return completions

    def run_until_idle(self, slo_tpot_ms: float) -> List[DecodeCompletion]:
        completions: List[DecodeCompletion] = []
        while self.waiting or self.active:
            if not self.active and self.waiting:
                self.next_time_ms = max(self.next_time_ms, self.waiting[0].kv_ready_ms)
            while (
                self.waiting
                and self.waiting[0].kv_ready_ms <= self.next_time_ms
            ):
                req = self.waiting.popleft()
                req.start_ms = self.next_time_ms
                self.active.append(req)

            if not self.active:
                continue

            batch_size = len(self.active)
            step_ms = max(
                self.profile.predict_step_ms(batch_size, req.prompt_tokens + req.generated_tokens)
                for req in self.active
            )
            start_ms = self.next_time_ms
            end_ms = start_ms + step_ms
            self.busy_ms += step_ms
            self.generate_throughput = batch_size / max(step_ms / 1000.0, 1e-9)
            self.steps.append(
                DecodeStep(
                    instance_id=self.instance_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    batch_size=batch_size,
                    request_ids=[req.request_id for req in self.active],
                )
            )

            still_active: List[DecodeRuntimeRequest] = []
            for req in self.active:
                req.generated_tokens += 1
                req.tpot_sum_ms += step_ms
                req.tpot_steps += 1
                if req.generated_tokens >= req.response_tokens:
                    complete = DecodeCompletion(
                        request_id=req.request_id,
                        instance_id=self.instance_id,
                        start_ms=req.start_ms if req.start_ms is not None else start_ms,
                        complete_ms=end_ms,
                        decode_ms=end_ms - (req.start_ms if req.start_ms is not None else start_ms),
                        tpot_ms=req.tpot_sum_ms / max(1, req.tpot_steps),
                    )
                    self.completed[req.request_id] = complete
                    completions.append(complete)
                else:
                    still_active.append(req)
            self.active = still_active
            self.next_time_ms = end_ms
        return completions


class SLOAwareDecodePoolSimulator:
    def __init__(
        self,
        pool_name: str,
        profile: TPOTProfile,
        max_decode_req_num: int,
        instance_count: int = 2,
        policy: str = "slo_aware",
    ):
        per_instance_limit = max(1, int(max_decode_req_num / max(1, instance_count)))
        self.pool_name = pool_name
        self.policy = policy
        self._rr_index = 0
        self.instances = [
            DecodeInstanceState(f"{pool_name}-D{i + 1}", profile, max_active=per_instance_limit)
            for i in range(instance_count)
        ]

    def enqueue(self, request_id: str, kv_ready_ms: float, prompt_tokens: int, response_tokens: int, slo_tpot_ms: float) -> str:
        req = DecodeRuntimeRequest(
            request_id, kv_ready_ms, prompt_tokens, response_tokens,
            slo_tpot_ms=float(slo_tpot_ms),
        )
        target = self._select_instance(req, slo_tpot_ms)
        target.enqueue(req)
        return target.instance_id

    def enqueue_to_instance(
        self,
        instance_id: str,
        request_id: str,
        kv_ready_ms: float,
        prompt_tokens: int,
        response_tokens: int,
        slo_tpot_ms: float = 0.0,
    ) -> None:
        req = DecodeRuntimeRequest(
            request_id, kv_ready_ms, prompt_tokens, response_tokens,
            slo_tpot_ms=float(slo_tpot_ms),
        )
        self.get_instance(instance_id).enqueue(req)

    def get_instance(self, instance_id: str) -> DecodeInstanceState:
        for instance in self.instances:
            if instance.instance_id == instance_id:
                return instance
        raise ValueError(f"unknown decode instance: {instance_id}")

    def _select_instance(self, req: DecodeRuntimeRequest, slo_tpot_ms: float) -> DecodeInstanceState:
        if self.policy == "round_robin":
            target = self.instances[self._rr_index % len(self.instances)]
            self._rr_index += 1
            return target
        if self.policy == "least_load":
            return min(self.instances, key=lambda inst: (inst.generate_throughput, inst.instance_id))
        if self.policy == "slo_aware_simple":
            # 简化版 SLO-aware：只预测“当前请求加入该实例后”的单步耗时，
            # 盈余 = TPOT SLO - 预测 TPOT。全部达标取盈余最大，全部违约取违约最小。
            return min(
                self.instances,
                key=lambda inst: (
                    -inst.estimate_tpot_if_added(req, slo_tpot_ms)[1],
                    inst.load_score(),
                    inst.instance_id,
                ),
            )
        if self.policy == "slo_balance":
            return self._select_balance_instance(req, slo_tpot_ms)
        if self.policy not in ("slo_aware", "slo_aware_least_load_safe"):
            raise ValueError(f"unknown decode instance policy: {self.policy}")
        evaluations = [(inst, inst.candidate_evaluation(req, slo_tpot_ms)) for inst in self.instances]
        safe = [(inst, ev) for inst, ev in evaluations if ev["violation_count"] == 0]
        if safe:
            if self.policy == "slo_aware_least_load_safe":
                target = min(safe, key=lambda pair: (pair[0].load_score(), -pair[1]["min_margin"], pair[0].instance_id))[0]
            else:
                target = max(safe, key=lambda pair: (pair[1]["min_margin"], -len(pair[0].active), -len(pair[0].waiting)))[0]
        else:
            target = max(evaluations, key=lambda pair: (-pair[1]["violation_count"], pair[1]["min_margin"]))[0]
        return target

    def _select_balance_instance(
        self, req: DecodeRuntimeRequest, slo_tpot_ms: float,
    ) -> DecodeInstanceState:
        """完全复现 PDSchedule ``slo_aware_decode``：

        * safe（0 违规）：选 ``(在途请求数, 生成吞吐, instance_id)`` 最小的；
          并列时取 ``min_margin`` 更大的；
        * 无 safe：违规数最少 -> ``min_margin`` 最大 -> 负载最低；
        * 全部不可预测：回退最低生成吞吐。
        """
        best_safe: Optional[Tuple[DecodeInstanceState, Dict[str, float]]] = None
        best_unsafe: Optional[Tuple[DecodeInstanceState, Dict[str, float]]] = None

        for inst in self.instances:
            evaluation = inst.slo_balance_evaluation(req, slo_tpot_ms)
            load_score = (
                len(inst.active) + len(inst.waiting),
                inst.generate_throughput,
                inst.instance_id,
            )
            evaluation["load_score"] = load_score
            if evaluation["violation_count"] == 0:
                if (
                    best_safe is None
                    or load_score < best_safe[1]["load_score"]
                    or (
                        load_score == best_safe[1]["load_score"]
                        and evaluation["min_margin"] > best_safe[1]["min_margin"]
                    )
                ):
                    best_safe = (inst, evaluation)
                continue
            if (
                best_unsafe is None
                or evaluation["violation_count"] < best_unsafe[1]["violation_count"]
                or (
                    evaluation["violation_count"] == best_unsafe[1]["violation_count"]
                    and evaluation["min_margin"] > best_unsafe[1]["min_margin"]
                )
                or (
                    evaluation["violation_count"] == best_unsafe[1]["violation_count"]
                    and evaluation["min_margin"] == best_unsafe[1]["min_margin"]
                    and load_score < best_unsafe[1]["load_score"]
                )
            ):
                best_unsafe = (inst, evaluation)

        chosen = best_safe or best_unsafe
        if chosen is not None:
            return chosen[0]
        return min(
            self.instances,
            key=lambda inst: (inst.generate_throughput, inst.instance_id),
        )

    def drain_until_idle(self, slo_tpot_ms: float) -> List[DecodeCompletion]:
        completions: List[DecodeCompletion] = []
        for inst in self.instances:
            completions.extend(inst.run_until_idle(slo_tpot_ms))
        return completions

    def start_ready_steps(self, now_ms: float) -> List[StartedDecodeStep]:
        started: List[StartedDecodeStep] = []
        for inst in self.instances:
            step = inst.start_next_step(now_ms)
            if step is not None:
                started.append(step)
        return started

    def complete_step(self, instance_id: str) -> List[DecodeCompletion]:
        for inst in self.instances:
            if inst.instance_id == instance_id:
                return inst.complete_running_step()
        return []


def _install_sklearn_stubs() -> Dict[str, Optional[types.ModuleType]]:
    """无 sklearn 环境下用于反序列化 profile 的桩类。"""

    class _SklearnStub:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __setstate__(self, state: dict) -> None:
            self.__dict__.update(state)

    module_names = [
        "sklearn", "sklearn.linear_model", "sklearn.linear_model._base",
        "sklearn.linear_model._stochastic_gradient", "sklearn.preprocessing",
        "sklearn.preprocessing._data", "sklearn.utils", "sklearn.utils._joblib",
    ]
    previous = {name: sys.modules.get(name) for name in module_names}
    for name in module_names:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["sklearn.linear_model._base"].LinearRegression = _SklearnStub
    sys.modules["sklearn.preprocessing._data"].StandardScaler = _SklearnStub
    sys.modules["sklearn.linear_model._stochastic_gradient"].SGDRegressor = _SklearnStub
    return previous


def _load_profile_pickle(path: Path):
    """加载 profile；缺少 sklearn 时注入桩类后重试，兼容纯净环境。"""
    try:
        with path.open("rb") as handle:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pickle.load(handle)
    except ModuleNotFoundError as exc:
        if not str(exc).endswith("'sklearn'"):
            raise

    installed = _install_sklearn_stubs()
    try:
        with path.open("rb") as handle:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pickle.load(handle)
    finally:
        for name, previous in installed.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def load_ttft_profile(path: Path) -> TTFTProfile:
    state = _load_profile_pickle(path)
    coeffs = state.get("coeffs", {}) if isinstance(state, dict) else {}
    return TTFTProfile(float(coeffs["tokens"]), float(coeffs["d"]))


def load_tpot_profile(path: Path) -> TPOTProfile:
    state = _load_profile_pickle(path)
    coeffs = state.get("coeffs", {}) if isinstance(state, dict) else {}
    return TPOTProfile(float(coeffs["d1"]), float(coeffs["d2"]), float(coeffs["d3"]), float(coeffs["d4"]))
