"""Decode 实例执行引擎：连续批处理单步推进与完成记录。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .profiles import TPOTProfile
from .vllm_continuous_batching import DecodeRuntimeRequest, DecodeStep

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
class StartedDecodeStep:
    instance_id: str
    start_ms: float
    end_ms: float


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
