"""网关侧二级调度：在池内选择实例并组织 prefill/decode 批次。

实例级时延 profile 与运行状态分别位于
``instance.execution.profiles`` / ``instance.execution.state``；
此模块仅保留池级调度器，并重导出常用类型以兼容旧引用。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..instance.execution.profiles import (
    TTFTProfile,
    TPOTProfile,
    load_tpot_profile,
    load_ttft_profile,
)
from ..instance.execution.decode_engine import (
    DecodeCompletion,
    DecodeInstanceState,
    StartedDecodeStep,
)
from ..instance.execution.prefill_engine import (
    PrefillCompletion,
    PrefillInstanceState,
    StartedPrefillBatch,
)
from ..instance.execution.vllm_continuous_batching import (
    DecodeRuntimeRequest,
    DecodeStep,
    PrefillBatch,
    PrefillRuntimeRequest,
)


class SLOAwarePrefillPoolSimulator:
    def __init__(
        self,
        pool_name: str,
        profile: TTFTProfile,
        instance_count: int = 2,
        max_num_batched_tokens: int = 4096,
        policy: str = "slo_aware",
        instance_speed_factors=None,
    ):
        self.pool_name = pool_name
        self.policy = policy
        self._rr_index = 0
        factors = list(instance_speed_factors or [])
        self.instances = [
            PrefillInstanceState(
                f"{pool_name}-P{i + 1}",
                (profile.scaled(factors[i]) if i < len(factors) and abs(float(factors[i]) - 1.0) > 1e-9 else profile),
                max_num_batched_tokens=max_num_batched_tokens,
                # 仅 PDSchedule 系策略启用 deadline/PSO 组批；slo_balance 保持 FIFO
                priority=str(policy) in ("slo_margin", "slo_least_load", "pdschedule"),
            )
            for i in range(instance_count)
        ]

    def enqueue(self, request_id: str, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
                priority: int = 1) -> str:
        best = self._select_instance(arrival_ms, prompt_tokens, slo_ttft_ms, priority)
        best.enqueue(request_id, arrival_ms, prompt_tokens, slo_ttft_ms)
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

    def _select_instance(self, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
                         priority: int = 1) -> PrefillInstanceState:
        if self.policy == "slo_balance_v2":
            from .prefill.slo_balance import select_v2

            target, self._rr_index = select_v2(
                self.instances, arrival_ms, prompt_tokens, slo_ttft_ms, self._rr_index, priority,
            )
            return target
        if self.policy == "slo_balance_v3":
            # 历史口径：安全集内按"落后 token 数"最少选实例（真正的负载均衡）
            from .prefill.slo_balance import select_v3

            target, self._rr_index = select_v3(
                self.instances, arrival_ms, prompt_tokens, slo_ttft_ms, self._rr_index, priority,
            )
            return target
        if self.policy in ("slo_balance", "pdschedule"):
            # 混合 SLO 场景：按 tight/medium/loose 分流，RR 无法利用这一信息
            # pdschedule 与 slo_balance 的唯一区别是 PrefillInstanceState.priority
            # 触发的 PSO 组批，选择逻辑必须完全一致才能做干净消融。
            from .prefill.slo_balance import select as select_slo_balance

            target, self._rr_index = select_slo_balance(
                self.instances, arrival_ms, prompt_tokens, slo_ttft_ms, self._rr_index, priority,
            )
            return target
        from .registry import select_prefill_instance

        target, self._rr_index = select_prefill_instance(
            self.policy, self.instances, arrival_ms, prompt_tokens, slo_ttft_ms, self._rr_index,
        )
        return target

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


class SLOAwareDecodePoolSimulator:
    def __init__(
        self,
        pool_name: str,
        profile: TPOTProfile,
        max_decode_req_num: int,
        instance_count: int = 2,
        policy: str = "slo_aware",
        instance_speed_factors=None,
    ):
        per_instance_limit = max(1, int(max_decode_req_num / max(1, instance_count)))
        self.pool_name = pool_name
        self.policy = policy
        self._rr_index = 0
        factors = list(instance_speed_factors or [])
        self.instances = [
            DecodeInstanceState(
                f"{pool_name}-D{i + 1}",
                (profile.scaled(factors[i]) if i < len(factors) and abs(float(factors[i]) - 1.0) > 1e-9 else profile),
                max_active=per_instance_limit,
            )
            for i in range(instance_count)
        ]

    def enqueue(self, request_id: str, kv_ready_ms: float, prompt_tokens: int, response_tokens: int,
                slo_tpot_ms: float, priority: int = 1) -> str:
        req = DecodeRuntimeRequest(
            request_id, kv_ready_ms, prompt_tokens, response_tokens,
            slo_tpot_ms=float(slo_tpot_ms),
        )
        target = self._select_instance(req, slo_tpot_ms, priority)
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

    def _select_instance(self, req: DecodeRuntimeRequest, slo_tpot_ms: float,
                         priority: int = 1) -> DecodeInstanceState:
        if self.policy in ("slo_aware", "pdschedule"):
            from .decode.slo_aware import select as select_slo_aware

            target, self._rr_index = select_slo_aware(
                self.instances, req, slo_tpot_ms, self._rr_index, priority,
            )
            return target
        from .registry import select_decode_instance

        target, self._rr_index = select_decode_instance(
            self.policy, self.instances, req, slo_tpot_ms, self._rr_index,
        )
        return target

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
