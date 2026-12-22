"""slo_order_pso：PSO 排全局顺序 → 虚拟负载分配实例 → 组 batch 算 goodput。

严格按照用户要求：
1. PSO 粒子 = N 维 [0,1] float → 排序权重 → 全局顺序 S = [r1, r2, ..., rN]
2. 评估函数里：按 S 的顺序，逐个请求用"虚拟负载最小"选实例
   - virtual_load[inst] 初始 = inflight_tokens
   - 按 S 顺序遍历每个请求
   - 选 virtual_load 最小的实例（和参考实现 _assign_pending_to_instances 完全一样，不要 sticky）
   - 选完立刻更新 virtual_load[inst] += req.prompt_tokens
3. 每实例内按分配到的顺序（就是 S 中落在该实例的部分）显式切 batch（按 4096 cap）、逐 batch 推进时间、算 goodput
4. 优化目标只用 goodput
5. 种子包含 FCFS（到达顺序）、LS、SJF、LPT

和参考实现的差异：
- 参考实现：先分配（虚拟负载）→ 每实例内 PSO 排序
- 本方案：PSO 排全局顺序 → 评估时按虚拟负载分配实例
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from .slo_instance_scheduler import PrefillInstanceState

DEFAULT_BUDGET = 400
DEFAULT_MAX_ITERATIONS = 15
DEFAULT_PARTICLES = 20

Plan = Dict[str, List[str]]


class PendingRequest:
    __slots__ = ("request_id", "arrival_ms", "prompt_tokens", "slo_ttft_ms",
                 "source_instance_id", "remaining_tokens")

    def __init__(self, rid: str, arr: float, toks: int, slo: float,
                 source: Optional[str] = None, remaining: Optional[int] = None):
        self.request_id = rid
        self.arrival_ms = arr
        self.prompt_tokens = toks
        self.slo_ttft_ms = slo
        self.source_instance_id = source
        self.remaining_tokens = toks if remaining is None else remaining

    @property
    def deadline_ms(self) -> float:
        return self.arrival_ms + self.slo_ttft_ms


def _split_ordered_requests(
    ordered: Sequence[PendingRequest],
    cap: int,
    first_batch_budget: int,
) -> List[List[PendingRequest]]:
    batches: List[List[PendingRequest]] = []
    current: List[PendingRequest] = []
    current_tokens = 0
    current_budget = first_batch_budget if first_batch_budget > 0 else cap
    for req in ordered:
        req_tokens = max(0, int(req.prompt_tokens))
        over_budget = current_tokens + req_tokens > current_budget
        if current and over_budget:
            batches.append(current)
            current = []
            current_tokens = 0
            current_budget = cap
        current.append(req)
        current_tokens += req_tokens
        if current_tokens >= current_budget:
            batches.append(current)
            current = []
            current_tokens = 0
            current_budget = cap
    if current:
        batches.append(current)
    return batches


def _assign_by_virtual_load(
    order: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
) -> Dict[str, List[PendingRequest]]:
    """按参考实现的 _assign_pending_to_instances 逻辑，按顺序逐个请求选虚拟负载最小的实例。

    不要 sticky——这是 PSO 评估里的纯函数，每次独立分配。
    """
    virtual_load: Dict[str, int] = {
        inst.instance_id: sum(q.remaining_tokens for q in inst.queue)
        for inst in instances
    }
    availability: Dict[str, float] = {
        inst.instance_id: inst.available_time_ms for inst in instances
    }

    assigned: Dict[str, List[PendingRequest]] = {
        inst.instance_id: [] for inst in instances
    }

    for req in order:
        target = min(
            instances,
            key=lambda inst: (
                virtual_load[inst.instance_id],
                availability[inst.instance_id],
                inst.instance_id,
            ),
        )
        assigned[target.instance_id].append(req)
        virtual_load[target.instance_id] += req.prompt_tokens

    return assigned


def _calc_next_batch_penalty(
    queue: Sequence,
    avail_ms: float,
    cap: int,
    profile,
    now_ms: float,
    slo_ttft_ms: float,
) -> Tuple[float, float]:
    """复刻 PrefillInstanceState.next_batch_penalty：只看下一个 batch 的 deadline violation 之和。"""
    if not queue:
        return 0.0, avail_ms
    start_ms = max(now_ms, avail_ms, queue[0].arrival_ms)
    budget = cap
    scheduled_tokens = 0
    completed = []
    for req in queue:
        if req.arrival_ms > start_ms or budget <= 0:
            break
        take = min(req.remaining_tokens, budget)
        if take <= 0:
            continue
        budget -= take
        scheduled_tokens += take
        if req.remaining_tokens <= take:
            completed.append(req)
        if budget <= 0:
            break
    end_ms = start_ms + profile.predict_ms(scheduled_tokens)
    penalty = 0.0
    for req in completed:
        deadline = req.arrival_ms + slo_ttft_ms
        penalty += max(0.0, end_ms - deadline) / max(1.0, slo_ttft_ms)
    return penalty, end_ms


def _assign_by_sa_penalty(
    order: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
) -> Dict[str, List[PendingRequest]]:
    """按 SA 的 next_batch_penalty 选实例：与 SA 的 _select_instance 主路径一致。

    SA 的选择键 = (penalty, finish_ms, len(queue))，这里额外用 instance_id 做稳定 tiebreak。
    每分配一个请求，立刻 append 到对应实例的克隆队列，使后续请求能看到累积效果。
    """
    state = {}
    for inst in instances:
        state[inst.instance_id] = {
            "queue": list(inst.queue),
            "avail": inst.available_time_ms,
            "cap": max(1, inst.max_num_batched_tokens),
            "profile": inst.profile,
        }
    assigned: Dict[str, List[PendingRequest]] = {inst.instance_id: [] for inst in instances}

    for req in order:
        best_iid = None
        best_key = None
        for inst in instances:
            s = state[inst.instance_id]
            penalty, finish_ms = _calc_next_batch_penalty(
                s["queue"], s["avail"], s["cap"], s["profile"],
                req.arrival_ms, req.slo_ttft_ms,
            )
            key = (penalty, finish_ms, len(s["queue"]), inst.instance_id)
            if best_key is None or key < best_key:
                best_key = key
                best_iid = inst.instance_id
        assigned[best_iid].append(req)
        state[best_iid]["queue"].append(req)

    return assigned


def _evaluate_instance(queue_new: Sequence[PendingRequest], inst, now_ms: float, cap: int) -> int:
    """复刻 run_next_batch 的逐批执行：先跑 inflight，再跑新分配请求。

    与真实执行的三个对齐点：
    1. 每批只收 arrival_ms <= 本批 start_ms 的请求（队头未到达则等待）
    2. 长请求跨批截断（remaining 递减，不整块丢弃）
    3. budget 每批满额 cap（inflight 已计入 available_time_ms，不再重复扣减）

    只对新分配请求（queue_new）计算 goodput。
    """
    if not queue_new:
        return 0
    entries = []  # (arrival_ms, tokens, deadline_or_None)
    for q in inst.queue:
        entries.append((q.arrival_ms, max(0, int(q.remaining_tokens)), None))
    for r in queue_new:
        entries.append((r.arrival_ms, max(0, int(r.prompt_tokens)), r.deadline_ms))
    if not entries:
        return 0

    remaining = [e[1] for e in entries]
    avail = max(now_ms, inst.available_time_ms)
    predict = inst.profile.predict_ms
    n = len(entries)
    i = 0
    goodput = 0
    guard = 0
    while i < n:
        guard += 1
        if guard > 4 * n + 64:
            break
        start_ms = max(avail, entries[i][0])
        budget = cap
        scheduled = 0
        j = i
        completed = []
        while j < n and budget > 0:
            if entries[j][0] > start_ms:
                break
            take = min(remaining[j], budget)
            if take <= 0:
                j += 1
                continue
            remaining[j] -= take
            budget -= take
            scheduled += take
            if remaining[j] == 0:
                completed.append(j)
                j += 1
            else:
                break
        if scheduled == 0:
            break
        end_ms = start_ms + predict(scheduled)
        for k in completed:
            dl = entries[k][2]
            if dl is not None and end_ms <= dl:
                goodput += entries[k][1]
        avail = end_ms
        i = j
    return goodput


def _evaluate_order(
    order: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
    assign_fn,
) -> int:
    """给定全局顺序，按指定分配逻辑选实例，再复刻真实执行算 goodput。"""
    cap = max(1, max(inst.max_num_batched_tokens for inst in instances))

    assigned = assign_fn(order, instances)

    goodput = 0
    for inst in instances:
        goodput += _evaluate_instance(assigned.get(inst.instance_id, []), inst, now_ms, cap)

    return goodput


def slo_order_pso(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
    budget: int = DEFAULT_BUDGET,
    last_order: Optional[Sequence[str]] = None,
    rng: Optional[random.Random] = None,
    max_window: int = 99999,
    patience: int = 8,
    stats: Optional[Dict[str, float]] = None,
    order_sink: Optional[List[str]] = None,
) -> Plan:
    """PSO 排全局顺序 → 评估时用虚拟负载分配 → 组 batch 算 goodput。

    粒子 N 维 [0,1] float，排序后得到全局顺序。
    评估函数里按这个顺序用虚拟负载分配实例，再算 goodput。
    种子包含 FCFS（到达顺序），所以 goodput 理论上 ≥ FCFS + 虚拟负载分配。
    """
    if not pending:
        return {inst.instance_id: [] for inst in instances}

    rng = rng or random.Random(0)

    # 选实例逻辑：virtual_load（虚拟负载）或 sa_penalty（SA 的 next_batch_penalty）
    import os as _os
    _assign_mode = _os.environ.get("SLO_ASSIGN_MODE", "virtual_load")
    assign_fn = _assign_by_sa_penalty if _assign_mode == "sa_penalty" else _assign_by_virtual_load

    req_list = list(pending)
    n = len(req_list)

    def _keys(order: Sequence[PendingRequest]) -> List[float]:
        size = max(1, len(order))
        return [(i + 0.5) / size for i in range(size)]

    def _perturb(keys: Sequence[float]) -> List[float]:
        mutated = list(keys)
        if len(mutated) < 2:
            return mutated
        a, b = rng.sample(range(len(mutated)), 2)
        mutated[a], mutated[b] = mutated[b], mutated[a]
        return mutated

    def _decode(keys: Sequence[float]) -> List[PendingRequest]:
        ordered = sorted(zip(keys, req_list), key=lambda x: x[0])
        return [r for _, r in ordered]

    def _score(keys: Sequence[float]) -> int:
        order = _decode(keys)
        return _evaluate_order(order, instances, now_ms, assign_fn)

    # ── 种子：LS + SJF + FCFS + LPT ──
    def ls_key(r: PendingRequest) -> Tuple[float, int, str]:
        # LS：slack 最小（deadline - 单独跑的 finish）
        # 单独跑的 finish ≈ predict_ms(r.prompt_tokens)
        # 但需要 profile，我们用简化版：r.deadline_ms 最早的优先
        return (r.deadline_ms, -r.prompt_tokens, r.request_id)

    seed_orders: List[List[PendingRequest]] = [
        sorted(req_list, key=ls_key),                                            # LS
        sorted(req_list, key=lambda r: (r.prompt_tokens, r.request_id)),         # SJF
        sorted(req_list, key=lambda r: (r.arrival_ms, r.request_id)),            # FCFS
        sorted(req_list, key=lambda r: (-r.prompt_tokens, r.request_id)),       # LPT
    ]

    # 去重
    unique_seeds: List[List[PendingRequest]] = []
    seen = set()
    for s in seed_orders:
        sig = tuple(r.request_id for r in s)
        if sig not in seen:
            seen.add(sig)
            unique_seeds.append(s)

    # ── PSO 初始化 ──
    particle_count = min(DEFAULT_PARTICLES, max(4, n))
    particle_count = max(particle_count, len(unique_seeds))

    positions: List[List[float]] = [_keys(s) for s in unique_seeds]
    while len(positions) < particle_count:
        base = positions[rng.randrange(len(positions))]
        positions.append(_perturb(base))

    velocities: List[List[float]] = [
        [rng.uniform(-0.05, 0.05) for _ in range(n)] for _ in positions
    ]
    personal_best = [list(p) for p in positions]
    personal_score: List[Optional[int]] = [None] * len(positions)
    best_score: Optional[int] = None
    best_keys: Optional[List[float]] = None
    evaluations = 0

    max_iter = DEFAULT_MAX_ITERATIONS
    w, c1, c2 = 0.72, 1.49, 1.49

    for iteration in range(max_iter):
        improved = False
        for idx in range(len(positions)):
            if evaluations >= budget:
                break
            score = _score(positions[idx])
            evaluations += 1
            if personal_score[idx] is None or score > personal_score[idx]:
                personal_score[idx] = score
                personal_best[idx] = list(positions[idx])
            if best_score is None or score > best_score:
                best_score = score
                best_keys = list(positions[idx])
                improved = True
        if evaluations >= budget or not improved:
            break
        if best_score is None:
            break
        gbest = None
        for idx, sc in enumerate(personal_score):
            if sc == best_score:
                gbest = positions[idx]
                break
        gbest = gbest or positions[0]
        for idx in range(len(positions)):
            for d in range(n):
                r1, r2 = rng.random(), rng.random()
                velocities[idx][d] = (
                    w * velocities[idx][d]
                    + c1 * r1 * (personal_best[idx][d] - positions[idx][d])
                    + c2 * r2 * (gbest[d] - positions[idx][d])
                )
                positions[idx][d] = min(1.0, max(0.0, positions[idx][d] + velocities[idx][d]))

    # ── 解码最佳全局顺序，用选定分配逻辑生成 plan ──
    final_keys = best_keys if best_keys is not None else _keys(unique_seeds[0])
    final_order = _decode(final_keys)
    assigned = assign_fn(final_order, instances)

    plan: Plan = {}
    for inst in instances:
        queue = assigned.get(inst.instance_id, [])
        plan[inst.instance_id] = [req.request_id for req in queue]

    return plan
