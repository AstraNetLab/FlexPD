"""二级 prefill 调度：顺序搜索 + EFT 解码。

设计要点
--------
1. 粒子只编码「窗口内可救请求的执行先后」，实例归属由解码时的最早完成
   时间（EFT）贪心决定，不给实例单开维度。
2. 待决请求先分类：
   - R 组：按 LS 优先级（最小松弛）排序，用「聚合容量 + 积压」做准入，
     预测仍能达标的参与排序
   - H 组：准入判定失败（重度过载下已无救）-> 不参与优化，按到达网关
     时间先来先服务排在最后，保证用户侧不会被无规则地饿死
   用聚合容量而非逐实例回放：滚动调度下队列每轮重排、实例持续再均衡，
   固定分配回放会系统性高估尾部延迟。
3. 窗口：只对 R 组最靠前的 M 个请求搜索，其余冻结（保持 LS 优先级顺序），
   避免计划抖动与无界推后。
4. 目标只有 goodput；goodput 相同时按 R 组完成时刻之和破平，保证确定性。
5. 种子按「LS 锚点 -> warm start -> LPT -> SJF」评估，保证不劣于
   list scheduling；早停三条件：goodput 达理论上界 / 连续 patience 轮
   无改进 / 达到预算，且上界早停要等所有种子评估完，以免错过更好的破平解。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .pool_joint_scheduler import PendingRequest, Plan, _InstanceCursor
from .slo_instance_scheduler import PrefillInstanceState

MAX_WINDOW = 12
PATIENCE = 3


@dataclass
class _Decision:
    """一次决策的请求分组。"""

    window: List[PendingRequest]  # 可重排的队首请求
    frozen: List[PendingRequest]  # R 组中窗口外，保持顺序
    doomed: List[PendingRequest]  # H 组，按到达时间
    upper_bound: int  # 全部 R 达标时的 goodput 上界


class _Objective:
    """goodput 主项 + R 组完成时刻之和破平。"""

    __slots__ = ("instances", "by_id", "now_ms", "r_ids")

    def __init__(
        self,
        instances: Sequence[PrefillInstanceState],
        by_id: Dict[str, PendingRequest],
        now_ms: float,
        r_ids: Sequence[str],
    ) -> None:
        self.instances = instances
        self.by_id = by_id
        self.now_ms = now_ms
        self.r_ids = list(r_ids)

    def decode(self, order: Sequence[PendingRequest]) -> Tuple[Plan, Dict[str, float]]:
        """按给定顺序做 EFT 放置，返回方案与各请求完成时刻。"""
        cursors = {inst.instance_id: _InstanceCursor(inst, self.now_ms) for inst in self.instances}
        plan: Plan = {inst.instance_id: [] for inst in self.instances}
        finishes: Dict[str, float] = {}
        for req in order:
            best_key = None
            best_iid = None
            for iid, cursor in cursors.items():
                finish = cursor.clone().append_and_finish(req.prompt_tokens)
                key = (finish, cursor.current, iid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_iid = iid
            assert best_iid is not None
            finishes[req.request_id] = cursors[best_iid].append_and_finish(req.prompt_tokens)
            plan[best_iid].append(req.request_id)
        return plan, finishes

    def score(self, order: Sequence[PendingRequest]) -> Tuple[Tuple[int, float], Plan]:
        plan, finishes = self.decode(order)
        goodput = 0
        finish_sum = 0.0
        for rid in self.r_ids:
            finish = finishes[rid]
            req = self.by_id[rid]
            finish_sum += finish
            if finish <= req.deadline_ms:
                goodput += req.prompt_tokens
        return (goodput, -round(finish_sum, 3)), plan


def _order_by_reference(
    reqs: Sequence[PendingRequest], reference: Optional[Sequence[str]]
) -> List[PendingRequest]:
    """按参考顺序排列；参考里没有的请求排在最后，用到达时间与 id 兜底。"""
    if not reference:
        return list(reqs)
    position = {rid: idx for idx, rid in enumerate(reference)}
    return sorted(
        reqs,
        key=lambda r: (position.get(r.request_id, len(position)), r.arrival_ms, r.request_id),
    )


def _split_decision(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
    last_order: Optional[Sequence[str]],
    max_window: int,
) -> _Decision:
    """按 LS 优先级排序，并用「聚合容量 + 积压」做准入判断，划出 R/H。

    为什么用聚合容量而不是逐实例回放：滚动调度下队列每轮都会重排、实例之间
    持续再均衡，把整条队列固定分配到实例上再回放会系统性高估尾部延迟。
    把两个实例看成一个总吞吐为 ``sum(1/slope)`` 的水池，预测完成时刻
    ``now + intercept + 累计 token / 总吞吐``，实测与真实完成时刻更贴合。

    准入判断是贪心的：按优先级依次决定「接下这个请求后它还能不能按时完成」，
    能接就把它计入累计负载，不能接就划入 H 组并从累计负载中剔除。这样 EDF
    不会把产能耗在注定超时的请求上——重度过载时这正是 goodput 的主要来源。
    """
    profile = instances[0].profile
    cap = max(1, max(inst.max_num_batched_tokens for inst in instances))

    def priority_key(req: PendingRequest) -> Tuple[float, int, float, str]:
        # 与 pool_joint_scheduler.list_scheduling 完全一致
        solo_finish = now_ms + profile.predict_ms(req.prompt_tokens)
        return (req.deadline_ms - solo_finish, -req.prompt_tokens, req.arrival_ms, req.request_id)

    priority = sorted(pending, key=priority_key)

    per_token_ms = max(1e-9, profile.seconds_per_token * 1000.0)
    intercept_ms = max(0.0, profile.intercept_seconds * 1000.0)
    aggregate_rate = len(instances) / per_token_ms  # token / ms
    # 已经开跑、无法重排的在途 token 先占住产能
    inflight = sum(q.remaining_tokens for inst in instances for q in inst.queue)
    cumulative = float(inflight)

    recoverable: List[PendingRequest] = []
    doomed: List[PendingRequest] = []
    for req in priority:
        finish = now_ms + intercept_ms + (cumulative + req.prompt_tokens) / aggregate_rate
        if finish <= req.deadline_ms:
            recoverable.append(req)
            cumulative += req.prompt_tokens
        else:
            doomed.append(req)
    # H 组：严格按到达网关时间
    doomed.sort(key=lambda r: (r.arrival_ms, r.request_id))

    # 窗口：R 组队首覆盖未来两个满批，硬上限 max_window；窗口外保持 LS 优先级顺序
    window: List[PendingRequest] = []
    covered = 0
    for req in recoverable:
        if len(window) >= max_window:
            break
        if window and covered >= 2 * cap:
            break
        window.append(req)
        covered += req.prompt_tokens
    window_ids = {req.request_id for req in window}
    frozen = [req for req in recoverable if req.request_id not in window_ids]

    return _Decision(
        window=window,
        frozen=frozen,
        doomed=doomed,
        # 上界：R 组全部达标时可拿到的 goodput
        upper_bound=sum(req.prompt_tokens for req in recoverable),
    )


def _seed_orders(decision: _Decision, last_order: Optional[Sequence[str]]) -> List[List[PendingRequest]]:
    """四个结构化种子，按「先锚点后扰动」的顺序评估。

    - LS（最小松弛 + EFT）放在第一位：它本身就是一个可行且强的方案，
      一旦 goodput 达到上界即可立即早停，从而保证本策略不劣于
      list scheduling（否则 warm start 在饱和时会先触发早停并逐轮漂移）。
    - warm start：上一轮的最终意图顺序，保证计划稳定。
    - LPT / SJF：两个方向性的极端排列，提供多样性。
    """
    window = decision.window
    if len(window) <= 1:
        return [list(window)]
    seeds: List[List[PendingRequest]] = [
        list(window),
        _order_by_reference(window, last_order),
        sorted(window, key=lambda r: (-r.prompt_tokens, r.arrival_ms, r.request_id)),
        sorted(window, key=lambda r: (r.prompt_tokens, r.arrival_ms, r.request_id)),
    ]
    unique: List[List[PendingRequest]] = []
    seen = set()
    for seed in seeds:
        signature = tuple(req.request_id for req in seed)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(seed)
    return unique


def _keys_from_order(order: Sequence[PendingRequest]) -> List[float]:
    size = max(1, len(order))
    return [(index + 0.5) / size for index in range(size)]


def _perturb(keys: Sequence[float], rng: random.Random, times: int = 2) -> List[float]:
    mutated = list(keys)
    if len(mutated) < 2:
        return mutated
    for _ in range(times):
        first, second = rng.sample(range(len(mutated)), 2)
        mutated[first], mutated[second] = mutated[second], mutated[first]
    return mutated


def slo_order_pso(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
    budget: int = 160,
    last_order: Optional[Sequence[str]] = None,
    rng: Optional[random.Random] = None,
    max_window: int = MAX_WINDOW,
    patience: int = PATIENCE,
    stats: Optional[Dict[str, float]] = None,
    order_sink: Optional[List[str]] = None,
) -> Plan:
    """顺序搜索 + EFT 解码。返回 {instance_id: [request_id, ...]}。"""
    if not pending:
        return {inst.instance_id: [] for inst in instances}

    rng = rng or random.Random(0)
    decision = _split_decision(pending, instances, now_ms, last_order, max_window)
    by_id = {req.request_id: req for req in pending}
    r_ids = [req.request_id for req in decision.window] + [req.request_id for req in decision.frozen]

    if stats is not None:
        stats["rounds"] = stats.get("rounds", 0) + 1
        stats["recoverable"] = stats.get("recoverable", 0) + len(decision.frozen) + len(r_ids)
        stats["doomed"] = stats.get("doomed", 0) + len(decision.doomed)

    tail = decision.frozen + decision.doomed
    objective = _Objective(instances, by_id, now_ms, r_ids)

    if order_sink is not None:
        order_sink[:] = [req.request_id for req in decision.window + tail]

    window = decision.window
    if len(window) <= 1:
        # 没有可搜索的排列，直接用 LS 顺序
        plan, _ = objective.decode(window + tail)
        return plan

    seeds = _seed_orders(decision, last_order)
    particle_count = min(12, max(4, len(pending)))
    particle_count = max(particle_count, len(seeds))

    positions: List[List[float]] = [_keys_from_order(seed) for seed in seeds]
    seed_count = len(positions)
    while len(positions) < particle_count:
        base = positions[rng.randrange(len(positions))]
        positions.append(_perturb(base, rng))

    velocities: List[List[float]] = [
        [rng.uniform(-0.05, 0.05) for _ in range(len(window))] for _ in positions
    ]
    personal_best = [list(pos) for pos in positions]
    personal_score: List[Optional[Tuple[int, float]]] = [None] * len(positions)
    best_score: Optional[Tuple[int, float]] = None
    best_plan: Optional[Plan] = None
    best_keys: Optional[List[float]] = None
    evaluations = 0

    def evaluate(keys: Sequence[float]) -> Tuple[Tuple[int, float], Plan]:
        ordered = sorted(zip(keys, window), key=lambda pair: pair[0])
        return objective.score([req for _, req in ordered] + tail)

    max_iterations = max(1, min(15, math.ceil(budget / particle_count)))
    no_improvement = 0
    w, c1, c2 = 0.72, 1.49, 1.49

    for _ in range(max_iterations):
        improved = False
        for index in range(len(positions)):
            if evaluations >= budget:
                break
            score, plan = evaluate(positions[index])
            evaluations += 1
            if personal_score[index] is None or score > personal_score[index]:
                personal_score[index] = score
                personal_best[index] = list(positions[index])
            if best_score is None or score > best_score:
                best_score = score
                best_plan = plan
                best_keys = list(positions[index])
                improved = True
            # 上界早停必须等到所有种子都评估过：否则 LS 锚点一命中上界就停，
            # 拿不到 finish_sum 破平后更优的窗口顺序（例如大 prompt 合批省截距）。
            if (
                best_score is not None
                and best_score[0] >= decision.upper_bound
                and evaluations >= seed_count
            ):
                break
        if (
            best_score is not None
            and best_score[0] >= decision.upper_bound
            and evaluations >= seed_count
        ):
            break
        no_improvement = 0 if improved else no_improvement + 1
        if no_improvement >= patience or evaluations >= budget:
            break

        assert best_plan is not None
        gbest = None
        for index, score in enumerate(personal_score):
            if score == best_score:
                gbest = positions[index]
                break
        gbest = gbest or positions[0]
        for index in range(len(positions)):
            for dim in range(len(window)):
                r1, r2 = rng.random(), rng.random()
                velocities[index][dim] = (
                    w * velocities[index][dim]
                    + c1 * r1 * (personal_best[index][dim] - positions[index][dim])
                    + c2 * r2 * (gbest[dim] - positions[index][dim])
                )
                positions[index][dim] = min(1.0, max(0.0, positions[index][dim] + velocities[index][dim]))

    if stats is not None:
        stats["evals"] = stats.get("evals", 0) + evaluations
        stats["search_rounds"] = stats.get("search_rounds", 0) + 1

    assert best_plan is not None
    if order_sink is not None and best_keys is not None:
        ordered = [req for _, req in sorted(zip(best_keys, window), key=lambda pair: pair[0])]
        order_sink[:] = [req.request_id for req in ordered + tail]
    return best_plan
