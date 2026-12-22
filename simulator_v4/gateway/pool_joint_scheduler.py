"""池内（2 实例）联合实例分配与排队调度器。

设计要点
--------
1. 决策变量同时包含「去哪个实例」和「在实例队列里排第几位」，不做阶段拆分。
2. ``list_scheduling`` 作为构造式初始解：EDF 优先 + 最早完成时间（EFT）放置，
   单遍 O(n·m)，零超参数，结果确定。
3. 元启发式（PSO / 遗传 / 禁忌 / ILS）用 list scheduling 的解做种子，在
   邻域内继续搜索更好的解。
4. 目标按字典序：goodput（按时完成的 prompt token）> 负载均衡 > lateness。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .slo_instance_scheduler import PrefillInstanceState

Plan = Dict[str, List[str]]


@dataclass(frozen=True)
class PendingRequest:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    slo_ttft_ms: float

    @property
    def deadline_ms(self) -> float:
        return self.arrival_ms + self.slo_ttft_ms


class _InstanceCursor:
    """实例队列的增量预测器：支持「尾插一个请求并算出它何时完成」。"""

    __slots__ = ("rems", "current", "cap", "profile")

    def __init__(self, inst: PrefillInstanceState, now_ms: float) -> None:
        self.rems: List[int] = [q.remaining_tokens for q in inst.queue]
        self.current: float = max(now_ms, inst.available_time_ms)
        self.cap: int = max(1, inst.max_num_batched_tokens)
        self.profile = inst.profile

    def clone(self) -> "_InstanceCursor":
        other = _InstanceCursor.__new__(_InstanceCursor)
        other.rems = list(self.rems)
        other.current = self.current
        other.cap = self.cap
        other.profile = self.profile
        return other

    def append_and_finish(self, tokens: int) -> float:
        """尾插一个请求，推进模拟直到该请求完成，返回其完成时刻（ms）。"""
        self.rems.append(max(1, int(tokens)))
        target = len(self.rems) - 1
        while True:
            budget = self.cap
            scheduled = 0
            index = 0
            done: List[int] = []
            while index < len(self.rems) and budget > 0:
                remaining = self.rems[index]
                take = min(remaining, budget)
                self.rems[index] = remaining - take
                budget -= take
                scheduled += take
                if self.rems[index] <= 0:
                    done.append(index)
                    index += 1
                else:
                    break
            if scheduled <= 0:
                break
            self.current += self.profile.predict_ms(scheduled)
            if target in done:
                return self.current
            if index >= len(self.rems):
                break
        return self.current


def replay(
    instances: Sequence[PrefillInstanceState],
    plan: Plan,
    requests_by_id: Dict[str, PendingRequest],
    now_ms: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """按方案回放，返回 {request_id: 完成时刻} 与 {instance_id: 结束时刻}。"""
    cursors = {inst.instance_id: _InstanceCursor(inst, now_ms) for inst in instances}
    finishes: Dict[str, float] = {}
    for inst in instances:
        cursor = cursors[inst.instance_id]
        for rid in plan.get(inst.instance_id, []):
            finishes[rid] = cursor.append_and_finish(requests_by_id[rid].prompt_tokens)
    ends = {iid: cursor.current for iid, cursor in cursors.items()}
    return finishes, ends


@dataclass
class Objective:
    """按字典序比较的目标值。"""

    goodput: int
    met_requests: int
    imbalance_ms: float
    lateness: float

    def key(self) -> Tuple[int, int, float, float]:
        return (self.goodput, self.met_requests, -self.imbalance_ms, -self.lateness)

    def scalar(self) -> float:
        # 供 PSO 等连续优化器使用的标量化版本：
        # goodput 为主（整数），imbalance/lateness 只做同 goodput 下的破平。
        penalty = 1e-6 * self.imbalance_ms + 1e-9 * self.lateness
        return self.goodput + 1e-3 * self.met_requests - penalty


class Evaluator:
    """对候选方案打分；同时统计评估次数，便于公平比较搜索预算。"""

    def __init__(
        self,
        instances: Sequence[PrefillInstanceState],
        requests_by_id: Dict[str, PendingRequest],
        now_ms: float,
    ) -> None:
        self.instances = instances
        self.requests_by_id = requests_by_id
        self.now_ms = now_ms
        self.evals = 0
        self.best: Optional[Tuple[tuple, Plan, Objective]] = None

    def evaluate(self, plan: Plan) -> Objective:
        self.evals += 1
        finishes, ends = replay(self.instances, plan, self.requests_by_id, self.now_ms)
        goodput = 0
        met = 0
        lateness = 0.0
        for rid, req in self.requests_by_id.items():
            finish = finishes.get(rid)
            if finish is None:
                continue
            if finish <= req.deadline_ms:
                goodput += req.prompt_tokens
                met += 1
            else:
                lateness += (finish - req.deadline_ms) / max(1.0, req.slo_ttft_ms)
        imbalance = (max(ends.values()) - min(ends.values())) if ends else 0.0
        obj = Objective(goodput, met, imbalance, lateness)
        if self.best is None or obj.key() > self.best[2].key():
            self.best = (obj.key(), plan, obj)
        return obj


# ----------------------------------------------------------------------------
#  编码 / 解码：order 决定同一实例内的先后，assign 决定去哪个实例
# ----------------------------------------------------------------------------
def decode(
    order: Sequence[str],
    assign: Dict[str, int],
    instances: Sequence[PrefillInstanceState],
) -> Plan:
    plan: Plan = {inst.instance_id: [] for inst in instances}
    for rid in order:
        plan[instances[assign[rid]].instance_id].append(rid)
    return plan


def encode(plan: Plan, instances: Sequence[PrefillInstanceState]) -> Tuple[List[str], Dict[str, int]]:
    order: List[str] = []
    assign: Dict[str, int] = {}
    index_of = {inst.instance_id: idx for idx, inst in enumerate(instances)}
    for inst in instances:
        for rid in plan.get(inst.instance_id, []):
            order.append(rid)
            assign[rid] = index_of[inst.instance_id]
    return order, assign


# ----------------------------------------------------------------------------
#  List scheduling：EDF 优先级 + 最早完成时间放置
# ----------------------------------------------------------------------------
def list_scheduling(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
) -> Plan:
    """LSF 优先级 + 最早完成时间放置。

    优先级用「最小松弛」（deadline - 当前时刻 - 单独执行的预测耗时）而不是纯 EDF：
    token 加权 goodput 下，大 prompt 需要更早开始才来得及完成，纯 EDF 会把它们
    挤到队尾而损失 goodput。
    """
    cursors = {inst.instance_id: _InstanceCursor(inst, now_ms) for inst in instances}
    plan: Plan = {inst.instance_id: [] for inst in instances}
    profile = instances[0].profile

    def slack_key(req: PendingRequest) -> Tuple[float, int, float, str]:
        solo_finish = now_ms + profile.predict_ms(req.prompt_tokens)
        slack = req.deadline_ms - solo_finish
        return (slack, -req.prompt_tokens, req.arrival_ms, req.request_id)

    ordered = sorted(pending, key=slack_key)
    for req in ordered:
        best_key = None
        best_iid = None
        for iid, cursor in cursors.items():
            finish = cursor.clone().append_and_finish(req.prompt_tokens)
            key = (finish, cursor.current, iid)
            if best_key is None or key < best_key:
                best_key = key
                best_iid = iid
        assert best_iid is not None
        cursors[best_iid].append_and_finish(req.prompt_tokens)
        plan[best_iid].append(req.request_id)
    return plan


# ----------------------------------------------------------------------------
#  元启发式搜索（全部以 list scheduling 为初始解）
# ----------------------------------------------------------------------------
def _priority_order(pending: Sequence[PendingRequest]) -> List[PendingRequest]:
    return sorted(
        pending,
        key=lambda r: (r.deadline_ms, r.prompt_tokens, r.arrival_ms, r.request_id),
    )


def _swap_mutate(order: List[str], rng: random.Random, times: int = 1) -> None:
    for _ in range(times):
        if len(order) < 2:
            return
        i, j = rng.sample(range(len(order)), 2)
        order[i], order[j] = order[j], order[i]


def search_pso(
    evaluator: Evaluator,
    seed_plan: Plan,
    instances: Sequence[PrefillInstanceState],
    requests_by_id: Dict[str, PendingRequest],
    budget: int,
    rng: random.Random,
    particles: int = 12,
) -> Plan:
    ids = list(requests_by_id.keys())
    n = len(ids)
    if n == 0:
        return seed_plan

    seed_order, seed_assign = encode(seed_plan, instances)
    # 初始位置：键值按种子方案的顺序给出，保证粒子 0 能复现 list scheduling 的解
    base_key = {rid: float(pos) for pos, rid in enumerate(seed_order)}
    base_inst = {rid: float(seed_assign[rid]) for rid in ids}

    def to_plan(keys: List[float], insts: List[float]) -> Tuple[Plan, List[str]]:
        order = [ids[i] for i in sorted(range(n), key=lambda i: keys[i])]
        assign = {ids[i]: (0 if insts[i] < 0.5 else 1) for i in range(n)}
        # 只有两个实例时上面的 0/1 足够；多实例场景退化为最近整数
        if len(instances) > 2:
            assign = {
                ids[i]: min(len(instances) - 1, max(0, int(round(insts[i] * (len(instances) - 1)))))
                for i in range(n)
            }
        return decode(order, assign, instances), order

    # 粒子 0 用 list scheduling 的种子；其余在种子附近扰动
    positions: List[List[float]] = []
    velocities: List[List[float]] = []
    inst_positions: List[List[float]] = []
    inst_velocities: List[List[float]] = []
    for p in range(particles):
        keys = [base_key[rid] for rid in ids]
        insts = [base_inst[rid] for rid in ids]
        if p > 0:
            for i in range(n):
                keys[i] += rng.uniform(-n * 0.5, n * 0.5)
                insts[i] = 1.0 - insts[i] if rng.random() < 0.3 else insts[i]
        positions.append(keys)
        velocities.append([0.0] * n)
        inst_positions.append(insts)
        inst_velocities.append([0.0] * n)

    def fitness(pos: List[float], insts: List[float]) -> Tuple[float, Plan]:
        plan, _ = to_plan(pos, insts)
        return evaluator.evaluate(plan).scalar(), plan

    best_pos = list(positions[0])
    best_inst = list(inst_positions[0])
    best_score, best_plan = fitness(best_pos, best_inst)
    pbest_pos = [list(p) for p in positions]
    pbest_inst = [list(p) for p in inst_positions]
    pbest_score = [best_score] * particles

    w, c1, c2 = 0.72, 1.49, 1.49
    iterations = max(1, budget // particles)
    for _ in range(iterations):
        if evaluator.evals >= budget:
            break
        for p in range(particles):
            for i in range(n):
                r1, r2 = rng.random(), rng.random()
                velocities[p][i] = (
                    w * velocities[p][i]
                    + c1 * r1 * (pbest_pos[p][i] - positions[p][i])
                    + c2 * r2 * (best_pos[i] - positions[p][i])
                )
                positions[p][i] += velocities[p][i]
                r3, r4 = rng.random(), rng.random()
                inst_velocities[p][i] = (
                    w * inst_velocities[p][i]
                    + c1 * r3 * (pbest_inst[p][i] - inst_positions[p][i])
                    + c2 * r4 * (best_inst[i] - inst_positions[p][i])
                )
                inst_positions[p][i] += inst_velocities[p][i]
            score, plan = fitness(positions[p], inst_positions[p])
            if score > pbest_score[p]:
                pbest_score[p] = score
                pbest_pos[p] = list(positions[p])
                pbest_inst[p] = list(inst_positions[p])
            if score > best_score:
                best_score = score
                best_pos = list(positions[p])
                best_inst = list(inst_positions[p])
                best_plan = plan
    return best_plan


def search_ga(
    evaluator: Evaluator,
    seed_plan: Plan,
    instances: Sequence[PrefillInstanceState],
    requests_by_id: Dict[str, PendingRequest],
    budget: int,
    rng: random.Random,
    population: int = 12,
) -> Plan:
    ids = list(requests_by_id.keys())
    n = len(ids)
    if n == 0:
        return seed_plan
    seed_order, seed_assign = encode(seed_plan, instances)
    seed_inst = [seed_assign[rid] for rid in seed_order]

    def fitness(order: List[str], insts: List[int]) -> float:
        return evaluator.evaluate(decode(order, dict(zip(order, insts)), instances)).scalar()

    pop: List[Tuple[List[str], List[int]]] = [(list(seed_order), list(seed_inst))]
    for _ in range(population - 1):
        order = list(seed_order)
        _swap_mutate(order, rng, times=max(1, n // 10))
        insts = [1 - v if rng.random() < 0.2 else v for v in seed_inst]
        pop.append((order, insts))

    scored = [(fitness(o, i), idx) for idx, (o, i) in enumerate(pop)]
    generations = max(1, budget // population)
    for _ in range(generations):
        if evaluator.evals >= budget:
            break
        scored.sort(reverse=True)
        elites = [pop[idx] for _, idx in scored[:2]]
        new_pop: List[Tuple[List[str], List[int]]] = [(list(o), list(i)) for o, i in elites]
        while len(new_pop) < population:
            a = pop[rng.choice(scored[: max(2, population // 2)])[1]]
            b = pop[rng.choice(scored[: max(2, population // 2)])[1]]
            cut1, cut2 = sorted(rng.sample(range(n + 1), 2)) if n > 1 else (0, 0)
            child_order = a[0][:cut1] + [rid for rid in b[0] if rid not in set(a[0][:cut1])]
            child_inst = [
                (a[1][a[0].index(rid)] if rng.random() < 0.5 else b[1][b[0].index(rid)])
                for rid in child_order
            ]
            if rng.random() < 0.3:
                _swap_mutate(child_order, rng, times=1)
            if rng.random() < 0.2:
                pos = rng.randrange(n)
                child_inst[pos] = 1 - child_inst[pos]
            new_pop.append((child_order, child_inst))
        pop = new_pop
        scored = [(fitness(o, i), idx) for idx, (o, i) in enumerate(pop)]

    scored.sort(reverse=True)
    best_order, best_inst = pop[scored[0][1]]
    return decode(best_order, dict(zip(best_order, best_inst)), instances)


def _neighbors(
    order: List[str],
    insts: List[int],
    rng: random.Random,
    sample_size: int,
) -> List[Tuple[List[str], List[int], tuple]]:
    """随机采样邻域：换实例 + 交换顺序。"""
    n = len(order)
    moves: List[Tuple[List[str], List[int], tuple]] = []
    for _ in range(sample_size):
        new_order = list(order)
        new_insts = list(insts)
        if rng.random() < 0.5 and n > 1:
            i, j = rng.sample(range(n), 2)
            new_order[i], new_order[j] = new_order[j], new_order[i]
            moves.append((new_order, new_insts, ("swap", order[i], order[j])))
        else:
            pos = rng.randrange(n)
            new_insts[pos] = 1 - new_insts[pos]
            moves.append((new_order, new_insts, ("move", order[pos], new_insts[pos])))
    return moves


def search_tabu(
    evaluator: Evaluator,
    seed_plan: Plan,
    instances: Sequence[PrefillInstanceState],
    requests_by_id: Dict[str, PendingRequest],
    budget: int,
    rng: random.Random,
    sample_size: int = 16,
    tenure: int = 7,
) -> Plan:
    if not requests_by_id:
        return seed_plan
    order, assign = encode(seed_plan, instances)
    insts = [assign[rid] for rid in order]
    current_score = evaluator.evaluate(decode(order, assign, instances)).scalar()
    best_plan = seed_plan
    best_score = current_score

    tabu_until: Dict[tuple, int] = {}
    iteration = 0
    while evaluator.evals < budget:
        iteration += 1
        candidates = _neighbors(order, insts, rng, sample_size)
        best_candidate = None
        best_candidate_score = -math.inf
        for cand_order, cand_insts, move in candidates:
            if evaluator.evals >= budget:
                break
            score = evaluator.evaluate(
                decode(cand_order, dict(zip(cand_order, cand_insts)), instances)
            ).scalar()
            is_tabu = tabu_until.get(move, 0) > iteration
            if is_tabu and score <= best_score:
                continue
            if score > best_candidate_score:
                best_candidate_score = score
                best_candidate = (cand_order, cand_insts, move)
        if best_candidate is None:
            break
        order, insts, move = best_candidate
        tabu_until[move] = iteration + tenure
        current_score = best_candidate_score
        if current_score > best_score:
            best_score = current_score
            best_plan = decode(order, dict(zip(order, insts)), instances)
    return best_plan


def search_ils(
    evaluator: Evaluator,
    seed_plan: Plan,
    instances: Sequence[PrefillInstanceState],
    requests_by_id: Dict[str, PendingRequest],
    budget: int,
    rng: random.Random,
    perturb_strength: int = 3,
) -> Plan:
    if not requests_by_id:
        return seed_plan

    def local_search(order: List[str], insts: List[int]) -> Tuple[List[str], List[int], float]:
        best_order, best_insts = list(order), list(insts)
        best_score = evaluator.evaluate(decode(best_order, dict(zip(best_order, best_insts)), instances)).scalar()
        improved = True
        while improved and evaluator.evals < budget:
            improved = False
            for cand_order, cand_insts, _move in _neighbors(best_order, best_insts, rng, 8):
                if evaluator.evals >= budget:
                    break
                score = evaluator.evaluate(
                    decode(cand_order, dict(zip(cand_order, cand_insts)), instances)
                ).scalar()
                if score > best_score:
                    best_score = score
                    best_order, best_insts = cand_order, cand_insts
                    improved = True
                    break
        return best_order, best_insts, best_score

    order, assign = encode(seed_plan, instances)
    insts = [assign[rid] for rid in order]
    cur_order, cur_insts, cur_score = local_search(order, insts)
    best_order, best_insts, best_score = list(cur_order), list(cur_insts), cur_score

    while evaluator.evals < budget:
        perturbed_order = list(cur_order)
        perturbed_insts = list(cur_insts)
        for _ in range(perturb_strength):
            if rng.random() < 0.5 and len(perturbed_order) > 1:
                i, j = rng.sample(range(len(perturbed_order)), 2)
                perturbed_order[i], perturbed_order[j] = perturbed_order[j], perturbed_order[i]
            else:
                pos = rng.randrange(len(perturbed_insts))
                perturbed_insts[pos] = 1 - perturbed_insts[pos]
        cand_order, cand_insts, cand_score = local_search(perturbed_order, perturbed_insts)
        if cand_score > cur_score:
            cur_order, cur_insts, cur_score = cand_order, cand_insts, cand_score
            if cand_score > best_score:
                best_order, best_insts, best_score = list(cand_order), list(cand_insts), cand_score

    return decode(best_order, dict(zip(best_order, best_insts)), instances)


# ----------------------------------------------------------------------------
#  基线策略（与 slo_instance_scheduler 里既有 policy 语义一致）
# ----------------------------------------------------------------------------
def baseline_round_robin(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
    state: Optional[Dict[str, int]] = None,
) -> Plan:
    plan: Plan = {inst.instance_id: [] for inst in instances}
    cursor = state.setdefault("rr", 0) if state is not None else 0
    for req in sorted(pending, key=lambda r: (r.arrival_ms, r.request_id)):
        inst = instances[cursor % len(instances)]
        cursor += 1
        plan[inst.instance_id].append(req.request_id)
        # 更新实例状态，保证后续预测准确
        inst.enqueue(req.request_id, req.arrival_ms, req.prompt_tokens)
    if state is not None:
        state["rr"] = cursor
    return plan


def baseline_least_load(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
) -> Plan:
    plan: Plan = {inst.instance_id: [] for inst in instances}
    loads = {inst.instance_id: sum(q.remaining_tokens for q in inst.queue) for inst in instances}
    for req in sorted(pending, key=lambda r: (r.arrival_ms, r.request_id)):
        iid = min(loads, key=lambda key: (loads[key], key))
        plan[iid].append(req.request_id)
        loads[iid] += req.prompt_tokens
        next(inst for inst in instances if inst.instance_id == iid).enqueue(
            req.request_id, req.arrival_ms, req.prompt_tokens
        )
    return plan


def baseline_slo_aware_simple(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
) -> Plan:
    plan: Plan = {inst.instance_id: [] for inst in instances}
    for req in sorted(pending, key=lambda r: (r.arrival_ms, r.request_id)):
        deadline = req.arrival_ms + req.slo_ttft_ms
        target = min(
            instances,
            key=lambda inst: (
                -(deadline - inst.estimate_completion_ms(now_ms, req.prompt_tokens)),
                len(inst.queue),
                inst.instance_id,
            ),
        )
        plan[target.instance_id].append(req.request_id)
        target.enqueue(req.request_id, req.arrival_ms, req.prompt_tokens)
    return plan


def baseline_slo_aware(
    pending: Sequence[PendingRequest],
    instances: Sequence[PrefillInstanceState],
    now_ms: float,
) -> Plan:
    plan: Plan = {inst.instance_id: [] for inst in instances}
    for req in sorted(pending, key=lambda r: (r.arrival_ms, r.request_id)):
        target = min(
            instances,
            key=lambda inst: (
                inst.next_batch_penalty(now_ms, req.slo_ttft_ms)[0],
                inst.next_batch_penalty(now_ms, req.slo_ttft_ms)[1],
                len(inst.queue),
            ),
        )
        plan[target.instance_id].append(req.request_id)
        target.enqueue(req.request_id, req.arrival_ms, req.prompt_tokens)
    return plan
