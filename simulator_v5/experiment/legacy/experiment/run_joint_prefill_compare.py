"""池内（2 实例）联合调度对比实验。

对比对象
--------
- 基线二级策略：round_robin / least_load / slo_aware_simple / slo_aware
- 构造式：list scheduling（EDF + 最早完成时间）
- 以 list scheduling 为初始解的元启发式：PSO / GA / Tabu / ILS
- 消融：PSO 用随机初始解（验证初始解的价值）

目标：goodput 优先，goodput 相同时优先负载均衡。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from ..gateway.pool_joint_scheduler import (
    Evaluator,
    PendingRequest,
    Plan,
    baseline_least_load,
    baseline_round_robin,
    baseline_slo_aware,
    baseline_slo_aware_simple,
    encode,
    list_scheduling,
    search_ga,
    search_ils,
    search_pso,
    search_tabu,
)
from ..gateway.slo_order_pso import slo_order_pso
from ..dataset.request_workload import DEFAULT_BURSTGPT_CSV_PATH, load_burstgpt_request_tokens
from ..gateway.slo_instance_scheduler import (
    PrefillInstanceState,
    load_ttft_profile,
)

PROFILE_ROOT = Path(__file__).resolve().parents[3] / "profile" / "artifacts"
POOL_MACHINES = {"P1": "170", "P2": "169", "P3": "167"}

Planner = Callable[[Sequence[PendingRequest], Sequence[PrefillInstanceState], float], Plan]


# ---------------------------------------------------------------------------
#  环境构建
# ---------------------------------------------------------------------------
def ttft_profile_path(machine: str) -> Path:
    return PROFILE_ROOT / f"profile_{machine}" / "TTFT_predictor" / "artifacts" / "prefill_ttft_regressor.pkl"


def build_instances(pool: str, instance_count: int = 2, budget: int = 4096) -> List[PrefillInstanceState]:
    profile = load_ttft_profile(ttft_profile_path(POOL_MACHINES[pool]))
    return [
        PrefillInstanceState(f"{pool}-P{i + 1}", profile, max_num_batched_tokens=budget)
        for i in range(instance_count)
    ]


def clone_instances(instances: Sequence[PrefillInstanceState]) -> List[PrefillInstanceState]:
    """轻量副本：只让 planner 在副本上试算，避免污染真实队列。"""
    clones: List[PrefillInstanceState] = []
    for inst in instances:
        clone = PrefillInstanceState(
            inst.instance_id, inst.profile, max_num_batched_tokens=inst.max_num_batched_tokens
        )
        clone.queue = deque(inst.queue)
        clone.available_time_ms = inst.available_time_ms
        clone.busy_ms = inst.busy_ms
        clone.prompt_throughput = inst.prompt_throughput
        clones.append(clone)
    return clones


def generate_arrivals(
    n: int,
    qps: float,
    slo_min_ms: float,
    slo_max_ms: float,
    rng: random.Random,
    token_source: str = "synthetic",
    burstgpt_csv_path=DEFAULT_BURSTGPT_CSV_PATH,
) -> List[PendingRequest]:
    """泊松到达 + prompt token + 每条请求独立抽取 SLO。

    每请求 SLO 必须异构：若全为同一常量，则 deadline = 到达 + 常量，
    EDF 等价于 FCFS，优先级规则无从体现。

    token_source="burstgpt" 时使用 BurstGPT 的真实 prompt token 分布，
    到达时刻仍按固定 QPS 的泊松过程生成。
    """
    tokens_list: List[int] = []
    if token_source == "burstgpt":
        tokens_list = [int(value) for value in load_burstgpt_request_tokens(n, burstgpt_csv_path)]

    requests: List[PendingRequest] = []
    now = 0.0
    for index in range(n):
        now += rng.expovariate(qps / 1000.0)
        if tokens_list:
            tokens = int(min(4096, max(64, tokens_list[index])))
        else:
            tokens = int(min(4096, max(64, rng.lognormvariate(7.09, 0.85))))  # 中位数约 1200
        slo = rng.uniform(slo_min_ms, slo_max_ms)
        requests.append(PendingRequest(f"req-{index}", now, tokens, slo))
    return requests


# ---------------------------------------------------------------------------
#  仿真主循环
# ---------------------------------------------------------------------------
def _extract_reorderable(
    instances: Sequence[PrefillInstanceState], slo_by_id: Dict[str, float]
) -> List[PendingRequest]:
    """抽出「尚未开始执行」的排队请求，允许本轮重新安排。

    已经开始（remaining < prompt）的请求留在原地，不能改。
    """
    pool: List[PendingRequest] = []
    for inst in instances:
        kept = deque()
        for queued in inst.queue:
            if queued.remaining_tokens >= queued.prompt_tokens:
                pool.append(
                    PendingRequest(
                        queued.request_id,
                        queued.arrival_ms,
                        queued.prompt_tokens,
                        slo_by_id[queued.request_id],
                    )
                )
            else:
                kept.append(queued)
        inst.queue = kept
    return pool


def run_once(
    requests: Sequence[PendingRequest],
    instances: List[PrefillInstanceState],
    planner: Planner,
    slo_ref_ms: float,
) -> Dict[str, float]:
    pending: List[PendingRequest] = []
    index = 0
    total = len(requests)
    now = 0.0
    planner_ms = 0.0
    slo_by_id = {req.request_id: req.slo_ttft_ms for req in requests}

    while index < total or pending or any(inst.queue or inst.running_request_ids for inst in instances):
        while index < total and requests[index].arrival_ms <= now + 1e-9:
            pending.append(requests[index])
            index += 1

        # 决策时机：有新到请求，且至少一个实例此刻可开工
        any_available = any(inst.available_time_ms <= now + 1e-9 for inst in instances)
        if pending and any_available:
            work = pending + _extract_reorderable(instances, slo_by_id)
            shadow = clone_instances(instances)
            started = time.perf_counter()
            plan = planner(work, shadow, now)
            planner_ms += (time.perf_counter() - started) * 1000.0

            by_id = {req.request_id: req for req in work}
            assigned: List[str] = []
            for inst in instances:
                for rid in plan.get(inst.instance_id, []):
                    req = by_id[rid]
                    inst.enqueue(rid, req.arrival_ms, req.prompt_tokens)
                    assigned.append(rid)
            assert len(assigned) == len(work), "planner 必须为每个待决请求分配实例"
            pending = []

        # 所有可开工的实例都推进一步（一次一批）
        for inst in instances:
            if (
                inst.available_time_ms <= now + 1e-9
                and inst.queue
                and inst.queue[0].arrival_ms <= now + 1e-9
            ):
                inst.run_next_batch(now, slo_ref_ms)

        candidates: List[float] = []
        if index < total:
            candidates.append(requests[index].arrival_ms)
        for inst in instances:
            if inst.queue:
                candidates.append(max(inst.available_time_ms, inst.queue[0].arrival_ms))
        future = [value for value in candidates if value > now + 1e-9]
        if not future:
            break
        now = min(future)

    # 统计
    ttfts: List[float] = []
    goodput = 0
    met = 0
    for req in requests:
        completion = None
        for inst in instances:
            if req.request_id in inst.completed:
                completion = inst.completed[req.request_id]
                break
        if completion is None:
            ttfts.append(float("inf"))
            continue
        ttft = completion.ttft_ms
        ttfts.append(ttft)
        if ttft <= req.slo_ttft_ms:
            met += 1
            goodput += req.prompt_tokens

    finite = [value for value in ttfts if value != float("inf")]
    ordered = sorted(finite)
    p90 = ordered[min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))] if ordered else 0.0
    busy = [inst.busy_ms for inst in instances]

    return {
        "goodput_tokens": goodput,
        "met_rate": met / max(1, total),
        "met_requests": met,
        "avg_ttft_ms": sum(finite) / max(1, len(finite)),
        "p90_ttft_ms": p90,
        "max_ttft_ms": max(finite) if finite else 0.0,
        "unfinished": sum(1 for value in ttfts if value == float("inf")),
        "busy_spread_ms": max(busy) - min(busy),
        "planner_ms": planner_ms,
    }


# ---------------------------------------------------------------------------
#  策略注册
# ---------------------------------------------------------------------------
def build_planners(
    budget: int,
    seed: int,
    collector: Dict[str, Dict[str, float]] | None = None,
) -> Dict[str, Planner]:
    def _ls(pending, instances, now):
        return list_scheduling(pending, instances, now)

    def _order_pso(policy_seed: int):
        """顺序搜索 + EFT 解码：只编码窗口内顺序，实例由解码决定。"""
        policy_rng = random.Random(policy_seed)
        state: Dict[str, object] = {"last_order": []}
        stats = collector.setdefault("slo_order_pso", {}) if collector is not None else None

        def planner(pending, instances, now):
            if len(pending) <= 1:
                plan = list_scheduling(pending, instances, now)
                state["last_order"] = [req.request_id for req in pending]
                return plan
            sink: List[str] = []
            plan = slo_order_pso(
                pending,
                instances,
                now,
                budget=budget,
                last_order=state["last_order"],  # type: ignore[arg-type]
                rng=policy_rng,
                stats=stats,
                order_sink=sink,
            )
            state["last_order"] = sink
            return plan

        return planner

    def _wrap_search(search_fn, policy_seed: int):
        rng = random.Random(policy_seed)

        def planner(pending, instances, now):
            seed_plan = list_scheduling(pending, instances, now)
            if len(pending) <= 1:
                return seed_plan
            by_id = {r.request_id: r for r in pending}
            evaluator = Evaluator(instances, by_id, now)
            return search_fn(evaluator, seed_plan, instances, by_id, budget, rng)

        return planner

    def _pso_random(policy_seed: int):
        rng = random.Random(policy_seed)

        def planner(pending, instances, now):
            if len(pending) <= 1:
                return list_scheduling(pending, instances, now)
            shuffled = list(pending)
            rng.shuffle(shuffled)
            random_plan: Plan = {inst.instance_id: [] for inst in instances}
            for pos, req in enumerate(shuffled):
                random_plan[instances[pos % len(instances)].instance_id].append(req.request_id)
            by_id = {r.request_id: r for r in pending}
            evaluator = Evaluator(instances, by_id, now)
            return search_pso(evaluator, random_plan, instances, by_id, budget, rng)

        return planner

    rr_state: Dict[str, int] = {}

    return {
        "round_robin": lambda p, i, n: baseline_round_robin(p, i, n, rr_state),
        "least_load": lambda p, i, n: baseline_least_load(p, i, n),
        "slo_aware_simple": lambda p, i, n: baseline_slo_aware_simple(p, i, n),
        "slo_aware": lambda p, i, n: baseline_slo_aware(p, i, n),
        "list_scheduling": _ls,
        "ls_pso": _wrap_search(search_pso, seed * 101 + 1),
        "ls_ga": _wrap_search(search_ga, seed * 101 + 2),
        "ls_tabu": _wrap_search(search_tabu, seed * 101 + 3),
        "ls_ils": _wrap_search(search_ils, seed * 101 + 4),
        "pso_random": _pso_random(seed * 101 + 5),
        "slo_order_pso": _order_pso(seed * 101 + 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--qps", type=float, nargs="+", default=[30.0, 60.0, 90.0])
    parser.add_argument("--slo_min", type=float, default=500.0)
    parser.add_argument("--slo_max", type=float, default=5000.0)
    parser.add_argument("--pool", nargs="+", default=["P1", "P3"])
    parser.add_argument("--budget", type=int, nargs="+", default=[100])
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--token-source", choices=("synthetic", "burstgpt"), default="burstgpt")
    parser.add_argument("--burstgpt-csv", type=Path, default=DEFAULT_BURSTGPT_CSV_PATH)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.n = 120
        args.qps = [60.0]
        args.pool = ["P1"]
        args.seeds = 1
        args.budget = [40]

    all_policies = list(build_planners(10, 0).keys())
    policies = args.policies or all_policies
    for name in policies:
        assert name in all_policies, f"未知策略: {name}"
    records: List[Dict] = []
    slo_ref = (args.slo_min + args.slo_max) / 2.0

    for pool in args.pool:
        for qps in args.qps:
            for budget in args.budget:
                print(f"\n{'=' * 100}")
                print(
                    f"pool={pool}  qps={qps}  SLO∈[{args.slo_min:.0f},{args.slo_max:.0f}]ms  "
                    f"n={args.n}  budget={budget}  seeds={args.seeds}"
                )
                print(f"{'=' * 100}")
                header = (
                    f"{'policy':<19}{'goodput':>9}{'met_rate':>10}{'avg_ttft':>11}"
                    f"{'p90_ttft':>11}{'max_ttft':>11}{'unfin':>7}{'spread':>10}"
                    f"{'planner_ms':>12}"
                )
                print(header)
                aggregated: Dict[str, List[Dict[str, float]]] = {name: [] for name in policies}
                for seed in range(args.seeds):
                    arrivals = generate_arrivals(
                        args.n,
                        qps,
                        args.slo_min,
                        args.slo_max,
                        random.Random(1000 + seed),
                        token_source=args.token_source,
                        burstgpt_csv_path=args.burstgpt_csv,
                    )
                    collector: Dict[str, Dict[str, float]] = {}
                    planners = build_planners(budget, seed, collector)
                    for name in policies:
                        instances = build_instances(pool)
                        metrics = run_once(arrivals, instances, planners[name], slo_ref)
                        stats = collector.get(name)
                        if stats and stats.get("search_rounds"):
                            metrics["evals_per_round"] = stats["evals"] / stats["search_rounds"]
                            metrics["search_rounds"] = stats["search_rounds"]
                            metrics["avg_doomed"] = stats.get("doomed", 0.0) / max(1, stats["rounds"])
                        aggregated[name].append(metrics)
                for name in policies:
                    runs = aggregated[name]
                    mean = lambda key: sum(run[key] for run in runs) / len(runs)
                    print(
                        f"{name:<19}{mean('goodput_tokens'):>9.0f}{mean('met_rate'):>10.3f}"
                        f"{mean('avg_ttft_ms'):>11.1f}{mean('p90_ttft_ms'):>11.1f}"
                        f"{mean('max_ttft_ms'):>11.1f}{mean('unfinished'):>7.1f}"
                        f"{mean('busy_spread_ms'):>10.1f}{mean('planner_ms'):>12.1f}"
                    )
                    records.append(
                        {
                            "pool": pool,
                            "qps": qps,
                            "slo_min": args.slo_min,
                            "slo_max": args.slo_max,
                            "n": args.n,
                            "budget": budget,
                            "policy": name,
                            "runs": runs,
                            "mean": {key: mean(key) for key in runs[0]},
                        }
                    )

    out_path = Path(__file__).resolve().parents[1] / "result" / "joint_prefill_compare.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
