"""临时基准：对比 slo_balance(贪心) 与 slo_aware_prefill(PSO) 的单轮规划耗时。"""
import random
import sys
import time

sys.path.insert(0, r"E:\FILES\SDN\MyProject\FlexPD2\FlexPD")

from gateway.prefill.scheduler import slo_balance as sb
from gateway.prefill.scheduler.slo_aware_prefill import Algorithm as PsoAlgo, PlanningRequest

rng = random.Random(0)
now_ms = time.time() * 1000.0
bal = sb.Algorithm()
bal.max_num_batched_tokens = 4096

print(f"{'pending':>8} {'slo_balance贪心ms':>18} {'slo_aware_PSO ms':>18}")
for n in (1, 5, 10, 20, 50, 100, 200):
    reqs = [
        sb._BalRequest(
            task_id=i,
            arrival_ms=now_ms - rng.uniform(100, 2000),
            prompt_tokens=rng.randint(200, 8000),
            slo_ms=6000.0,
        )
        for i in range(n)
    ]
    sims = [sb._SimInstance(i, None, now_ms, 0) for i in range(6)]
    best_bal = 1e9
    for _ in range(3):
        for s in sims:
            s.assigned = []
        t0 = time.perf_counter()
        bal._plan_greedy(reqs, sims, now_ms)
        best_bal = min(best_bal, (time.perf_counter() - t0) * 1000.0)

    pso = PsoAlgo()
    pso_now = time.time()
    queue = [
        PlanningRequest(
            task_id=i,
            arrival_time=pso_now - rng.uniform(0.1, 2.0),
            prompt_tokens=rng.randint(200, 8000),
            slo_ttft_ms=6000.0,
        )
        for i in range(n)
    ]
    best_pso = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        pso._schedule_single_instance(queue, 1, pso_now, {}, [], pso_now, 1, 0, random.Random(1))
        best_pso = min(best_pso, (time.perf_counter() - t0) * 1000.0)

    print(f"{n:>8} {best_bal:>18.2f} {best_pso:>18.1f}")
