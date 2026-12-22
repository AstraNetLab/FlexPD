"""一级 x 二级 调度器矩阵扫描（3P3D 每池 2 实例，Azure 前 1000 条）。

一级：pointwise(learned_bandit) / PSO(pso_slo) / RR(round_robin) / DistServe
二级：round_robin / slo_aware / slo_balance

注意：DistServe 是端到端控制器（token JSQ + gen_tps，扁平到实例），
没有可拆分的二级调度，因此只作为单条基线出现，不参与 3x3 交叉。
"""
from __future__ import annotations

import argparse
import csv as _csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulator_v5.controller import joint_controller_instance_simulation as jc  # noqa: E402
from simulator_v5.controller.registry import (  # noqa: E402
    CONTROLLER_REGISTRY, PRIMARY, ControllerSpec,
)

# (展示名, 注册名)
PRIMARY_LIST = [("pointwise", "learned_bandit"), ("pso", "pso_slo"),
                ("rr", "round_robin"), ("distserve", "distserve")]
SECONDARY = [("rr", "round_robin"), ("slo", "slo_aware"), ("balance", "slo_balance")]
CKPT = "simulator_v5/checkpoints_pointwise/seed777.pt"

QS = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0,
      9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0, 25.0, 28.0, 30.0]


def register():
    for _, base_name in PRIMARY_LIST:
        base = CONTROLLER_REGISTRY[base_name]
        if base.kind != PRIMARY:
            continue
        for _, sec in SECONDARY:
            key = f"{base_name}__{sec}"
            CONTROLLER_REGISTRY[key] = ControllerSpec(key, base.kind, (sec, sec), base.select_pair)


def policy_list():
    """返回 [(一级展示名, 二级展示名, 实际注册名)]。"""
    out = []
    for lab, base_name in PRIMARY_LIST:
        if CONTROLLER_REGISTRY[base_name].kind != PRIMARY:
            out.append((lab, "native", base_name))
            continue
        for s_lab, sec in SECONDARY:
            out.append((lab, s_lab, f"{base_name}__{sec}"))
    return out


def _base_args():
    register()
    saved, sys.argv = sys.argv, ["x"]
    try:
        base = jc.parse_args()
    finally:
        sys.argv = saved
    base.limit = 1000
    base.cross_bandwidth_mbps = 750.0
    base.local_bandwidth_mbps = 20000.0
    base.seed = 0
    if Path(CKPT).exists():
        base.model_path = Path(CKPT)
    return base


def _run(job):
    l1, l2, pol, q = job
    base = _base_args()
    base.policy, base.qps = pol, q
    try:
        r = jc.simulate(base)
    except Exception as exc:                                  # noqa: BLE001
        return {"l1": l1, "l2": l2, "policy": pol, "qps": q,
                "error": f"{type(exc).__name__}: {exc}"}
    slo = r.get("slo_attainment") or {}
    return {
        "l1": l1, "l2": l2, "policy": pol, "qps": q,
        "slo_all": slo.get("all"), "slo_ttft": slo.get("ttft"),
        "slo_tpot": slo.get("tpot"),
        "gput_tok": r.get("goodput_tokens_per_second"),
        "gput_req": r.get("goodput_requests_per_second"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qps", type=float, default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", default="simulator_v5/artifacts/data/matrix_sweep.csv")
    a = ap.parse_args()

    if not a.all:
        base = _base_args()
        base.policy, base.qps = a.policy, a.qps
        r = jc.simulate(base)
        print(f"{a.policy} qps={a.qps} slo={r.get('slo_attainment')} "
              f"gput_tok={r.get('goodput_tokens_per_second')}")
        return

    jobs = [(l1, l2, pol, q) for l1, l2, pol in policy_list() for q in QS]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), start=1):
            row = fut.result()
            rows.append(row)
            if "error" in row:
                print(f"[{n}/{len(jobs)}] FAIL {row['policy']} qps={row['qps']}: "
                      f"{row['error']}", flush=True)
            else:
                print(f"[{n}/{len(jobs)}] {row['policy']:32s} qps={row['qps']:4.1f} "
                      f"slo={row['slo_all']} tok={row.get('gput_tok') or 0:.0f}", flush=True)

    ok = [r for r in rows if "error" not in r]
    out = Path(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=[
            "l1", "l2", "policy", "qps", "slo_all", "slo_ttft", "slo_tpot",
            "gput_tok", "gput_req"])
        w.writeheader()
        w.writerows(ok)
    print(f"saved {out} ({len(ok)} rows, {len(rows) - len(ok)} failed)")


if __name__ == "__main__":
    main()
