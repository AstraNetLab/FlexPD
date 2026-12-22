"""复现历史二级调度实验：Azure conv 1000 + 三档 SLO + 3P3D×2 实例。

对照两件事：
1. 数据集换成 AzureLLMInferenceTrace_conv_1000_real.csv（历史口径）；
2. SLO 模式从"统一 6000/20"换成三档 (2000,10)/(4000,15)/(6000,20)。

结论预期：统一 SLO 下二级几乎无差异；三档 SLO 下 SLO Balance 才拉开差距。
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulator_v5.controller import joint_controller_instance_simulation as jc  # noqa: E402
from simulator_v5.controller.registry import (  # noqa: E402
    CONTROLLER_REGISTRY, PRIMARY, ControllerSpec,
)

PRIMARY_LIST = [("pso", "pso_slo"), ("pointwise", "learned_bandit")]
SECONDARY = [("rr", "round_robin", "round_robin"),
             ("balance", "slo_balance", "slo_balance"),
             ("balance_v3", "slo_balance_v3", "slo_balance")]
CKPT = "simulator_v5/checkpoints_pointwise/seed777.pt"
DATASET = "simulator_v5/dataset/data/AzureLLMInferenceTrace_conv_1000_real.csv"
TIERS = [(2000.0, 10.0, 1e9), (4000.0, 15.0, 1e9), (6000.0, 20.0, 1e9)]
QS = [5.0, 7.0, 9.0]


def register():
    for _, base_name in PRIMARY_LIST:
        base = CONTROLLER_REGISTRY[base_name]
        if base.kind != PRIMARY:
            continue
        for _, p_sec, d_sec in SECONDARY:
            key = f"{base_name}__{p_sec}" if p_sec == d_sec else f"{base_name}__{p_sec}__{d_sec}"
            CONTROLLER_REGISTRY[key] = ControllerSpec(key, base.kind, (p_sec, d_sec),
                                                      base.select_pair)


def _base_args(slo_mode: str):
    register()
    saved, sys.argv = sys.argv, ["x"]
    try:
        base = jc.parse_args()
    finally:
        sys.argv = saved
    base.dataset = Path(DATASET)
    base.limit = 1000
    base.cross_bandwidth_mbps = 750.0
    base.local_bandwidth_mbps = 20000.0
    base.seed = 0
    if Path(CKPT).exists():
        base.model_path = Path(CKPT)
    if slo_mode == "3tier":
        base.per_request_slo = "fixed"
        base.per_request_tiers = TIERS
    else:
        base.per_request_slo = None
    return base


def _run(job):
    l1, l2, pol, q, mode = job
    base = _base_args(mode)
    base.policy, base.qps = pol, q
    try:
        r = jc.simulate(base)
    except Exception as exc:                                  # noqa: BLE001
        return {"l1": l1, "l2": l2, "mode": mode, "policy": pol, "qps": q,
                "error": f"{type(exc).__name__}: {exc}"}
    slo = r.get("slo_attainment") or {}
    return {
        "l1": l1, "l2": l2, "mode": mode, "policy": pol, "qps": q,
        "slo_all": slo.get("all"), "slo_ttft": slo.get("ttft"),
        "slo_tpot": slo.get("tpot"),
        "gput_tok": r.get("goodput_tokens_per_second"),
        "gput_req": r.get("goodput_requests_per_second"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", default="simulator_v5/artifacts/data/probe_slo_tier.csv")
    a = ap.parse_args()

    jobs = [(l1, l2, (f"{base}__{p_sec}" if p_sec == d_sec else f"{base}__{p_sec}__{d_sec}"), q, mode)
            for l1, base in PRIMARY_LIST
            for l2, p_sec, d_sec in SECONDARY
            for q in QS
            for mode in ("uniform", "3tier")]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), start=1):
            row = fut.result()
            rows.append(row)
            if "error" in row:
                print(f"[{n}/{len(jobs)}] FAIL {row['policy']} {row['mode']} "
                      f"qps={row['qps']}: {row['error']}", flush=True)
            else:
                print(f"[{n}/{len(jobs)}] {row['mode']:7s} {row['policy']:26s} "
                      f"qps={row['qps']:4.1f} slo={row['slo_all']:.3f} "
                      f"tok={row['gput_tok']:.0f}", flush=True)

    ok = [r for r in rows if "error" not in r]
    out = Path(a.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "l1", "l2", "mode", "policy", "qps", "slo_all", "slo_ttft",
            "slo_tpot", "gput_tok", "gput_req"])
        w.writeheader()
        w.writerows(ok)
    print(f"saved {out} ({len(ok)} rows, {len(rows) - len(ok)} failed)")

    # ---- 汇总：三档 SLO 下二级调度的差距 ----
    for mode in ("uniform", "3tier"):
        for l1, _ in PRIMARY_LIST:
            for q in QS:
                cell = {}
                for r in ok:
                    if r["mode"] == mode and r["l1"] == l1 and abs(r["qps"] - q) < 1e-6:
                        cell[r["l2"]] = (r["slo_all"], r["gput_tok"])
                if len(cell) >= 3:
                    base = cell["rr"]
                    print(f"{mode:7s} {l1:9s} qps={q:4.1f} "
                          + "  ".join(f"{k}:{v[1] / 1000:5.1f}/{v[0]:.3f}"
                                      for k, v in cell.items())
                          + f"  balance_vs_rr={(cell['balance'][1] / base[1] - 1) * 100:+.1f}%"
                          + (f"  v3_vs_rr={(cell['balance_v3'][1] / base[1] - 1) * 100:+.1f}%"
                             if "balance_v3" in cell else ""))


if __name__ == "__main__":
    main()
