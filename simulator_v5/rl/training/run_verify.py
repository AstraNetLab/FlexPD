"""S1 评估 runner（E1~E4）。

设计原则：每个 runner 独立可调用，只做"一轮固定评估集 + 写 CSV"，不训练。
S1 只要求各跑 1 个组合验证路径通，正式矩阵留待后续。

用法：
    python -m simulator_v5.rl.training.run_verify --exp E1 --ckpt-dir ... --out ...
    python -m simulator_v5.rl.training.run_verify --exp all
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .train_bandit import (
    CONFIG,
    make_bandit_env_args,
    _percentile,
)
from ..agents.pointwise_bandit import load_checkpoint
from ..bandit_features import build_bandit_features, structural_mask
from ...env.pools import DECODE_POOLS, PREFILL_POOLS
from ...env.simulator import BanditEnv
from ...env.topology import is_local_pair

FIELDS = ["n_cand", "policy", "topology", "qps", "instances", "seed",
          "goodput", "goodput_req", "slo_rate", "ttft_p50", "tpot_p50",
          "queue_depth", "trunc_rate", "requests"]


def _pair_capacity(p_name: str, d_name: str) -> float:
    """候选对的算力权重（∝ 实测吞吐的代理量）：prefill 吞吐 × decode 带宽。"""
    ps = PREFILL_POOLS.get(p_name)
    ds = DECODE_POOLS.get(d_name)
    if ps is None or ds is None:
        return 1.0
    pv = getattr(ps, "pool_prompt_throughput", None) or getattr(ps, "flops", 1.0)
    dv = getattr(ds, "mem_bandwidth", None) or getattr(ds, "max_decode_req_num", 1.0)
    return float(max(float(pv), 1e-9) * max(float(dv), 1e-9)) ** 0.5


def _pick_action(policy: str, model, env, obs, rng, state: dict) -> int:
    """选择候选槽位。state 保存跨 step 的轮询/权重缓存。"""
    mask = structural_mask(env, obs)
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        return 0
    if policy == "ours":
        return model.act(build_bandit_features(env, obs), mask)
    if policy == "random":
        return int(rng.choice(valid))
    if policy == "least_loaded":
        # 选 decode 队列最轻的候选；平局随机打破
        loads = env._normalized_decode_loads()
        pairs = getattr(env, "pairs", [])
        vals = np.array([
            float(loads.get(pairs[i][1], 0.0)) if i < len(pairs) else 0.0
            for i in valid
        ])
        best = vals.min()
        tied = valid[vals <= best + 1e-12]
        return int(rng.choice(tied))
    # 两种轮询：plain RR 与按算力加权的 RR
    if "weighted" not in state:
        pairs = getattr(env, "pairs", [])
        state["weighted"] = [
            _pair_capacity(*pairs[i]) if i < len(pairs) else 1.0 for i in range(len(pairs))
        ]
    weights = np.asarray(state["weighted"])
    if policy == "capacity_rr":
        w = weights[valid] if weights.size > int(valid.max()) else np.ones_like(valid, float)
        mult = np.clip(np.round(w / max(w.min(), 1e-9)).astype(int), 1, 20)
        seq = np.repeat(valid, mult)
        a = int(seq[state["rr"] % len(seq)])
    else:  # rr
        a = int(valid[state["rr"] % len(valid)])
    state["rr"] += 1
    return a


def run_policy(
    model,
    *,
    policy: str,
    qps: float,
    limit: int,
    seed: int,
    pool_counts: Optional[List[int]] = None,
    instance_choices: Optional[List[int]] = None,
    frozen: bool = True,
    config: Optional[dict] = None,
    horizon_ms: float = 8000.0,
) -> dict:
    """在固定评估集上跑一轮指定策略，返回系统级指标。"""
    cfg = dict(config or CONFIG)
    topo = None
    if not frozen:
        topo = {
            "pool_counts": pool_counts or [3],
            "instance_choices": instance_choices or [2],
            "instances_per_pool": 2,
            "max_pools_per_side": cfg.get("max_pools_per_side", 3),
        }
    args = make_bandit_env_args(limit, qps, cfg, seed=seed, topo=topo, frozen=frozen)
    env = BanditEnv()
    obs = env.reset(seed=seed, args=args)

    rng = np.random.default_rng(seed)
    state = {"rr": 0}
    n_cand = 0
    q_depths = []
    horizon_ms = float(horizon_ms or 0.0)
    while not env.done:
        obs = env.peek_observation()
        if obs is None:
            env.step(0)
            continue
        if not n_cand:
            n_cand = int(structural_mask(env, obs).sum())
        try:
            loads = env._normalized_decode_loads()
            q_depths.append(float(np.mean(list(loads.values()))) if loads else 0.0)
        except Exception:
            pass
        a = _pick_action(policy, model, env, obs, rng, state)
        env.step(a)

    result = env.get_result()
    records = result.get("request_records", [])
    n = len(records)
    slo = sum(1 for r in records if r.get("ttft_met") and r.get("tpot_met")) / max(1, n)
    # 本地（PCIe）配对占比：带宽档位变化时，这个指标最能说明策略是否真的在适应
    pair_counts = result.get("pair_counts", {})
    total_pairs = sum(pair_counts.values())
    local_pairs = 0
    for key, cnt in pair_counts.items():
        parts = key.split("->")
        if len(parts) == 2 and is_local_pair(parts[0], parts[1]):
            local_pairs += cnt
    pcie_ratio = local_pairs / max(1, total_pairs)
    # 截断率代理：评估期不存在反事实截断，用"TTFT 超过训练 horizon 的请求占比"衡量
    if horizon_ms > 0 and n:
        slow = sum(1 for r in records if float(r.get("ttft_ms", 0.0)) > horizon_ms)
        trunc_rate = slow / n
    else:
        trunc_rate = float("nan")
    return {
        "n_cand": n_cand,
        "policy": policy,
        "qps": qps,
        "instances": ",".join(str(x) for x in (instance_choices or [2])),
        # 主口径：decode 输出 token/s（口径与论文一致）；请求数级另存一列备查
        "goodput": float(result.get("goodput_decode_tokens_per_second", 0.0)),
        "goodput_req": float(result.get("goodput_requests_per_second", 0.0)),
        "slo_rate": slo,
        "pcie_ratio": float(pcie_ratio),
        "ttft_p50": _percentile([r["ttft_ms"] for r in records], 0.5),
        "tpot_p50": _percentile([r["tpot_ms"] for r in records], 0.5),
        "queue_depth": float(np.mean(q_depths)) if q_depths else float("nan"),
        "trunc_rate": trunc_rate,
        "requests": n,
    }


def _write(path: Path, rows: List[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"[run_verify] 写出 {path}  ({len(rows)} 行)")
    return path


def run_scalability(ckpt: Path, out: Path, limit: int = 200,
                    seeds=(2024, 2025, 2026), qps: float = 8.0) -> Path:
    """E1：候选数 × 5 种策略的可扩展性（F8/C2 的数据源）。

    额外输出 ``eval_methods.csv``，列固定为 method,n_cand,goodput,goodput_std
    （跨 seed 的均值与总体标准差），供 fig_C2 直接读取。
    """
    model = load_checkpoint(ckpt)
    rows = []
    for k in (2, 3):
        for policy in ("ours", "least_loaded", "capacity_rr", "rr", "random"):
            for sd in seeds:
                r = run_policy(model, policy=policy, qps=qps, limit=limit, seed=int(sd),
                               pool_counts=[k], instance_choices=[2], frozen=False)
                r["topology"] = f"{k}P{k}D"
                r["seed"] = int(sd)
                rows.append(r)
            sub = [x for x in rows if x["n_cand"] == k * k and x["policy"] == policy]
            print(f"  n_cand={k*k:2d} {policy:12s} goodput={np.mean([x['goodput'] for x in sub]):8.2f}"
                  f"±{np.std([x['goodput'] for x in sub]):6.2f} "
                  f"slo={np.mean([x['slo_rate'] for x in sub]):.3f}")

    detail = _write(out, rows)
    name = {"ours": "Ours", "least_loaded": "LeastLoaded", "capacity_rr": "CapacityRR",
            "rr": "RR", "random": "Random"}
    order = list(name.values())
    buckets: dict = {}
    for r in rows:
        buckets.setdefault((name[r["policy"]], int(r["n_cand"])), []).append(float(r["goodput"]))
    lines = ["method,n_cand,goodput,goodput_std"]
    for (m, n), v in sorted(buckets.items(), key=lambda t: (t[0][1], order.index(t[0][0]))):
        lines.append(f"{m},{n},{np.mean(v):.4f},{np.std(v):.4f}")
    methods_csv = out.parent / "eval_methods.csv"
    methods_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  规格格式已写入 {methods_csv}")
    return detail


def run_slo_sweep(ckpt: Path, out: Path, limit: int = 200, seed: int = 2024,
                  policies=("ours", "least_loaded", "rr")) -> Path:
    """E7：同一权重在不同 SLO 口径下的表现对比。

    训练期 SLO 固定为 (6000, 20)；这里专门测 3 档与各单档，用于回答
    "策略的优势是否只在严格 SLO 下才显现"。
    """
    import csv as _csv

    model = load_checkpoint(ckpt)
    sets = {
        "3tier": [(2000.0, 10.0, 1e9), (4000.0, 15.0, 1e9), (6000.0, 20.0, 1e9)],
        "single2000": [(2000.0, 10.0, 1e9)],
        "single4000": [(4000.0, 15.0, 1e9)],
        "single6000": [(6000.0, 20.0, 1e9)],
    }
    rows = []
    for tag, tiers in sets.items():
        cfg = dict(CONFIG)
        cfg["per_request_slo"] = "fixed"
        cfg["fixed_tiers"] = list(tiers)
        for pol in policies:
            r = run_policy(model, policy=pol, qps=8.0, limit=limit, seed=seed,
                           frozen=True, config=cfg)
            r["slo_set"] = tag
            rows.append(r)
            print(f"  {tag:11s} {pol:12s} slo={r['slo_rate']:.4f} "
                  f"goodput={r['goodput']:8.2f} ttft50={r['ttft_p50']:8.1f} "
                  f"tpot50={r['tpot_p50']:7.2f}")
    cols = ["slo_set", "policy", "qps", "slo_rate", "goodput", "goodput_req",
            "ttft_p50", "tpot_p50", "requests"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out


def run_net_sweep(ckpt: Path, out: Path, limit: int = 200, seed: int = 2024,
                  qps: float = 8.0,
                  policies=("ours", "least_loaded", "capacity_rr", "rr")) -> Path:
    """E8：同一权重在不同机内/机间带宽下的表现（带宽随机化训练是否真学到适应性）。

    档位与训练期 ``net_rotation`` 对齐（N750/N300/N1500/Npcie5），另加 N100 做
    训练未见的外推检验。判据不是"每档都赢"，而是：
      - 同一权重在跨机变慢（N300/N100）时本地占比应上升；
      - 机内变慢（Npcie5）时本地占比应下降；
      - 各档 goodput 不出现相对 RR/least_loaded 的系统性塌陷。
    """
    import csv as _csv

    model = load_checkpoint(ckpt)
    nets = {
        "N750": (750.0, 20000.0),
        "N300": (300.0, 20000.0),
        "N1500": (1500.0, 20000.0),
        "Npcie5": (750.0, 5000.0),
        "Npcie200": (750.0, 200.0),   # 训练未见：机内比机间更慢 → 应主动 spill 到跨机
        "N100": (100.0, 20000.0),
    }
    rows = []
    for tag, (cross, local) in nets.items():
        cfg = dict(CONFIG)
        cfg["cross_bandwidth_mbps"] = float(cross)
        cfg["local_bandwidth_mbps"] = float(local)
        for pol in policies:
            r = run_policy(model, policy=pol, qps=qps, limit=limit, seed=seed,
                           frozen=True, config=cfg)
            r["net"] = tag
            r["cross_mbps"] = float(cross)
            r["local_mbps"] = float(local)
            r["policy"] = pol
            rows.append(r)
            print(f"  {tag:8s} {pol:12s} slo={r['slo_rate']:.4f} "
                  f"goodput={r['goodput']:8.2f} pcie={r['pcie_ratio']:.3f} "
                  f"ttft50={r['ttft_p50']:8.1f} tpot50={r['tpot_p50']:7.2f} "
                  f"q={r['queue_depth']:.3f}")
    cols = ["net", "cross_mbps", "local_mbps", "policy", "qps", "slo_rate", "goodput",
            "goodput_req", "pcie_ratio", "ttft_p50", "tpot_p50", "queue_depth", "requests"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[run_verify] 写出 {out}  ({len(rows)} 行)")
    return out


def run_qps_scan(ckpt: Path, out: Path, limit: int = 200,
                 seeds=(2024, 2025, 2026),
                 qps_list=(6.0, 8.0, 10.0, 12.0, 14.0)) -> Path:
    """E5：QPS 扫描（冻结策略，纯推理，每档 ≥3 个 episode 取均值）。

    用于确定"策略有发挥空间"的评估点（SLO 落在 0.85~0.92）。
    """
    model = load_checkpoint(ckpt)
    rows = []
    for qps in qps_list:
        for sd in seeds:
            r = run_policy(model, policy="ours", qps=float(qps), limit=limit, seed=int(sd))
            r["topology"] = "3P3D"
            r["seed"] = int(sd)
            rows.append(r)
        sub = [x for x in rows if x["qps"] == qps]
        print(f"  qps={qps:<5} slo={np.mean([x['slo_rate'] for x in sub]):.4f} "
              f"goodput={np.mean([x['goodput'] for x in sub]):8.2f} "
              f"q={np.mean([x['queue_depth'] for x in sub]):.3f} "
              f"trunc={np.mean([x['trunc_rate'] for x in sub]):.3f}")
    return _write(out, rows)


def run_goodput_qps(ckpt: Path, out: Path, limit: int = 200, seed: int = 2024,
                    qps_list=(4.0, 8.0, 10.0)) -> Path:
    """E2：固定 3P3D×2 下 goodput / SLO 随 QPS 的变化（ours + rr 对照）。"""
    model = load_checkpoint(ckpt)
    rows = []
    for qps in qps_list:
        for policy in ("ours", "rr"):
            r = run_policy(model, policy=policy, qps=qps, limit=limit, seed=seed)
            r["topology"] = "3P3D"
            rows.append(r)
            print(f"  qps={qps:<5} {policy:6s} goodput={r['goodput']:.3f} slo={r['slo_rate']:.3f}")
    return _write(out, rows)


def run_ablation(ckpt: Path, out: Path, limit: int = 200, seed: int = 2024,
                 qps: float = 8.0) -> Path:
    """E3：单实例（机内饱和）消融。

    说明：no-local / no-entropy 属于训练侧变量（需另训模型），S1 只做评估侧可测的
    单实例档。
    """
    model = load_checkpoint(ckpt)
    rows = []
    for inst in ([2], [1]):
        r = run_policy(
            model, policy="ours", qps=qps, limit=limit, seed=seed,
            pool_counts=[3], instance_choices=inst, frozen=False,
        )
        r["topology"] = "3P3D"
        rows.append(r)
        print(f"  instances={inst[0]} goodput={r['goodput']:.3f} slo={r['slo_rate']:.3f}")
    return _write(out, rows)


def run_light_multi(ckpt: Path, out: Path, limit: int = 150, seed: int = 2024,
                    qps: float = 8.0) -> Path:
    """E4：轻量多拓扑（4 组合），用于训练中提前预警"某拓扑崩了"。"""
    model = load_checkpoint(ckpt)
    combos = [
        (2, 2), (2, 3), (3, 2), (3, 3),
    ]
    rows = []
    for pc, ic in combos:
        r = run_policy(
            model, policy="ours", qps=qps, limit=limit, seed=seed,
            pool_counts=[pc], instance_choices=[ic], frozen=False,
        )
        r["topology"] = f"{pc}P{pc}D_i{ic}"
        rows.append(r)
        print(f"  {r['topology']:14s} goodput={r['goodput']:.3f} slo={r['slo_rate']:.3f}")
    return _write(out, rows)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="S1 评估 runner")
    ap.add_argument("--exp", default="all",
                    choices=["E1", "E2", "E3", "E4", "E5", "E7", "E8", "all"])
    ap.add_argument("--ckpt", default="simulator_v5/result/s1_main/latest_seed777.pt")
    ap.add_argument("--out-dir", default="simulator_v5/result/s1_main")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()

    ckpt = Path(a.ckpt)
    out_dir = Path(a.out_dir)
    if not ckpt.exists():
        raise SystemExit(f"checkpoint 不存在: {ckpt}")
    outs = {}
    if a.exp in ("E1", "all"):
        outs["E1"] = str(run_scalability(
            ckpt, out_dir.parent / "eval_scalability.csv", limit=a.limit,
            seeds=(a.seed, a.seed + 1, a.seed + 2)))
    if a.exp in ("E2", "all"):
        outs["E2"] = str(run_goodput_qps(ckpt, out_dir / "eval_by_qps.csv",
                                         limit=a.limit, seed=a.seed))
    if a.exp in ("E3", "all"):
        outs["E3"] = str(run_ablation(ckpt, out_dir / "eval_ablation.csv",
                                      limit=a.limit, seed=a.seed))
    if a.exp in ("E5", "all"):
        outs["E5"] = str(run_qps_scan(ckpt, out_dir / "qps_scan.csv", limit=a.limit))
    if a.exp in ("E7", "all"):
        outs["E7"] = str(run_slo_sweep(ckpt, out_dir / "slo_sweep.csv", limit=a.limit))
    if a.exp in ("E8", "all"):
        outs["E8"] = str(run_net_sweep(ckpt, out_dir / "net_sweep.csv", limit=a.limit,
                                       seed=a.seed))
    if a.exp in ("E4", "all"):
        outs["E4"] = str(run_light_multi(ckpt, out_dir / "eval_multi_topo.csv",
                                         limit=a.limit, seed=a.seed))
    print(json.dumps(outs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
