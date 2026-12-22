"""跨拓扑评测：同一个 DDQN 权重在不同池布局 / QPS / seed 下对比。

评测口径与 qps_scan 一致（SLO 只算 TTFT+TPOT，忽略 E2E），但强调可复现：
每个 (topology, qps, policy) 固定跑 ``rounds`` 个 seed（seed=0..rounds-1），
同时写入 env.seed 与 shuffle_seed，保证同一 seed 下到达顺序、随机性完全一致。

拓扑通过 args 显式指定（不依赖随机 drop/expand）：
- ``prefill_pools`` / ``decode_pools``：活跃池名列表；
- ``prefill_instances`` / ``decode_instances``：按池覆盖实例数；
- ``prefill_pool_specs`` / ``decode_pool_specs``：按池覆盖算力 / 吞吐 / 速度系数；
- ``max_pools_per_side``：槽位上限（扩张到 4P4D 时需要）。

用法（仓库根目录）：
    python -m simulator_v5.rl.analysis.eval_topologies \
        --model-path simulator_v5/checkpoints_ddqn/latest.pt \
        --qps 4,5,6,7,8 --rounds 3 --policies learned_scorer,pso_slo
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATASET = (
    Path(__file__).resolve().parents[2] / "dataset" / "data"
    / "AzureLLMInferenceTrace_conv_hot_1hour.csv"
)
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "checkpoints_ddqn" / "latest.pt"
RESULT_ROOT = Path(__file__).resolve().parents[2] / "result" / "eval_topologies"

SLO_TTFT_MS = 6000.0
SLO_TPOT_MS = 20.0
SLO_E2E_MS = 25000.0

# 拓扑矩阵：覆盖 默认 / 删池 / 扩池 / 加实例 / 弱算力 五类场景
TOPOLOGIES = {
    "base_3p3d": {},
    "drop_p3_d3": {
        "prefill_pools": ["P1", "P2"],
        "decode_pools": ["D1", "D2"],
    },
    "expand_p1_d1": {
        "prefill_pools": ["P1", "P2", "P3", "P1_copy"],
        "decode_pools": ["D1", "D2", "D3", "D1_copy"],
        "max_pools_per_side": 4,
    },
    "instances_4x": {
        "prefill_instances": {"P1": 4, "P2": 4},
        "decode_instances": {"D1": 4, "D2": 4},
    },
    "weak_p3_d3": {
        "prefill_pool_specs": {
            "P3": {"flops": 17.79, "max_prompt_throughput": 1411.68675, "speed_factor": 0.5},
        },
        "decode_pool_specs": {
            "D3": {"mem_bandwidth": 468.0, "speed_factor": 0.5},
        },
    },
}


def build_args(qps: float, seed: int, limit: int, policy: str,
               dataset: Path, model_path: Path, overrides: dict) -> SimpleNamespace:
    args = SimpleNamespace(
        dataset=str(dataset),
        limit=limit,
        qps=qps,
        scenario="dynamic",
        time_scale=None,
        slo_ttft_ms=SLO_TTFT_MS,
        slo_tpot_ms=SLO_TPOT_MS,
        slo_e2e_ms=SLO_E2E_MS,
        max_num_batched_tokens=4096,
        distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=20000.0,
        cross_bandwidth_mbps=1000.0,
        compress_factor=1.0,
        local_rtt_ms=0.05,
        cross_rtt_ms=2.0,
        enable_nic_sharing=True,
        nic_bandwidth_mbps=750.0,
        nic_efficiency=1.0,
        nic_queue="ps",
        policy=policy,
        model_path=str(model_path),
        instance_prefill_policy=("slo_balance" if policy == "learned_scorer" else None),
        instance_decode_policy=("slo_aware" if policy == "learned_scorer" else None),
        dataset_pool_limit=limit,
        shuffle_seed=seed,
        seed=seed,
        instances_per_pool=2,
        pool_dropout_prob=0.0,
        pool_expand_prob=0.0,
        min_pools_per_side=2,
        max_pools_per_side=3,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def run_one(model, env_args, device: str) -> dict:
    from simulator_v5.env.simulator import BanditEnv

    env = BanditEnv()
    env.reset(seed=int(getattr(env_args, "seed", 0)), args=env_args)
    while not env.done:
        obs = env.peek_observation()
        if obs is None:
            env.step(0)
            continue
        if model is None:
            env.step()                      # 基线策略内部自选
        else:
            from simulator_v5.rl.training.train_ddqn import greedy_action
            env.step(greedy_action(model, obs, 0.0, device))
    return env.get_result()


def _agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return 0.0, 0.0
    return float(statistics.mean(values)), (float(statistics.stdev(values)) if len(values) > 1 else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="DDQN 跨拓扑评测")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--qps", default="4,5,6,7,8")
    parser.add_argument("--rounds", type=int, default=3, help="每个组合的 seed 数")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--policies", default="learned_scorer",
                        help="逗号分隔：learned_scorer,pso_slo,round_robin,...")
    parser.add_argument("--topologies", default=",".join(TOPOLOGIES),
                        help="逗号分隔的拓扑名")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-request-slo", choices=["none", "tier"], default="none",
                        help="逐请求 SLO：none=全局统一；tier=按请求 id 分三档")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    qps_list = [float(x) for x in args.qps.split(",") if x.strip()]
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    topo_names = [x.strip() for x in args.topologies.split(",") if x.strip()]

    model = None
    if "learned_scorer" in policies:
        from simulator_v5.rl.agents.ddqn import load_checkpoint
        if not args.model_path.exists():
            raise SystemExit(f"缺少权重: {args.model_path}")
        model = load_checkpoint(args.model_path, map_location=args.device)
        model.to(args.device)
        print(f"已加载权重: {args.model_path} (device={args.device})")

    out_dir = args.output_dir or RESULT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    from simulator_v5.experiment.qps_scan import compute_metrics

    rows = []
    for topo_name in topo_names:
        overrides = TOPOLOGIES.get(topo_name)
        if overrides is None:
            raise SystemExit(f"未知拓扑: {topo_name}")
        for policy in policies:
            for qps in qps_list:
                per_seed = []
                for seed in range(args.rounds):
                    run_overrides = dict(overrides)
                    if args.per_request_slo != "none":
                        run_overrides["per_request_slo"] = args.per_request_slo
                    env_args = build_args(qps, seed, args.limit, policy,
                                          args.dataset, args.model_path, run_overrides)
                    result = run_one(model if policy == "learned_scorer" else None,
                                     env_args, args.device)
                    metrics = compute_metrics(result)
                    metrics["seed"] = seed
                    per_seed.append(metrics)
                record = {
                    "topology": topo_name,
                    "policy": policy,
                    "qps": qps,
                }
                for key in ("slo_rate_no_e2e", "all_slo_rate", "goodput_tokens_per_second",
                            "goodput_tokens", "ttft_p99_ms", "local_pair_ratio"):
                    mean, std = _agg([m[key] for m in per_seed])
                    record[key] = mean
                    record[key + "__std"] = std
                rows.append(record)
                print(f"[{topo_name:<14}] {policy:<15} qps={qps:<4g} "
                      f"slo={record['slo_rate_no_e2e']:.4f} "
                      f"gp_tps={record['goodput_tokens_per_second']:.1f} "
                      f"ttft_p99={record['ttft_p99_ms']:.0f}ms "
                      f"local={record['local_pair_ratio']*100:.1f}%")

    csv_path = out_dir / "topology_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / "topology_eval.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n按拓扑汇总（跨 QPS 平均）：")
    for topo_name in topo_names:
        for policy in policies:
            sub = [r for r in rows if r["topology"] == topo_name and r["policy"] == policy]
            if not sub:
                continue
            print(f"  {topo_name:<14} {policy:<15} "
                  f"slo={statistics.mean(r['slo_rate_no_e2e'] for r in sub):.4f}  "
                  f"gp_tps={statistics.mean(r['goodput_tokens_per_second'] for r in sub):.1f}")
    print(f"\n已保存: {csv_path}")
    print(f"已保存: {json_path}")


if __name__ == "__main__":
    main()
