"""SLO 扫描：在固定拓扑 / 数据集下，比较不同 SLO 档位对一级 / 二级调度的影响。

支持两种评估口径：
- ``ttft_tpot``（conv）：TTFT 与 TPOT 同时达标才算满足，GoodPut 只统计这类请求；
- ``e2e``（code）：只看 E2E 是否达标；二级调度器仍用 E2E 预算拆分出的
  TTFT/TPOT 目标（env.per_request_slo="e2e"）。

用法（仓库根目录）：
    # conv：TTFT ms : TPOT ms
    python -m simulator_v5.experiment.slo_sweep \
        --dataset simulator_v5/dataset/data/AzureLLMInferenceTrace_conv_hot_1hour.csv \
        --objective ttft_tpot --slo 600:10,1000:12,1500:15,3000:18,6000:20 \
        --policies rr,pso,ddqn --secondaries rr,sb --qps 5,6,7,8 --rounds 3

    # code：E2E ms
    python -m simulator_v5.experiment.slo_sweep \
        --dataset simulator_v5/dataset/data/AzureLLMInferenceTrace_code_hot_1hour.csv \
        --objective e2e --slo 1000,2000,4000,8000,16000,30000 \
        --policies rr,pso,ddqn --secondaries rr,sb --qps 4,5,6,7,8 --rounds 3
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simulator_v5.experiment.qps_scan import build_args  # noqa: E402
from simulator_v5.env.simulator import BanditEnv  # noqa: E402

RESULT_ROOT = Path(__file__).resolve().parents[1] / "result" / "slo_sweep"

POLICY_MAP = {
    "rr": "round_robin",
    "pso": "pso_slo",
    "ddqn": "learned_scorer",
    "bandit": "learned_bandit",
}
SECONDARY_MAP = {
    "rr": ("round_robin", "round_robin"),
    # SLO Balance：prefill 类感知选择（FIFO），decode 类感知 SLO-aware
    "sb": ("slo_balance", "slo_aware"),
    # SLO Balance 增强版：prefill 用整条队列违约风险做决策，decode 不变
    "sb2": ("slo_balance_v2", "slo_aware"),
    # PDSchedule：prefill 选择同 slo_balance，但启用 deadline/PSO 组批；
    # decode 用 PDSchedule 的 slo_aware（安全集合内选 min_margin 最大）
    "pd": ("pdschedule", "pdschedule"),
    # 通用 SLO 感知：逐请求违约/余量，不依赖档位数
    "sg": ("slo_generic", "slo_generic"),
    # 通用 SLO 感知：decode 改为负载优先（PDSchedule 风格）
    "sg_lf": ("slo_generic", "slo_generic_load"),
}


def parse_slo(text: str, objective: str):
    """把一个 SLO 档位解析成 (label, ttft_ms, tpot_ms, e2e_ms)。"""
    text = text.strip()
    if objective == "e2e":
        e2e = float(text)
        return f"e2e={e2e:g}ms", 6000.0, 20.0, e2e
    ttft_s, tpot_s = text.split(":")
    ttft, tpot = float(ttft_s), float(tpot_s)
    return f"ttft={ttft:g}ms,tpot={tpot:g}ms", ttft, tpot, 1e9


def _is_bandit_model(model) -> bool:
    return model is not None and type(model).__name__ == "PointwiseBanditScorer"


def run_one(model, env_args, device: str):
    env = BanditEnv()
    env.reset(seed=int(getattr(env_args, "seed", 0)), args=env_args)
    while not env.done:
        obs = env.peek_observation()
        if obs is None:
            env.step(0)
            continue
        if model is None:
            env.step()
        elif _is_bandit_model(model):
            from simulator_v5.rl.bandit_features import build_bandit_features
            feats = build_bandit_features(env, obs)
            env.step(model.act(feats, obs.mask))
        else:
            from simulator_v5.rl.training.train_ddqn import greedy_action
            env.step(greedy_action(model, obs, 0.0, device))
    return env


def gate_metrics(result: dict, objective: str, tier_map: dict | None = None) -> dict:
    records = result["request_records"]
    if objective == "e2e":
        met = [r for r in records if r["e2e_met"]]
    else:
        met = [r for r in records if r["ttft_met"] and r["tpot_met"]]
    duration_s = max(
        1e-9,
        (max(float(r["decode_done_ms"]) for r in records)
         - min(float(r["arrival_ms"]) for r in records)) / 1000.0,
    )
    n = max(1, len(records))
    out = {
        "slo_rate": len(met) / n,
        "goodput_tokens_per_second": sum(
            int(r["prompt_tokens"]) + int(r["response_tokens"]) for r in met
        ) / duration_s,
        "ttft_rate": sum(r["ttft_met"] for r in records) / n,
        "tpot_rate": sum(r["tpot_met"] for r in records) / n,
        "e2e_rate": sum(r["e2e_met"] for r in records) / n,
        "ttft_p99_ms": _p99([r["ttft_ms"] for r in records]),
        "tpot_p99_ms": _p99([r["tpot_ms"] for r in records]),
        "e2e_p99_ms": _p99([r["e2e_ms"] for r in records]),
    }
    if tier_map:
        for tier in ("tight", "medium", "loose"):
            sub = [r for r in records if tier_map.get(r["request_id"]) == tier]
            if not sub:
                continue
            if objective == "e2e":
                tier_met = sum(r["e2e_met"] for r in sub)
            else:
                tier_met = sum(r["ttft_met"] and r["tpot_met"] for r in sub)
            out[f"slo_rate_{tier}"] = tier_met / len(sub)
    return out


def _p99(values) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, int(round(0.99 * (len(ordered) - 1))))
    return ordered[idx]


def _agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return 0.0, 0.0
    return float(statistics.mean(values)), (
        float(statistics.stdev(values)) if len(values) > 1 else 0.0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SLO 档位扫描")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--objective", choices=["ttft_tpot", "e2e"], required=True)
    parser.add_argument("--slo", default="",
                        help="conv: '6000:20,1500:15'；code: '2000,8000,25000'；"
                             "--per-request-slo mixed 时可留空")
    parser.add_argument("--per-request-slo", choices=["none", "mixed", "fixed"], default="none",
                        help="none=统一 SLO；mixed=按规模缩放的混合；fixed=固定数值分档")
    parser.add_argument("--fixed-tiers", default="",
                        help="fixed 模式的三档：conv '1000:10,2000:15,6000:20'；code '1000,2000,8000'")
    parser.add_argument("--e2e-split", action="store_true",
                        help="e2e 模式：把 E2E 预算按输出长度拆成 TTFT + (N-1)×TPOT")
    parser.add_argument("--e2e-ref-tpot", type=float, default=20.0,
                        help="e2e_split 的参考 TPOT（ms）")
    parser.add_argument("--e2e-min-ttft", type=float, default=50.0,
                        help="e2e_split 的 TTFT 下限（ms），避免负预算")
    parser.add_argument("--instances-per-pool", type=int, default=2,
                        help="每个 P/D 池的实例数（默认 2）")
    parser.add_argument("--qps-burst", type=int, default=1,
                        help="每次同时注入的请求数；>1 产生瞬时排队，放大实例级均衡差异")
    parser.add_argument("--prefill-straggler", type=float, default=1.0,
                        help="每池最后一个 prefill 实例的降速系数（<1 变慢）")
    parser.add_argument("--decode-straggler", type=float, default=1.0,
                        help="每池最后一个 decode 实例的降速系数（<1 变慢）")
    parser.add_argument("--nic-sharing", choices=["on", "off"], default="on",
                        help="off 时关闭机器级 NIC 串行排队（KV 传输互不影响）")
    parser.add_argument("--nic-queue", choices=["ps", "fifo", "stream"], default="ps",
                        help="stream=每实例一条串行 KV 通道，机器带宽在活跃实例间均分")
    parser.add_argument("--nic-bandwidth", type=float, default=750.0,
                        help="网卡有效带宽 Mbps（stream 模式下每台机器共享）")
    parser.add_argument("--policies", default="rr,pso,ddqn")
    parser.add_argument("--secondaries", default="rr,sb")
    parser.add_argument("--qps", default="5,6,7,8")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--bandit-path", type=Path, default=None,
                        help="learned_bandit 权重路径，默认 checkpoints_bandit/latest.pt")
    parser.add_argument("--bandit-no-instance-count", action="store_true",
                        help="bandit 特征去掉实例数两维（与训练时一致）")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    secondaries = [s.strip() for s in args.secondaries.split(",") if s.strip()]
    qps_list = [float(q) for q in args.qps.split(",") if q.strip()]
    if args.per_request_slo in ("mixed", "fixed") or args.e2e_split:
        label = "e2e_split" if args.e2e_split else args.per_request_slo
        slo_list = [(label, 6000.0, 20.0, 25000.0)]
    else:
        if not args.slo:
            raise SystemExit("统一 SLO 模式需要 --slo")
        slo_list = [parse_slo(item, args.objective) for item in args.slo.split(",") if item.strip()]

    model = None
    bandit_model = None
    if "ddqn" in policies:
        if args.model_path is None or not args.model_path.exists():
            raise SystemExit(f"DDQN 权重不存在: {args.model_path}")
        from simulator_v5.rl.agents.ddqn import load_checkpoint
        model = load_checkpoint(args.model_path, map_location=args.device)
        model.to(args.device)
        print(f"已加载 DDQN: {args.model_path} (device={args.device})")
    if "bandit" in policies:
        bp = args.bandit_path or (Path(__file__).resolve().parents[1] / "checkpoints_bandit" / "latest.pt")
        if not bp.exists():
            raise SystemExit(f"Bandit 权重不存在: {bp}（用 --bandit-path 指定）")
        from simulator_v5.rl.agents.pointwise_bandit import load_checkpoint
        bandit_model = load_checkpoint(bp, map_location=args.device)
        bandit_model.to(args.device)
        print(f"已加载 Bandit: {bp} (device={args.device})")

    out_dir = args.output_dir or RESULT_ROOT / (
        f"{args.dataset.stem.split('_')[1]}_{args.objective}_{time.strftime('%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, ttft_slo, tpot_slo, e2e_slo in slo_list:
        for policy in policies:
            for secondary in secondaries:
                for qps in qps_list:
                    per_seed = []
                    for seed in range(args.rounds):
                        env_args = build_args(
                            qps, args.limit, seed, POLICY_MAP[policy],
                            args.model_path or Path("unused"),
                            secondary=SECONDARY_MAP[secondary],
                        )
                        env_args.dataset = str(args.dataset)
                        env_args.dataset_pool_limit = args.limit
                        env_args.slo_ttft_ms = ttft_slo
                        env_args.slo_tpot_ms = tpot_slo
                        env_args.slo_e2e_ms = e2e_slo
                        use_e2e_split = bool(args.e2e_split and args.objective == "e2e")
                        env_args.per_request_slo = (
                            "e2e_split" if use_e2e_split
                            else ("fixed" if args.per_request_slo == "fixed"
                                  else ("mixed" if args.per_request_slo == "mixed"
                                        else ("e2e" if args.objective == "e2e" else None)))
                        )
                        if use_e2e_split:
                            env_args.e2e_tiers = [
                                float(item.strip())
                                for item in (args.fixed_tiers or "").split(",")
                                if item.strip()
                            ]
                            env_args.e2e_ref_tpot_ms = float(args.e2e_ref_tpot)
                            env_args.e2e_min_ttft_ms = float(args.e2e_min_ttft)
                        elif args.per_request_slo == "fixed":
                            tiers = []
                            for item in args.fixed_tiers.split(",") if args.fixed_tiers else []:
                                item = item.strip()
                                if not item:
                                    continue
                                if args.objective == "e2e":
                                    e2e = float(item)
                                    tiers.append((0.6 * e2e, 20.0, e2e))
                                else:
                                    ttft_s, tpot_s = item.split(":")
                                    tiers.append((float(ttft_s), float(tpot_s), 1e9))
                            env_args.per_request_tiers = tiers
                        env_args.slo_objective = args.objective
                        env_args.instances_per_pool = args.instances_per_pool
                        env_args.qps_burst = args.qps_burst
                        env_args.prefill_straggler_speed = args.prefill_straggler
                        env_args.decode_straggler_speed = args.decode_straggler
                        env_args.enable_nic_sharing = (args.nic_sharing == "on")
                        env_args.nic_queue = args.nic_queue
                        env_args.nic_bandwidth_mbps = args.nic_bandwidth
                        env_args.bandit_include_instance_count = not args.bandit_no_instance_count
                        env_args.seed = seed
                        env_args.shuffle_seed = seed
                        run_model = bandit_model if policy == "bandit" else (model if policy == "ddqn" else None)
                        env = run_one(run_model, env_args, args.device)
                        per_seed.append(
                            gate_metrics(env.get_result(), args.objective, env.request_slo_tier)
                        )
                    record = {
                        "dataset": args.dataset.name,
                        "objective": args.objective,
                        "slo": label,
                        "policy": policy,
                        "secondary": secondary,
                        "qps": qps,
                    }
                    for key in ("slo_rate", "goodput_tokens_per_second",
                                "ttft_rate", "tpot_rate", "e2e_rate",
                                "ttft_p99_ms", "tpot_p99_ms", "e2e_p99_ms",
                                "slo_rate_tight", "slo_rate_medium", "slo_rate_loose"):
                        values = [m.get(key) for m in per_seed]
                        if all(v is None for v in values):
                            record[key] = ""
                            record[key + "__std"] = ""
                            continue
                        mean, std = _agg(values)
                        record[key] = round(mean, 6)
                        record[key + "__std"] = round(std, 6)
                    rows.append(record)
                    tier_info = ""
                    if record.get("slo_rate_tight") != "":
                        tier_info = (f" [tight={record['slo_rate_tight']:.3f}"
                                     f" med={record['slo_rate_medium']:.3f}"
                                     f" loose={record['slo_rate_loose']:.3f}]")
                    print(f"{label:<28} {policy:<5}+{secondary:<3} qps={qps:<4g} "
                          f"slo={record['slo_rate']:.4f} "
                          f"gp_tps={record['goodput_tokens_per_second']:.1f} "
                          f"[ttft={record['ttft_rate']:.3f} tpot={record['tpot_rate']:.3f} "
                          f"e2e={record['e2e_rate']:.3f}]{tier_info}")

    csv_path = out_dir / "sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "sweep.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print("\n按 SLO 汇总（跨 QPS 平均）：")
    for label, *_ in slo_list:
        for policy in policies:
            for secondary in secondaries:
                sub = [r for r in rows if r["slo"] == label and r["policy"] == policy
                       and r["secondary"] == secondary]
                if not sub:
                    continue
                print(f"{label:<28} {policy:<5}+{secondary:<3} "
                      f"slo={statistics.mean(r['slo_rate'] for r in sub):.4f}  "
                      f"gp={statistics.mean(r['goodput_tokens_per_second'] for r in sub):.1f}")
    print(f"\n已保存: {csv_path}")


if __name__ == "__main__":
    main()
