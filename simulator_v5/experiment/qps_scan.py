"""低 QPS（1~10）扫描实验：DDQN 一级调度 + RR 二级 vs 两种全实例基线。

对比对象
--------
1. ddqn_rr        : 一级 learned_scorer（checkpoints_ddqn 权重）+ 二级 round_robin
2. global_pair_rr : 不分一二级，6 个 P 实例 x 6 个 D 实例共 36 组固定顺序轮询
3. distserve      : 不分一二级，P 侧全实例 JSQ、D 侧全实例最低在途负载

口径
----
- 数据集：AzureLLMInferenceTrace_conv_hot_1hour.csv 前 1000 条（dataset_pool_limit=limit）
- 每个 QPS 跑 rounds 轮，每轮用不同 shuffle seed 打乱同一批 1000 条请求的到达顺序
- SLO：TTFT 6000ms / TPOT 20ms / E2E 25000ms，但统计时**忽略 E2E**
  （达标 = ttft_met and tpot_met；goodput 只累加这部分请求的输入+输出 token）

用法（仓库根目录）：
    python -m simulator_v5.experiment.qps_scan
    python -m simulator_v5.experiment.qps_scan --qps 1,2,3 --rounds 2 --limit 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_ROOT = Path(__file__).resolve().parents[1]
DATASET = MODEL_ROOT / "dataset" / "data" / "AzureLLMInferenceTrace_conv_hot_1hour.csv"
DEFAULT_MODEL = MODEL_ROOT / "checkpoints_ddqn" / "latest.pt"
RESULT_ROOT = MODEL_ROOT / "result"

# SLO：E2E 只记录不参与达标判定
SLO_TTFT_MS = 6000.0
SLO_TPOT_MS = 20.0
# 每个池的实例数（默认 2；拓扑实验可调大）
INSTANCES_PER_POOL = 2
SLO_E2E_MS = 25000.0


def _preload_stdlib_profile() -> None:
    """避免仓库根目录的本地 profile 包遮蔽标准库 profile（torch 依赖）。"""
    import importlib.util

    current = sys.modules.get("profile")
    if current is not None and hasattr(current, "run"):
        return
    stdlib_path = os.path.join(os.path.dirname(os.__file__), "profile.py")
    if not os.path.isfile(stdlib_path):
        return
    spec = importlib.util.spec_from_file_location("profile", stdlib_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["profile"] = module
    spec.loader.exec_module(module)


def build_args(qps: float, limit: int, shuffle_seed: int | None, policy: str, model_path: Path,
               secondary=None, per_request_slo: str | None = None) -> SimpleNamespace:
    # secondary 为 (prefill, decode) 二元组；None 表示沿用该一级策略的默认二级策略
    p_secondary, d_secondary = secondary if secondary else (None, None)
    return SimpleNamespace(
        dataset=DATASET,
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
        # 机器级网卡共享（默认关闭，保持旧的“每对池子独立链路”口径）
        enable_nic_sharing=False,
        nic_bandwidth_mbps=1000.0,
        nic_efficiency=1.0,
        nic_queue="ps",
        policy=policy,
        model_path=str(model_path),
        # 二级调度：与实机网关组合策略一致（如 slo_balance = prefill slo_balance + decode slo_aware）
        instance_prefill_policy=(
            p_secondary or ("round_robin" if policy == "learned_scorer" else None)
        ),
        instance_decode_policy=(
            d_secondary or ("round_robin" if policy == "learned_scorer" else None)
        ),
        # 固定取数据集前 limit 条，再按 seed 打乱到达顺序
        dataset_pool_limit=limit,
        shuffle_seed=shuffle_seed,
        instances_per_pool=INSTANCES_PER_POOL,
        pool_dropout_prob=0.0,
        pool_expand_prob=0.0,
        min_pools_per_side=2,
        # None=全局统一 SLO；"tier"=QoServe 风格的逐请求 SLO 分档
        per_request_slo=per_request_slo,
    )


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[idx])


def compute_metrics(result: dict) -> dict:
    """从逐请求记录重算忽略 E2E 的指标。"""
    records = result["request_records"]
    arrivals = [float(r["arrival_ms"]) for r in records]
    dones = [float(r["decode_done_ms"]) for r in records]
    duration_s = max(1e-9, (max(dones) - min(arrivals)) / 1000.0)

    # 忽略 E2E：只看 TTFT 与 TPOT
    met = [r for r in records if r["ttft_met"] and r["tpot_met"]]
    # 全 SLO：TTFT + TPOT + E2E 同时达标
    met_all = [r for r in records if r["ttft_met"] and r["tpot_met"] and r["e2e_met"]]
    goodput_tokens = sum(int(r["prompt_tokens"]) + int(r["response_tokens"]) for r in met)
    all_tokens = sum(int(r["prompt_tokens"]) + int(r["response_tokens"]) for r in records)
    ttft_values = [float(r["ttft_ms"]) for r in records]

    # 机内 PD 比例：P 池与 D 池落在同一台机器（如都选 169 / 都选 170）
    from ..env.network import is_local_pair

    pair_counts = result.get("pair_counts", {})
    total_pairs = sum(pair_counts.values())
    local_pairs = 0
    for key, count in pair_counts.items():
        p_name, d_name = key.split("->")
        if is_local_pair(p_name, d_name):
            local_pairs += count

    return {
        "requests": len(records),
        "duration_s": duration_s,
        "slo_rate_no_e2e": len(met) / max(1, len(records)),
        "all_slo_rate": len(met_all) / max(1, len(records)),
        "goodput_tokens": float(goodput_tokens),
        "goodput_tokens_per_second": goodput_tokens / duration_s,
        "goodput_requests_per_second": len(met) / duration_s,
        "total_tokens": float(all_tokens),
        "ttft_avg_ms": sum(ttft_values) / max(1, len(ttft_values)),
        "ttft_p99_ms": _percentile(ttft_values, 0.99),
        "local_pair_ratio": local_pairs / max(1, total_pairs),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    avg = _mean(values)
    return (sum((v - avg) ** 2 for v in values) / (len(values) - 1)) ** 0.5


POLICY_SPECS = (
    # (展示名, 一级策略, 二级策略 (prefill, decode))；None 表示沿用默认
    # 与实机 common/bundles.py 对齐：
    #   round_robin  = prefill round_robin + decode round_robin
    #   slo_balance  = prefill slo_balance + decode slo_aware_decode(=slo_aware)
    ("ddqn_rr", "learned_scorer", ("round_robin", "round_robin")),
    ("ddqn_slo_balance", "learned_scorer", ("slo_balance", "slo_aware")),
    # 一级换成 PSO：select_pair_pso 按容量/负载/链路评分选 (P 池, D 池)
    ("pso_rr", "pso_slo", ("round_robin", "round_robin")),
    ("pso_slo_balance", "pso_slo", ("slo_balance", "slo_aware")),
    # prefill 侧方案对比：原 slo_aware / 新的 decode 风格 margin 评估
    ("ddqn_prefill_rr", "learned_scorer", ("round_robin", "slo_aware")),
    ("ddqn_prefill_slo_aware", "learned_scorer", ("slo_aware", "slo_aware")),
    ("ddqn_prefill_margin", "learned_scorer", ("slo_margin", "slo_aware")),
    ("pso_prefill_rr", "pso_slo", ("round_robin", "slo_aware")),
    ("pso_prefill_margin", "pso_slo", ("slo_margin", "slo_aware")),
    # 多实例拓扑下的二级策略矩阵（一级固定 PSO；decode 侧变、prefill 固定 RR）
    ("p_rr_d_rr", "pso_slo", ("round_robin", "round_robin")),
    ("p_rr_d_least_load", "pso_slo", ("round_robin", "least_load")),
    ("p_rr_d_slo_aware", "pso_slo", ("round_robin", "slo_aware")),
    ("p_rr_d_slo_aware_safe", "pso_slo", ("round_robin", "slo_aware_least_load_safe")),
    ("p_rr_d_slo_balance", "pso_slo", ("round_robin", "slo_balance")),
    # prefill 侧变、decode 固定 RR
    ("p_least_load_d_rr", "pso_slo", ("least_load", "round_robin")),
    ("p_slo_aware_d_rr", "pso_slo", ("slo_aware", "round_robin")),
    ("p_slo_aware_simple_d_rr", "pso_slo", ("slo_aware_simple", "round_robin")),
    ("p_slo_balance_d_rr", "pso_slo", ("slo_balance", "round_robin")),
    ("p_slo_margin_d_rr", "pso_slo", ("slo_margin", "round_robin")),
    ("p_slo_least_load_d_rr", "pso_slo", ("slo_least_load", "round_robin")),
    ("p_slo_least_load_d_slo_balance", "pso_slo", ("slo_least_load", "slo_balance")),
    ("p_slo_balance_d_slo_balance", "pso_slo", ("slo_balance", "slo_balance")),
    ("p_least_load_d_slo_aware", "pso_slo", ("least_load", "slo_aware")),
    ("p_least_load_d_slo_balance", "pso_slo", ("least_load", "slo_balance")),
    # DDQN 复核
    ("ddqn_rr_rr", "learned_scorer", ("round_robin", "round_robin")),
    ("ddqn_p_slo_balance_d_rr", "learned_scorer", ("slo_balance", "round_robin")),
    ("ddqn_p_slo_margin_d_rr", "learned_scorer", ("slo_margin", "round_robin")),
    ("ddqn_p_least_load_d_rr", "learned_scorer", ("least_load", "round_robin")),
    ("ddqn_p_slo_least_load_d_rr", "learned_scorer", ("slo_least_load", "round_robin")),
    ("ddqn_p_slo_least_load_d_slo_balance", "learned_scorer", ("slo_least_load", "slo_balance")),
    ("ddqn_p_slo_balance_d_slo_balance", "learned_scorer", ("slo_balance", "slo_balance")),
    ("ddqn_p_least_load_d_slo_balance", "learned_scorer", ("least_load", "slo_balance")),
    ("ddqn_rr_d_slo_balance", "learned_scorer", ("round_robin", "slo_balance")),
    ("global_pair_rr", "global_pair_round_robin", (None, None)),
    ("distserve", "distserve", (None, None)),
    ("round_robin", "round_robin", (None, None)),
    # 一级 RR + 二级 SLO Balance（与 ddqn_slo_balance 的二级配置一致）
    ("rr_slo_balance", "round_robin", ("slo_balance", "slo_aware")),
    # 全选机内 PD 的对照基线：只允许 P 池与 D 池同机
    ("local_rr", "local_pd", ("round_robin", "round_robin")),
    ("local_slo_balance", "local_pd", ("slo_balance", "slo_aware")),
)

AGG_KEYS = ("slo_rate_no_e2e", "all_slo_rate", "goodput_tokens", "goodput_tokens_per_second",
            "goodput_requests_per_second", "ttft_avg_ms", "ttft_p99_ms", "local_pair_ratio")


def main() -> None:
    global SLO_TTFT_MS, SLO_TPOT_MS, INSTANCES_PER_POOL
    parser = argparse.ArgumentParser(description="低 QPS 扫描：DDQN+RR vs 全实例轮询 vs DistServe")
    parser.add_argument("--qps", type=str, default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--policies", type=str, default="ddqn_rr,global_pair_rr,distserve")
    parser.add_argument("--dataset", type=str, default=None, help="数据集路径（默认 trace）")
    parser.add_argument("--enable-nic-sharing", action="store_true", help="开启机器级网卡共享")
    parser.add_argument("--nic-bandwidth", type=float, default=1000.0, help="网卡有效带宽 Mbps")
    parser.add_argument("--local-bandwidth", type=float, default=20000.0,
                        help="同机 PCIe 有效带宽 Mbps（KV 同机传输）")
    parser.add_argument("--nic-queue", choices=["ps", "fifo", "stream"], default="ps",
                        help="网卡排队策略：ps=公平共享，fifo=每机先到先服务，stream=每实例独立流")
    parser.add_argument("--slo-tpot", type=float, default=SLO_TPOT_MS, help="TPOT SLO (ms)")
    parser.add_argument("--slo-ttft", type=float, default=SLO_TTFT_MS, help="TTFT SLO (ms)")
    parser.add_argument("--instances-per-pool", type=int, default=INSTANCES_PER_POOL,
                        help="每个 P/D 池的实例数（默认 2）")
    parser.add_argument("--per-request-slo", choices=["none", "tier"], default="none",
                        help="逐请求 SLO：none=全局统一；tier=按请求 id 分 tight/medium/loose 三档")
    args = parser.parse_args()
    SLO_TTFT_MS = args.slo_ttft
    SLO_TPOT_MS = args.slo_tpot
    INSTANCES_PER_POOL = args.instances_per_pool

    _preload_stdlib_profile()
    from simulator_v5.controller.joint_controller_instance_simulation import simulate

    if not args.model_path.exists():
        raise SystemExit(f"缺少 DDQN 权重: {args.model_path}")

    qps_list = [float(item) for item in args.qps.split(",") if item.strip()]
    selected = [item.strip() for item in args.policies.split(",") if item.strip()]
    specs = [spec for spec in POLICY_SPECS if spec[0] in selected]
    dataset_path = Path(args.dataset) if args.dataset else DATASET

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (RESULT_ROOT / f"qps_scan_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.jsonl"

    print("=" * 96)
    print("实验配置")
    print(f"  dataset : {dataset_path}")
    print(f"  limit   : 前 {args.limit} 条，固定请求集合，每轮按 seed 打乱到达顺序")
    print(f"  rounds  : 每个 QPS {args.rounds} 轮")
    print(f"  qps     : {qps_list}")
    print(f"  slo     : ttft={SLO_TTFT_MS:.0f}ms tpot={SLO_TPOT_MS:.0f}ms "
          f"e2e={SLO_E2E_MS:.0f}ms（统计时忽略 E2E）")
    print(f"  model   : {args.model_path}")
    print(f"  net     : local(PCIe)={args.local_bandwidth:.0f}Mbps  "
          f"nic={args.nic_bandwidth:.0f}Mbps  queue={args.nic_queue}  "
          f"sharing={'on' if args.enable_nic_sharing else 'off'}")
    print(f"  output  : {out_dir}")
    print("=" * 96)

    summary: dict = {}
    with raw_path.open("w", encoding="utf-8") as raw_handle:
        for qps in qps_list:
            summary[str(qps)] = {}
            for name, policy, secondary in specs:
                round_metrics = []
                for round_idx in range(args.rounds):
                    t0 = time.time()
                    run_args = build_args(
                        qps, args.limit, round_idx, policy, args.model_path, secondary,
                        per_request_slo=None if args.per_request_slo == "none" else args.per_request_slo,
                    )
                    if args.dataset:
                        run_args.dataset = args.dataset
                    run_args.enable_nic_sharing = args.enable_nic_sharing
                    run_args.nic_bandwidth_mbps = args.nic_bandwidth
                    run_args.local_bandwidth_mbps = args.local_bandwidth
                    run_args.nic_queue = args.nic_queue
                    result = simulate(run_args)
                    metrics = compute_metrics(result)
                    elapsed = time.time() - t0
                    round_metrics.append(metrics)
                    raw_handle.write(json.dumps({
                        "qps": qps, "policy": name, "round": round_idx,
                        "shuffle_seed": round_idx, "elapsed_s": elapsed,
                        **metrics,
                    }, ensure_ascii=False) + "\n")
                    raw_handle.flush()
                    print(
                        f"[qps={qps:g}] {name:<15} round {round_idx + 1}/{args.rounds} "
                        f"slo={metrics['slo_rate_no_e2e']:.4f} "
                        f"gp_tps={metrics['goodput_tokens_per_second']:.1f} "
                        f"gp_tokens={metrics['goodput_tokens']:.0f} "
                        f"local={metrics['local_pair_ratio']:.3f} "
                        f"({elapsed:.1f}s)"
                    )
                aggregated = {}
                for key in AGG_KEYS:
                    values = [m[key] for m in round_metrics]
                    aggregated[key] = _mean(values)
                    aggregated[key + "__std"] = _std(values)
                summary[str(qps)][name] = aggregated

    # ---- 汇总表 ----
    print("\n" + "=" * 110)
    print("汇总（10 轮均值；SLO 只算 TTFT+TPOT，忽略 E2E）")
    header = (
        f"{'qps':>4}{'policy':>18}{'slo_rate':>12}{'goodput_tok/s':>16}"
        f"{'达标token总数':>16}{'goodput_req/s':>16}{'ttft_avg':>12}{'ttft_p99':>12}"
        f"{'机内PD%':>10}"
    )
    print(header)
    print("-" * len(header))
    for qps in qps_list:
        for name, _policy, _secondary in specs:
            m = summary[str(qps)][name]
            print(
                f"{qps:>4.0f}{name:>18}"
                f"{m['slo_rate_no_e2e']:>12.4f}"
                f"{m['goodput_tokens_per_second']:>16.1f}"
                f"{m['goodput_tokens']:>16.0f}"
                f"{m['goodput_requests_per_second']:>16.3f}"
                f"{m['ttft_avg_ms']:>12.1f}"
                f"{m['ttft_p99_ms']:>12.1f}"
                f"{m['local_pair_ratio'] * 100.0:>10.1f}"
            )
        print("-" * len(header))

    print("\n跨 QPS 平均：")
    for name, _policy, _secondary in specs:
        rows = [summary[str(qps)][name] for qps in qps_list]
        print(
            f"  {name:<16} slo_rate={_mean([r['slo_rate_no_e2e'] for r in rows]):.4f}  "
            f"goodput_tok/s={_mean([r['goodput_tokens_per_second'] for r in rows]):.1f}  "
            f"达标token总数={_mean([r['goodput_tokens'] for r in rows]):.0f}  "
            f"机内PD={_mean([r['local_pair_ratio'] for r in rows]) * 100.0:.1f}%"
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["qps", "policy", *AGG_KEYS, *[k + "__std" for k in AGG_KEYS]])
        for qps in qps_list:
            for name, _policy, _secondary in specs:
                m = summary[str(qps)][name]
                writer.writerow([
                    qps, name,
                    *[m[k] for k in AGG_KEYS],
                    *[m[k + "__std"] for k in AGG_KEYS],
                ])

    print(f"\n已保存: {summary_path}")
    print(f"已保存: {csv_path}")
    print(f"逐轮原始记录: {raw_path}")


if __name__ == "__main__":
    main()
