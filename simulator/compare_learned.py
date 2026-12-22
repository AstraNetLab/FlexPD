"""对比 learned_scorer / round_robin / pso_slo 的核心指标，支持多 qps 扫描。

用法（默认 qps=200，与训练主工作点一致）：
    python -m simulator.compare_learned
    python simulator/compare_learned.py --qps 80,100,150,200,250,280

输出三张表：all_slo / token_goodput / 尾延迟与负载均衡，外加跨 qps 的
「相对 round_robin / pso_slo」倍数汇总，用来给出与负载无关的统一评价。

常用可选参数：
    --qps 80,100,150,200,250,280
    --limit 1000
    --policies learned_scorer,pso_slo
    --model-path <权重路径>
    --shuffle-seed 0 --rounds 5   # 每轮用 seed, seed+1 ... 打乱数据集送入顺序并统计均值/标准差
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from simulator.controller.controller_bandwidth_simulation import DEFAULT_DATASET  # type: ignore
    from simulator.controller.slo_config import SLO_TTFT_MS  # type: ignore
    from simulator.controller.joint_controller_instance_simulation import (  # type: ignore
        comparison_metrics, simulate,
    )
else:
    from .controller.controller_bandwidth_simulation import DEFAULT_DATASET
    from .controller.slo_config import SLO_TTFT_MS
    from .controller.joint_controller_instance_simulation import comparison_metrics, simulate

POLICIES = ("learned_scorer", "round_robin", "pso_slo")
# 一级调度（P/D 池选择）候选：模型、轮询、PSO、最小负载、最大算力
PRIMARY_POLICIES = ("learned_scorer", "round_robin", "pso_slo", "least_load", "max_compute")
# 二级调度（池内实例选择）候选：轮询、简化 SLO-aware、原 PSO 的 SLO-aware、最小负载
SECONDARY_POLICIES = ("round_robin", "slo_aware_simple", "slo_aware", "least_load", "slo_order_pso")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "checkpoints" / "latest.pt"


def build_args(
    policy: str,
    limit: int,
    qps: float,
    model_path: Path,
    prefill_policy: str | None = None,
    decode_policy: str | None = None,
    shuffle_seed: int | None = None,
    dataset: Path | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=dataset if dataset is not None else DEFAULT_DATASET,
        limit=limit,
        qps=qps,
        scenario="dynamic",
        time_scale=None,
        # None = 保持数据集原始顺序；给定种子则打乱同一批请求的送入顺序
        shuffle_seed=shuffle_seed,
        slo_ttft_ms=SLO_TTFT_MS,   # 统一在 controller/slo_config.py 中配置
        slo_tpot_ms=20.0,
        slo_e2e_ms=21500.0,
        max_num_batched_tokens=4096,
        distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=20000.0,
        cross_bandwidth_mbps=1000.0,
        compress_factor=1.0,
        policy=policy,
        model_path=model_path,
        # 二级调度覆盖：None 表示沿用一级策略的默认二级策略
        instance_prefill_policy=prefill_policy,
        instance_decode_policy=decode_policy,
    )


def _resolve_model_path(explicit: Path | None) -> Path:
    """显式指定 > 包内 checkpoints/ > 当前工作目录 checkpoints/。"""
    if explicit:
        return Path(explicit)
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH
    cwd_path = Path.cwd() / "checkpoints" / "latest.pt"
    if cwd_path.exists():
        return cwd_path
    return DEFAULT_MODEL_PATH


METRICS = (
    ("all_slo", "all_slo", ".4f", ".4f"),
    ("goodput_tokens_per_second", "token_goodput", ".1f", ".1f"),
    ("total_tokens_per_second", "token_total", ".1f", ".1f"),
    ("ttft_p99_ms", "ttft_p99", ".1f", ".1f"),
    ("decode_instance_util_cv", "dec_util_cv", ".4f", ".4f"),
)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _std(values) -> float:
    """样本标准差；只跑一轮时返回 0。"""
    values = list(values)
    if len(values) < 2:
        return 0.0
    avg = _mean(values)
    return (sum((value - avg) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def run_aggregated(
    args,
    policy: str,
    qps: float,
    model_path: Path,
    seeds,
    prefill_policy: str | None = None,
    decode_policy: str | None = None,
    dataset: Path | None = None,
) -> dict:
    """按给定种子逐轮打乱数据集送入顺序运行，返回均值，并在 key + '__std' 中存标准差。

    seeds 只含一个元素时等价于原来的单次运行（shuffle_seed=None 时为原始顺序）。
    """
    runs = [
        comparison_metrics(
            simulate(
                build_args(
                    policy, args.limit, qps, model_path,
                    prefill_policy=prefill_policy, decode_policy=decode_policy,
                    shuffle_seed=seed, dataset=dataset,
                )
            )
        )
        for seed in seeds
    ]
    metrics = {}
    for key in runs[0]:
        values = [run[key] for run in runs]
        metrics[key] = _mean(values)
        metrics[key + "__std"] = _std(values)
    return metrics


def _print_matrix_table(results: dict, qps: float, primaries, secondaries, rounds: int) -> None:
    std_header = f"{'all_slo_std':>13}" if rounds > 1 else ""
    header = (
        f"{'primary':<15}{'secondary':<18}{'all_slo':>10}{std_header}"
        f"{'token_goodput':>15}{'total_tokens':>14}{'ttft_p99':>11}{'dec_util_cv':>13}"
    )
    print(header)
    print("-" * len(header))
    for primary in primaries:
        for secondary in secondaries:
            m = results[qps][(primary, secondary)]
            std_cell = f"{m['all_slo__std']:>13.4f}" if rounds > 1 else ""
            print(
                f"{primary:<15}{secondary:<18}"
                f"{m['all_slo']:>10.4f}"
                f"{std_cell}"
                f"{m['goodput_tokens_per_second']:>15.1f}"
                f"{m['total_tokens_per_second']:>14.1f}"
                f"{m['ttft_p99_ms']:>11.1f}"
                f"{m['decode_instance_util_cv']:>13.4f}"
            )


def run_matrix(
    args, qps_list, primaries, secondaries, model_path: Path, seeds, rounds: int,
    dataset: Path | None = None, decode_secondary: str = "slo_aware",
) -> None:
    results = {}
    for qps in qps_list:
        results[qps] = {}
        print(f"\n[qps={qps:g}]")
        for primary in primaries:
            for secondary in secondaries:
                print(f"  running {primary} × {secondary} ...")
                results[qps][(primary, secondary)] = run_aggregated(
                    args, primary, qps, model_path, seeds,
                    # 只切二级 prefill 侧；decode 侧固定，保证对比公平
                    prefill_policy=secondary, decode_policy=decode_secondary,
                    dataset=dataset,
                )
        print(f"\n== qps={qps:g} 一级×二级调度组合 ==")
        _print_matrix_table(results, qps, primaries, secondaries, rounds)

    if len(qps_list) <= 1:
        return
    print("\n== 跨 qps 平均 ==")
    header = f"{'primary':<15}{'secondary':<18}{'all_slo':>10}{'token_goodput':>15}"
    print(header)
    print("-" * len(header))
    for primary in primaries:
        for secondary in secondaries:
            rows = [results[qps][(primary, secondary)] for qps in qps_list]
            print(
                f"{primary:<15}{secondary:<18}"
                f"{_mean(row['all_slo'] for row in rows):>10.4f}"
                f"{_mean(row['goodput_tokens_per_second'] for row in rows):>15.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="learned_scorer 与基线策略对比（支持多 qps 扫描）")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument(
        "--qps", type=str, default="200",
        help="单个值或逗号分隔的扫描点，例如 80,100,150,200,250,280",
    )
    parser.add_argument("--policies", type=str, default=",".join(POLICIES))
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument(
        "--matrix", action="store_true",
        help="运行一级调度×二级调度组合矩阵（默认 5 个一级 × 4 个二级）",
    )
    parser.add_argument("--primary", type=str, default=",".join(PRIMARY_POLICIES))
    parser.add_argument("--secondary", type=str, default=",".join(SECONDARY_POLICIES))
    parser.add_argument(
        "--decode-secondary", type=str, default="slo_aware",
        help="decode 侧二级策略固定值（只切 prefill 侧，保证对比公平）",
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="覆盖数据集 CSV；默认用 controller 里的 DEFAULT_DATASET（Azure trace）",
    )
    parser.add_argument(
        "--shuffle-seed", type=int, default=None,
        help="给定种子则打乱数据集送入顺序（同一批 limit 条请求，只改到达先后）；不填保持原始顺序",
    )
    parser.add_argument(
        "--rounds", type=int, default=1,
        help="打乱轮数：依次使用 seed, seed+1, ... ；>1 时输出各指标的均值±标准差",
    )
    args = parser.parse_args()

    if args.rounds < 1:
        parser.error("--rounds 必须 >= 1")
    if args.shuffle_seed is None and args.rounds > 1:
        parser.error("--rounds > 1 需要同时给出 --shuffle-seed")
    # 每轮一个种子；不启用打乱时只有一轮且保持原始顺序
    seeds = (
        [args.shuffle_seed + offset for offset in range(args.rounds)]
        if args.shuffle_seed is not None
        else [None]
    )
    rounds = len(seeds)

    qps_list = [float(item) for item in str(args.qps).split(",") if item.strip()]
    model_path = _resolve_model_path(args.model_path)

    if args.matrix:
        primaries = [item.strip() for item in args.primary.split(",") if item.strip()]
        secondaries = [item.strip() for item in args.secondary.split(",") if item.strip()]
        if "learned_scorer" in primaries and not model_path.exists():
            print(f"缺少模型文件: {model_path}\n请先运行 python -m simulator.controller.train_pairwise --mode train")
            sys.exit(1)
        print(f"model   : {model_path.resolve()}")
        print(f"workload: limit={args.limit} slo_ttft={SLO_TTFT_MS:.0f}ms slo_tpot=20ms")
        print(f"matrix  : {len(primaries)} primary × {len(secondaries)} secondary, qps={qps_list}")
        print(f"dataset : {(args.dataset or DEFAULT_DATASET)}")
        print(f"decode  : 固定 {args.decode_secondary}")
        print(f"order   : seeds={seeds}" + ("（原始顺序）" if args.shuffle_seed is None else "（已打乱）"))
        run_matrix(
            args, qps_list, primaries, secondaries, model_path, seeds, rounds,
            dataset=args.dataset, decode_secondary=args.decode_secondary,
        )
        return

    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    if "learned_scorer" in policies and not model_path.exists():
        print(f"缺少模型文件: {model_path}\n请先运行 python -m simulator.controller.train_pairwise --mode train")
        sys.exit(1)

    print(f"model   : {model_path.resolve()}")
    print(f"workload: limit={args.limit} slo_ttft=3000ms slo_tpot=20ms")
    print(f"qps     : {qps_list}")
    print(f"order   : seeds={seeds}" + ("（原始顺序）" if args.shuffle_seed is None else "（已打乱）") + "\n")

    results = {}
    for qps in qps_list:
        results[qps] = {}
        for policy in policies:
            print(f"[qps={qps:g}] running {policy} ...")
            results[qps][policy] = run_aggregated(args, policy, qps, model_path, seeds)

    col_width = 16 if rounds == 1 else 26
    for key, title, numfmt, stdfmt in METRICS:
        header = f"{'qps':>6}" + "".join(f"{policy[:15]:>{col_width}}" for policy in policies)
        print(f"\n== {title} ==")
        print(header)
        print("-" * len(header))
        for qps in qps_list:
            line = f"{qps:>6.0f}"
            for policy in policies:
                metrics = results[qps][policy]
                cell = format(metrics[key], numfmt)
                if rounds > 1:
                    cell += " ±" + format(metrics[key + "__std"], stdfmt)
                line += f"{cell:>{col_width}}"
            print(line)

    print("\n== 跨 qps 汇总 ==")
    for policy in policies:
        print(f"  {policy:<15} 平均 all_slo={_mean(results[q][policy]['all_slo'] for q in qps_list):.4f}  "
              f"平均 token_goodput={_mean(results[q][policy]['goodput_tokens_per_second'] for q in qps_list):.1f} tok/s")

    if "learned_scorer" not in policies:
        return
    for baseline in ("round_robin", "pso_slo"):
        if baseline not in policies:
            continue
        slo_ratios = [_ratio(results[q]["learned_scorer"]["all_slo"], results[q][baseline]["all_slo"]) for q in qps_list]
        tok_ratios = [
            _ratio(results[q]["learned_scorer"]["goodput_tokens_per_second"],
                   results[q][baseline]["goodput_tokens_per_second"])
            for q in qps_list
        ]
        worst = min(range(len(slo_ratios)), key=lambda i: slo_ratios[i])
        best = max(range(len(slo_ratios)), key=lambda i: slo_ratios[i])
        print(f"\n  learned / {baseline}")
        print(f"    all_slo       均值 {_mean(slo_ratios):.2f}x  最好 {slo_ratios[best]:.2f}x @qps={qps_list[best]:.0f}"
              f"  最差 {slo_ratios[worst]:.2f}x @qps={qps_list[worst]:.0f}")
        print(f"    token_goodput 均值 {_mean(tok_ratios):.2f}x  最差 {min(tok_ratios):.2f}x")


if __name__ == "__main__":
    main()
