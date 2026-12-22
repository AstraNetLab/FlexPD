"""一键训练：PSO 教师监督预训练 + DDQN 强化学习微调。

流程：
  1) 用 PSO 教师动作采集监督样本，训练 PairwiseScorer，产出 checkpoints_pso/latest.pt；
  2) 以该权重初始化 DDQN，在 QPS 10~70 上做时序强化学习微调；
  3) Prefill / Decode 二级调度统一使用 ``slo_balance``。

用法（从仓库根目录）：

    python -m simulator_v5.rl.training.train_pipeline
    python -m simulator_v5.rl.training.train_pipeline --episodes 420 --device cuda
    python -m simulator_v5.rl.training.train_pipeline --skip-pretrain   # 复用已有 PSO 权重
    python -m simulator_v5.rl.training.train_pipeline --dry-run         # 只打印解析后的配置

注意：请使用 ``-m simulator_v5.rl.training.train_pipeline``，不要直接跑脚本。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_repo_root() -> None:
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)


def _preload_stdlib_profile() -> None:
    """避免项目根目录的本地 ``profile`` 包遮蔽标准库 ``profile``。

    ``torch.optim`` 会经 ``torch._dynamo -> cProfile -> profile`` 导入标准库
    ``profile``；如果本地 ``profile`` 包先命中，会因为缺少 ``run`` 属性而报错。
    """
    import importlib.util
    import os
    import sys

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


def _parse_float_list(value: str) -> list:
    return [float(item) for item in value.split(",") if item.strip()]


def _parse_str_list(value: str) -> list:
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_mixed_dataset(alias_a: str, alias_b: str, rows_each: int, out_path: Path, resolver) -> Path:
    """把两个数据集各取前 ``rows_each`` 条有效样本，合并成一份标准 CSV。

    输出表头统一为 ``Timestamp, Request tokens, Response tokens``，
    与 ``read_workload_rows`` 的 BurstGPT 口径一致；到达时刻在 qps 模式下
    由请求序号决定，因此这里的 Timestamp 仅用于保持行序。
    """
    import csv

    from simulator_v5.dataset.readers import read_workload_rows

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sources = [Path(resolver(alias_a)), Path(resolver(alias_b))]
    index = 0
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Timestamp", "Request tokens", "Response tokens"])
        for source in sources:
            count = 0
            for _timestamp, prompt_tokens, response_tokens in read_workload_rows(source):
                index += 1
                writer.writerow([index, prompt_tokens, response_tokens])
                count += 1
                if count >= rows_each:
                    break
    return out_path


def _plot_pso_curves(log_path: Path, out_path: Path) -> None:
    """PSO 监督训练曲线；缺少 matplotlib 时静默跳过。"""
    try:
        import csv

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    if not log_path.is_file():
        return
    epochs, train_loss, val_loss, val_top1 = [], [], [], []
    with log_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_top1.append(float(row["val_top1"]))
    if not epochs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_title("PSO supervised loss")
    axes[0].legend()
    axes[1].plot(epochs, val_top1, label="val_top1")
    axes[1].set_xlabel("epoch")
    axes[1].set_title("PSO val_top1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PSO 监督预训练 + DDQN 微调（一条命令）")
    # ---- DDQN ----
    parser.add_argument("--episodes", type=int, default=420, help="DDQN 训练 episode 数")
    parser.add_argument("--device", default=None, help="cuda / cpu；缺省沿用脚本默认")
    parser.add_argument("--limit", type=int, default=None, help="仿真规模参数")
    parser.add_argument("--dataset", default=None, help="DDQN 训练数据集")
    parser.add_argument("--eval-dataset", default=None, help="DDQN 评估数据集")
    parser.add_argument("--dataset-modes", default=None,
                        help="逗号分隔数据集模式：burstgpt / azure / mixed"
                             "（Azure+BurstGPT 各取前 1000 条，合成 2000 条）/ CSV 路径；"
                             "给定后依次各训一遍 DDQN")
    parser.add_argument("--qps", default="10,20,30,40,50,60,70",
                        help="DDQN 训练 QPS 轮转列表，逗号分隔")
    parser.add_argument("--eval-main-qps", type=float, default=40.0)
    parser.add_argument("--eval-low-qps", type=float, default=10.0)
    parser.add_argument("--eps-decay-episodes", type=int, default=None,
                        help="epsilon 衰减 episode 数；缺省为 episodes 的 2/3")
    parser.add_argument("--eval-every", type=int, default=None, help="每 N 个 episode 评估一次")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="每 N 个 episode 保存一次快照（0=关闭）")
    parser.add_argument("--reward-mode", choices=["legacy", "goodput"], default=None,
                        help="DDQN 奖励函数；缺省沿用 CONFIG 中的 legacy")
    parser.add_argument("--reward-modes", default=None,
                        help="逗号分隔的奖励函数列表（如 legacy,goodput），依次各训一遍 DDQN；"
                             "优先级高于 --reward-mode")
    # ---- 二级调度 ----
    parser.add_argument("--secondary", default="slo_balance",
                        help="二级调度策略（Prefill / Decode 共用）")
    # ---- PSO 预训练 ----
    parser.add_argument("--skip-pretrain", action="store_true",
                        help="跳过 PSO 预训练，复用已有权重")
    parser.add_argument("--pso-checkpoint", default=None, help="指定已有 PSO 权重路径")
    parser.add_argument("--pso-datasets", default=None, help="PSO 采集数据集，逗号分隔")
    parser.add_argument("--pso-qps", default="10,20,30,40,50,60,70",
                        help="PSO 采集 QPS 列表，逗号分隔")
    parser.add_argument("--pso-train-episodes", type=int, default=None)
    parser.add_argument("--pso-val-episodes", type=int, default=None)
    parser.add_argument("--pso-epochs", type=int, default=None)
    parser.add_argument("--pso-output-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None,
                        help="DDQN 输出目录（权重 / 日志 / 曲线）")
    parser.add_argument("--dry-run", action="store_true", help="只打印配置，不实际训练")
    return parser


def main() -> None:
    _ensure_repo_root()
    # 必须在导入 torch 相关模块之前执行，避免本地 profile 包遮蔽标准库
    _preload_stdlib_profile()
    from simulator_v5.rl.training import train_ddqn as ddqn_mod
    from simulator_v5.rl.training import train_pso_supervised as pso_mod

    args = _build_parser().parse_args()
    qps_list = _parse_float_list(args.qps)

    # ---------- PSO 预训练配置 ----------
    pso_cfg = dict(pso_mod.CONFIG)
    pso_cfg["qps"] = _parse_float_list(args.pso_qps)
    pso_cfg["instance_prefill_policy"] = args.secondary
    pso_cfg["instance_decode_policy"] = args.secondary
    if args.device:
        pso_cfg["device"] = args.device
    if args.limit:
        pso_cfg["limit"] = args.limit
    if args.pso_datasets:
        pso_cfg["datasets"] = _parse_str_list(args.pso_datasets)
    if args.pso_train_episodes is not None:
        pso_cfg["train_episodes"] = args.pso_train_episodes
    if args.pso_val_episodes is not None:
        pso_cfg["val_episodes"] = args.pso_val_episodes
    if args.pso_epochs is not None:
        pso_cfg["epochs"] = args.pso_epochs
    if args.pso_output_dir:
        pso_cfg["output_dir"] = args.pso_output_dir

    pso_ckpt = (
        Path(args.pso_checkpoint)
        if args.pso_checkpoint
        else Path(pso_cfg["output_dir"]) / "latest.pt"
    )

    # ---------- DDQN 微调配置 ----------
    ddqn_cfg = dict(ddqn_mod.CONFIG)
    ddqn_cfg.update({
        "episodes": args.episodes,
        "train_qps": qps_list,
        "eval_qps": {"main": args.eval_main_qps, "low": args.eval_low_qps},
        "instance_prefill_policy": args.secondary,
        "instance_decode_policy": args.secondary,
    })
    if args.device:
        ddqn_cfg["device"] = args.device
    if args.limit:
        ddqn_cfg["limit"] = args.limit
    if args.dataset:
        ddqn_cfg["dataset"] = ddqn_mod.resolve_dataset(args.dataset)
    if args.eval_dataset:
        ddqn_cfg["eval_dataset"] = ddqn_mod.resolve_dataset(args.eval_dataset)
    if args.checkpoint_dir:
        ddqn_cfg["checkpoint_dir"] = args.checkpoint_dir
        ddqn_cfg["log_csv"] = str(Path(args.checkpoint_dir) / "train_log.csv")
    if args.eps_decay_episodes is not None:
        ddqn_cfg["eps_decay_episodes"] = args.eps_decay_episodes
    else:
        ddqn_cfg["eps_decay_episodes"] = max(1, int(args.episodes * 0.66))
    if args.eval_every is not None:
        ddqn_cfg["eval_every"] = args.eval_every
    if args.checkpoint_every is not None:
        ddqn_cfg["checkpoint_every"] = args.checkpoint_every
    if args.reward_mode:
        ddqn_cfg["reward_mode"] = args.reward_mode

    # ---------- 数据集模式 ----------
    if args.dataset_modes:
        dataset_specs = []
        for mode in _parse_str_list(args.dataset_modes):
            spec_cfg = dict(ddqn_cfg)
            if mode == "mixed":
                mixed_path = _build_mixed_dataset(
                    "azure", "burstgpt", 1000,
                    Path("simulator_v5/dataset/data/mixed_azure_burstgpt_1000.csv"),
                    ddqn_mod.resolve_dataset,
                )
                spec_cfg["dataset"] = str(mixed_path)
                spec_cfg["eval_dataset"] = str(mixed_path)
                spec_cfg["dataset_pool_limit"] = 2000
                if spec_cfg.get("shuffle_seed") is None:
                    spec_cfg["shuffle_seed"] = 42
            else:
                resolved = ddqn_mod.resolve_dataset(mode)
                spec_cfg["dataset"] = resolved
                spec_cfg["eval_dataset"] = resolved
            if args.eval_dataset:
                spec_cfg["eval_dataset"] = ddqn_mod.resolve_dataset(args.eval_dataset)
            dataset_specs.append((mode, spec_cfg))
    else:
        dataset_specs = [(None, ddqn_cfg)]

    # ---------- 奖励函数模式 ----------
    if args.reward_modes:
        reward_modes = _parse_str_list(args.reward_modes)
        unknown = [rm for rm in reward_modes if rm not in ("legacy", "goodput")]
        if unknown:
            raise SystemExit(f"未知奖励函数: {unknown}（可选 legacy / goodput）")
    else:
        reward_modes = [ddqn_cfg.get("reward_mode", "legacy")]

    # ---------- 组合数据集 × 奖励函数 ----------
    base_dir = Path(ddqn_cfg["checkpoint_dir"])
    runs = []
    for mode, spec_cfg in dataset_specs:
        for rm in reward_modes:
            run_cfg = dict(spec_cfg)
            run_cfg["reward_mode"] = rm
            if mode is not None:
                run_dir = base_dir / mode / rm
            elif len(reward_modes) > 1:
                run_dir = base_dir / rm
            else:
                run_dir = base_dir
            run_cfg["checkpoint_dir"] = str(run_dir)
            run_cfg["log_csv"] = str(run_dir / "train_log.csv")
            label = f"{mode}/{rm}" if mode is not None else rm
            runs.append((label, run_cfg))

    print("=== 训练流水线配置 ===")
    print(f"二级调度: {args.secondary}（Prefill / Decode 共用）")
    print(
        f"PSO 预训练: datasets={pso_cfg['datasets']} qps={pso_cfg['qps']} "
        f"train_episodes={pso_cfg['train_episodes']} val_episodes={pso_cfg['val_episodes']} "
        f"epochs={pso_cfg['epochs']} device={pso_cfg['device']} -> {pso_ckpt}"
    )
    print(
        f"DDQN 微调: episodes={ddqn_cfg['episodes']} train_qps={ddqn_cfg['train_qps']} "
        f"eval_qps={ddqn_cfg['eval_qps']} device={ddqn_cfg['device']}"
    )
    print(f"数据集模式: {[mode for mode, _ in dataset_specs]}")
    print(f"奖励函数: {reward_modes}")
    for label, run_cfg in runs:
        print(f"  - {label} -> {Path(run_cfg['checkpoint_dir']) / 'latest.pt'}")
    if args.dry_run:
        print("dry-run：仅打印配置，不执行训练。")
        return

    # ---------- 阶段 1：PSO 监督预训练 ----------
    if not args.skip_pretrain:
        print("\n[1/2] PSO 教师监督预训练 ...")
        samples = pso_mod.collect_samples(pso_cfg)
        out_dir = Path(pso_cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        pso_mod.save_samples(samples, out_dir / "samples.npz")
        model, _history = pso_mod.train_supervised(samples, pso_cfg)
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        print(f"PSO 预训练完成: {pso_ckpt}")
        _plot_pso_curves(
            Path(pso_cfg["output_dir"]) / "train_log.csv",
            Path(pso_cfg["output_dir"]) / "training_curves.png",
        )
    else:
        print(f"\n[1/2] 跳过 PSO 预训练，复用 {pso_ckpt}")

    if not pso_ckpt.is_file():
        raise FileNotFoundError(f"PSO 权重不存在: {pso_ckpt}")

    # ---------- 阶段 2：DDQN 微调（支持奖励函数扫描）----------
    for index, (label, run_cfg) in enumerate(runs, start=1):
        print(f"\n[2/2] DDQN 强化学习微调 {index}/{len(runs)} ({label}) ...")
        run_cfg["init_model"] = str(pso_ckpt)
        ddqn_mod.train(run_cfg)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    print("\n流水线完成：")
    print(f"  PSO 权重: {pso_ckpt}")
    for label, run_cfg in runs:
        print(f"  DDQN[{label}] 权重: {Path(run_cfg['checkpoint_dir']) / 'latest.pt'}")
        print(f"  DDQN[{label}] 日志: {run_cfg['log_csv']}")


if __name__ == "__main__":
    main()
