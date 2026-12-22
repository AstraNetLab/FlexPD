"""训练曲线绘制 + 三端模型对比评估。

三端：cf_best / pso_model / pso_teacher(规则)
数据：独立仿真请求池，不使用训练数据

用法：
    python .\\simulator\\controller\\analyze_training.py `
        --cf-ckpt .\\simulator\\checkpoints_cf\\best.pt `
        --pso-ckpt .\\simulator\\checkpoints_pso\\latest.pt `
        --log .\\simulator\\checkpoints_cf\\train_log_cf.csv `
        --qps 100,200,280 --episodes 5 --limit 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def _import_torch():
    import torch
    return torch


# ============================================================================
# 三端模型加载
# ============================================================================

def load_models(cf_path: Path, pso_path: Path, device: str):
    try:
        from .pairwise_scorer import load_checkpoint
    except ImportError:
        from simulator.controller.pairwise_scorer import load_checkpoint  # type: ignore

    print(f"加载 cf 模型: {cf_path}")
    cf = load_checkpoint(str(cf_path)).to(device).eval()
    print(f"加载 pso 模型: {pso_path}")
    pso = load_checkpoint(str(pso_path)).to(device).eval()
    return cf, pso


def _act_model(model, obs, device: str) -> int:
    """神经网络模型 argmax 动作。"""
    torch = _import_torch()
    mask = obs.mask
    with torch.no_grad():
        st = torch.from_numpy(obs.state).unsqueeze(0).to(device)
        pf = torch.from_numpy(obs.pair_feats).unsqueeze(0).to(device)
        mk = torch.from_numpy(mask).unsqueeze(0).to(device)
        q = model(st, pf, mk).cpu().numpy()[0]
    q_filt = np.where(mask, q, -np.inf)
    return int(q_filt.argmax())


def _act_teacher(env, obs) -> int:
    """PSO 规则教师动作（不调用神经网络）。"""
    try:
        from .train_pso_supervised import pso_teacher_action
    except ImportError:
        from simulator.controller.train_pso_supervised import pso_teacher_action  # type: ignore
    return pso_teacher_action(env, obs)


# ============================================================================
# 端到端仿真评估（独立数据集）
# ============================================================================

def evaluate_policy(act_fn, args: dict) -> dict:
    """用 BanditEnv 跑完整仿真，返回 SLO/goodput/TTFT 指标。

    act_fn(env, obs) -> int: 决定下一个动作的策略函数。
    评估使用 env.reset() 每次独立抽样请求池，与训练数据集无关。
    """
    try:
        from .rl_env import BanditEnv
        from .train_pairwise import make_env_args, resolve_reward_fn, reference_tokens
    except ImportError:
        from simulator.controller.rl_env import BanditEnv  # type: ignore
        from simulator.controller.train_pairwise import (  # type: ignore
            make_env_args, resolve_reward_fn, reference_tokens,
        )

    device = args.get("device", "cpu")
    limit = args["limit"]
    episodes = args["episodes"]
    qps = args["qps"]
    reward_mode = args.get("reward_mode", "legacy")

    totals = {"all_slo": 0.0, "goodput": 0.0, "ttft_p99": 0.0, "reward": 0.0}
    reward_fn = resolve_reward_fn(reward_mode)
    ref_tokens = 0.0
    all_ttft = []

    for ep in range(episodes):
        env_args = make_env_args(limit, qps, args.get("env_cfg", {}))
        env = BanditEnv()
        env.reset(seed=1000 + ep, args=env_args)
        ref_tokens = 0  # 让 evaluate 内部自己取

        # 用 simulate 方式跑完整 episode
        env2 = BanditEnv()
        env2.reset(seed=1000 + ep, args=env_args)
        ref_tokens = reference_tokens()
        total_slo = 0
        total_goodput = 0.0
        total_reward = 0.0
        ttfts = []
        n_requests = 0

        while not env2.done:
            obs = env2.peek_observation()
            if obs is None or obs.current_request is None:
                break
            action = act_fn(env2, obs)
            result = env2.step(action)
            for rec in result.completed:
                total_slo += int(
                    rec.ttft_ms <= rec.slo_ttft_ms
                    and rec.tpot_ms <= rec.slo_tpot_ms
                    and rec.e2e_ms <= rec.slo_e2e_ms
                )
                total_goodput += float(rec.prompt_tokens + rec.response_tokens)
                total_reward += reward_fn(rec, ref_tokens)
                ttfts.append(rec.ttft_ms)
                n_requests += 1

        totals["all_slo"] += total_slo / max(n_requests, 1)
        totals["goodput"] += total_goodput
        totals["reward"] += total_reward
        if ttfts:
            all_ttft.extend(ttfts)

    n = max(episodes, 1)
    result = {
        "all_slo": totals["all_slo"] / n,
        "goodput": totals["goodput"] / n / limit * qps,  # tokens/s，近似 goodput
        "ttft_p99": float(np.percentile(all_ttft, 99)) if all_ttft else 0.0,
        "reward": totals["reward"] / n,
        "n_requests": int(n_requests / n),
    }
    return result


def threeway_evaluate(cf_model, pso_model, qps_list, episodes, limit, reward_mode, device):
    """三种策略分别跑完整评估，汇总成表格。"""
    results = {}
    for qps in qps_list:
        print(f"\n--- qps={qps} ---")
        rows = {}
        for name, act_fn in [
            ("cf_best", lambda env, obs: _act_model(cf_model, obs, device)),
            ("pso_model", lambda env, obs: _act_model(pso_model, obs, device)),
            ("pso_teacher", _act_teacher),
        ]:
            print(f"  评估 {name}...", end=" ", flush=True)
            r = evaluate_policy(
                act_fn,
                {"limit": limit, "episodes": episodes, "qps": qps,
                 "reward_mode": reward_mode, "device": device},
            )
            rows[name] = r
            print(f"all_slo={r['all_slo']:.3f} goodput={r['goodput']:.0f} "
                  f"ttft_p99={r['ttft_p99']:.0f}ms reward={r['reward']:+.2f}")
        results[qps] = rows
    return results


# ============================================================================
# 决策一致性统计（独立仿真）
# ============================================================================

def collect_decision_pairs_threeway(cf_model, pso_model, qps: float, episodes: int,
                                    limit: int, device: str):
    """收集三端模型在同一状态上的 top1/top3 决策，用于计算一致性。"""
    try:
        from .rl_env import BanditEnv
        from .train_pairwise import make_env_args
        from .train_pso_supervised import pso_teacher_action
    except ImportError:
        from simulator.controller.rl_env import BanditEnv  # type: ignore
        from simulator.controller.train_pairwise import make_env_args  # type: ignore
        from simulator.controller.train_pso_supervised import pso_teacher_action  # type: ignore

    torch = _import_torch()
    args = make_env_args(limit, qps)
    all_data = []

    for ep in range(episodes):
        env = BanditEnv()
        env.reset(seed=5000 + ep, args=args)
        while not env.done:
            obs = env.peek_observation()
            if obs is None or obs.current_request is None:
                break
            mask = obs.mask

            with torch.no_grad():
                st = torch.from_numpy(obs.state).unsqueeze(0).to(device)
                pf = torch.from_numpy(obs.pair_feats).unsqueeze(0).to(device)
                mk = torch.from_numpy(mask).unsqueeze(0).to(device)
                q_cf = cf_model(st, pf, mk).cpu().numpy()[0]
                q_pso = pso_model(st, pf, mk).cpu().numpy()[0]

            a_cf = int(np.where(mask, q_cf, -np.inf).argmax())
            a_pso_model = int(np.where(mask, q_pso, -np.inf).argmax())
            try:
                a_pso_teacher = pso_teacher_action(env, obs)
            except Exception:
                a_pso_teacher = a_pso_model

            all_data.append({
                "top1_cf": a_cf,
                "top1_pso_model": a_pso_model,
                "top1_pso_teacher": a_pso_teacher,
            })

            env.step(a_cf)
    return all_data


def compute_consistency(data: list[dict]) -> dict:
    n = len(data)
    if n == 0:
        return {}

    def agree(k1, k2):
        return sum(1 for d in data if d[k1] == d[k2]) / n

    return {
        "n_decisions": n,
        "cf_vs_pso_model": agree("top1_cf", "top1_pso_model"),
        "cf_vs_pso_teacher": agree("top1_cf", "top1_pso_teacher"),
        "pso_model_vs_teacher": agree("top1_pso_model", "top1_pso_teacher"),
    }


# ============================================================================
# 训练曲线绘图（纯 CSV，不需要独立仿真）
# ============================================================================

def plot_curves(log_csv: Path, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    with open(log_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        print("日志为空，跳过绘图")
        return

    eps = [int(r["episode"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    pair_acc = [float(r["pairwise_accuracy"]) for r in rows
                if r.get("pairwise_accuracy") and r["pairwise_accuracy"].strip()]
    top1_r = [float(r["top1_regret"]) for r in rows
              if r.get("top1_regret") and r["top1_regret"].strip()]
    eval_mask = [bool(r.get("eval_all_slo") and r["eval_all_slo"].strip()) for r in rows]
    eval_eps = [e for e, m in zip(eps, eval_mask) if m]
    eval_slo = [float(r["eval_all_slo"]) for r, m in zip(rows, eval_mask) if m]
    eval_goodput = [float(r["eval_goodput"]) for r, m in zip(rows, eval_mask) if m]
    eval_ttft = [float(r["eval_ttft_p99"]) for r, m in zip(rows, eval_mask) if m]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Pairwise Counterfactual Training Curves", fontsize=14)

    axes[0, 0].plot(eps, loss, color="#2ecc71")
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)

    if pair_acc:
        axes[0, 1].plot(eps[:len(pair_acc)], pair_acc, color="#3498db")
        axes[0, 1].set_title("Pairwise Accuracy (train)")
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, "N/A", ha="center", va="center")

    if top1_r:
        axes[0, 2].plot(eps[:len(top1_r)], top1_r, color="#e74c3c")
        axes[0, 2].set_title("Top-1 Regret (train)")
        axes[0, 2].grid(alpha=0.3)
    else:
        axes[0, 2].text(0.5, 0.5, "N/A", ha="center", va="center")

    if eval_eps:
        axes[1, 0].plot(eval_eps, eval_slo, marker="o", color="#9b59b6")
        axes[1, 0].set_title("Eval SLO Pass Rate")
        axes[1, 0].set_ylim(0, 1.05)
        axes[1, 0].grid(alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, "No eval", ha="center", va="center")

    if eval_eps:
        axes[1, 1].plot(eval_eps, eval_goodput, marker="o", color="#f39c12")
        axes[1, 1].set_title("Eval Goodput")
        axes[1, 1].grid(alpha=0.3)

    if eval_eps:
        axes[1, 2].plot(eval_eps, eval_ttft, marker="o", color="#1abc9c")
        axes[1, 2].set_title("Eval TTFT P99 (ms)")
        axes[1, 2].grid(alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=120)
    plt.close()
    print(f"训练曲线: {out_png}")


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cf-ckpt", required=True)
    parser.add_argument("--pso-ckpt", required=True)
    parser.add_argument("--log", default=None)
    parser.add_argument("--qps", type=str, default="200")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--reward-mode", default="legacy")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cf_path = Path(args.cf_ckpt)
    pso_path = Path(args.pso_ckpt)
    out_dir = Path(args.out_dir) if args.out_dir else cf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # 训练曲线
    if args.log and Path(args.log).exists():
        plot_curves(Path(args.log), out_dir / "curves.png")
    else:
        print("跳过曲线绘制（未提供 --log 或不存在）")

    # 模型加载
    cf, pso = load_models(cf_path, pso_path, args.device)

    # QPS 列表
    qps_list = [float(q.strip()) for q in args.qps.split(",") if q.strip()]

    # 三端端到端评估
    print(f"\n{'='*70}")
    print(f"三端端到端评估（独立仿真数据集，ep={args.episodes}, limit={args.limit}）")
    print(f"{'='*70}")
    e2e_results = threeway_evaluate(
        cf, pso, qps_list, args.episodes, args.limit,
        args.reward_mode, args.device,
    )

    # 三端决策一致性（跨 qps）
    print(f"\n{'='*70}")
    print("三端决策一致性（独立仿真数据集）")
    print(f"{'='*70}")
    all_consistency = {}
    for qps in qps_list:
        data = collect_decision_pairs_threeway(
            cf, pso, qps, args.episodes, args.limit, args.device,
        )
        c = compute_consistency(data)
        all_consistency[qps] = c
        print(f"\n  qps={qps}  (N={c['n_decisions']} 决策点):")
        print(f"    cf_best  vs pso_model  : {c['cf_vs_pso_model']:.1%}")
        print(f"    cf_best  vs pso_teacher: {c['cf_vs_pso_teacher']:.1%}")
        print(f"    pso_model vs teacher   : {c['pso_model_vs_teacher']:.1%}")

    # 保存完整结果
    summary = {
        "e2e_evaluation": {
            f"qps_{int(qps)}": {k: {kk: (float(vv) if isinstance(vv, float) else vv)
                                   for kk, vv in v.items()}
                              for k, v in rows.items()}
            for qps, rows in e2e_results.items()
        },
        "decision_consistency": {
            f"qps_{int(qps)}": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in c.items()}
            for qps, c in all_consistency.items()
        },
    }

    out_json = out_dir / "threeway_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总表
    print(f"\n{'='*70}")
    print("端到端指标汇总")
    print(f"{'='*70}")
    header = f"{'qps':>6s} {'策略':<14s} {'all_slo':>9s} {'goodput':>9s} {'ttft_p99':>10s} {'reward':>10s}"
    print(header)
    print("-" * len(header))
    for qps, rows in e2e_results.items():
        for name in ["cf_best", "pso_model", "pso_teacher"]:
            r = rows[name]
            print(f"{int(qps):>6d} {name:<14s} {r['all_slo']:>9.4f} {r['goodput']:>9.1f} "
                  f"{r['ttft_p99']:>9.0f}ms {r['reward']:>+10.2f}")
        print()

    print(f"完整结果已保存: {out_json}")


if __name__ == "__main__":
    main()
