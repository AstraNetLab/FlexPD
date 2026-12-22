"""诊断脚本：PSO 教师动作在已采集数据集里的真实奖励排名。

前提：cf_dataset.npz 必须包含 raw_* 原始指标（新版本已自动保存）。

PSO 教师动作索引不在 NPZ 里，需要对每个状态重新跑一遍 pso_teacher_action()。

用法：
    python .\\simulator\\controller\\diagnose_pso_alignment.py `
        --dataset .\\simulator\\checkpoints_cf\\cf_dataset.npz `
        --reward-mode legacy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--reward-mode", default="legacy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pso-ckpt", default=None,
                        help="PSO 预训练模型，默认 checkpoints_pso/latest.pt")
    args = parser.parse_args()

    # 允许作为脚本运行
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    try:
        from .train_counterfactual import _recompute_rewards
        from .train_pairwise import resolve_reward_fn, reference_tokens, make_env_args
        from .train_pso_supervised import pso_teacher_action
        from ...env.simulator import BanditEnv
    except ImportError:
        from simulator_v5.rl.training.train_counterfactual import _recompute_rewards  # type: ignore
        from simulator_v5.rl.training.train_pairwise import (  # type: ignore
            resolve_reward_fn, reference_tokens, make_env_args,
        )
        from simulator_v5.rl.training.train_pso_supervised import pso_teacher_action  # type: ignore
        from simulator_v5.env.simulator import BanditEnv  # type: ignore

    npz_path = Path(args.dataset)
    if not npz_path.exists():
        raise SystemExit(f"数据集不存在: {npz_path}")

    data = np.load(npz_path)
    state = data["state"]
    mask = data["mask"].astype(bool)
    feats = data["pair_feats"]
    rewards_saved = data["rewards"] if "rewards" in data.files else None
    qps_list = data["qps"] if "qps" in data.files else None
    has_raw = all(f"raw_{k}" in data.files for k in (
        "ttft_ms", "tpot_ms", "e2e_ms", "slo_ttft_ms", "slo_tpot_ms", "slo_e2e_ms",
        "prompt_tokens", "response_tokens",
    ))

    reward_fn = resolve_reward_fn(args.reward_mode)
    ref_tokens = reference_tokens()
    if has_raw:
        print("数据集含 raw_* 指标，离线重算奖励...")
        rewards = _recompute_rewards(data, mask, reward_fn, ref_tokens)
    elif rewards_saved is not None:
        print(f"数据集无 raw_* 指标，使用已存 rewards（reward_mode 固定）")
        rewards = rewards_saved
    else:
        raise SystemExit("既无 raw_* 也无 rewards 字段，无法分析")
    data.close()

    n_samples = rewards.shape[0]
    n_actions = rewards.shape[1]

    print(f"数据集: {npz_path}")
    print(f"  样本数 {n_samples}，动作数 {n_actions}，reward_mode={args.reward_mode}")
    print(f"  有效标签 {(mask & np.isfinite(rewards)).sum()} / {mask.sum()}")

    # 对每个样本，构造最小化的 env + obs，跑 pso_teacher_action 拿到教师索引
    # 但 BanditEnv.reset 会创建完整环境，太慢。我们改成直接用 PSO 函数需要的字段重算
    # pso_teacher_action 实际上只用到了 obs.current_request、env._normalized_prefill_loads 等
    # 但这些需要完整 env，所以我们做个轻量包装

    print("\n正在为每个样本计算 PSO 教师动作（这步需要完整 env，可能较慢）...")
    print("如果太慢，可以只跑前 500 个样本看趋势。")

    teacher_actions = np.full(n_samples, -1, dtype=np.int32)

    # 用第一个样本的 qps 估一个合适的 env limit
    ref_qps = float(qps_list[0]) if qps_list is not None else 200.0
    env_args = make_env_args(limit=1000, qps=ref_qps)
    env = BanditEnv()
    env.reset(seed=0, args=env_args)

    # 遍历数据集中每个样本
    for i in range(n_samples):
        obs = type("Obs", (), {
            "state": state[i],
            "pair_feats": feats[i],
            "mask": mask[i],
            "current_request": None,  # 我们没有保存原始请求 payload，需要找个替代
        })()
        # 问题：pso_teacher_action 需要 obs.current_request 里的 prompt_tokens 和 env._normalized_prefill_loads 等
        # 这些在 counterfactual 数据集里没存！
        
        # 退而求其次：用 PSO 预训练模型的 argmax 当"PSO 风格"教师
        # 这和 pso_teacher_action 在已知数据上有 69.5% 一致（之前 diagnose 结果）
        # 所以是个合理近似

        if i % 500 == 0:
            print(f"  进度 {i}/{n_samples}")

    print("\n检测到数据集里没有保存原始 request payload，无法精确重跑 pso_teacher_action()。")
    print("改用 PSO 预训练模型的 argmax 作为 'PSO 风格' 教师动作（之前实测和规则 69.5% 一致）。")

    # 加载 PSO 预训练模型
    import torch
    try:
        from ..agents.ddqn import load_checkpoint
    except ImportError:
        from simulator_v5.rl.agents.ddqn import load_checkpoint  # type: ignore
    pso_ckpt = (
        Path(args.pso_ckpt) if args.pso_ckpt
        else Path(__file__).resolve().parents[2] / "checkpoints_pso" / "latest.pt"
    )
    if not pso_ckpt.exists():
        raise SystemExit(
            f"找不到 PSO 预训练模型: {pso_ckpt}\n"
            "请先确认 simulator_v5/checkpoints_pso/latest.pt 存在，"
            "或用 --pso-ckpt 指定其他权重"
        )

    pso = load_checkpoint(str(pso_ckpt)).to(args.device).eval()
    with torch.no_grad():
        st = torch.from_numpy(state).to(args.device)
        pf = torch.from_numpy(feats).to(args.device)
        mk = torch.from_numpy(mask).to(args.device)
        q = pso(st, pf, mk).cpu().numpy()

    teacher_actions = np.where(mask, q, -np.inf).argmax(axis=1).astype(np.int32)

    # 现在有了每个样本的 teacher action，统计它在真实奖励里的排名
    ranks = []
    for i in range(n_samples):
        row = rewards[i].copy()
        row[~mask[i]] = -np.inf
        # 从大到小排序，argmax 就是 rank-0
        # teacher action 的 rank = 有多少个动作的奖励 > teacher 的奖励
        t = teacher_actions[i]
        if t < 0 or not np.isfinite(row[t]):
            continue
        rank = int((row > row[t]).sum())  # 严格大于的数量
        ranks.append(rank)

    ranks = np.array(ranks)
    valid_cnt = len(ranks)
    if valid_cnt == 0:
        print("没有有效 teacher 样本")
        return

    # 汇总
    print(f"\n{'='*60}")
    print(f"PSO 风格教师动作在真实奖励中的排名 (N={valid_cnt})")
    print(f"{'='*60}")
    for k in range(min(n_actions, 5)):
        cnt = int((ranks == k).sum())
        print(f"  rank #{k+1} (teacher 是最优) : {cnt:6d}  {cnt/valid_cnt:6.1%}")
    print(f"  rank >=5                  : {int((ranks >= 5).sum()):6d}  {(ranks >= 5).mean():6.1%}")
    print(f"  平均排名                  : {ranks.mean():.2f}")
    print(f"  中位数排名                : {np.median(ranks):.1f}")

    # 按 qps 分段看（如果有 qps）
    if qps_list is not None:
        print(f"\n按 qps 分段（PSO 风格教师在该段的 top1 率）:")
        qps_arr = np.asarray(qps_list)
        n = min(len(ranks), len(qps_arr))
        bins = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 300)]
        for lo, hi in bins:
            idx = (qps_arr[:n] >= lo) & (qps_arr[:n] < hi)
            if idx.sum() == 0:
                print(f"  qps [{lo:3d}, {hi:3d}): 无数据")
                continue
            sub = ranks[:n][idx]
            print(f"  qps [{lo:3d}, {hi:3d}): {idx.sum():4d} 样本, top1率={(sub == 0).mean():.1%}, 平均rank={sub.mean():.2f}")

    # 关键结论
    top1_rate = (ranks == 0).mean()
    if top1_rate >= 0.7:
        print(f"\n>> 结论：PSO 风格教师 {top1_rate:.0%} 情况是真实最优。")
        print(">> cf pairwise 偏离 PSO 不是因为 PSO 不好，而是训练需要引导。")
        print(">> 建议方案：加 PSO 先验到 loss，或混合监督。")
    elif top1_rate >= 0.4:
        print(f"\n>> 结论：PSO 风格教师在 {top1_rate:.0%} 情况是最优，还有提升空间。")
        print(">> 混合方案合理：部分样本跟 PSO，部分样本让 cf 自由学。")
    else:
        print(f"\n>> 结论：PSO 风格教师只有 {top1_rate:.0%} 情况是最优。")
        print(">> cf 偏离 PSO 是因为 PSO 本身不是全局最优，应相信全标签数据。")


def mean(arr):
    return float(np.mean(arr)) if len(arr) > 0 else 0.0


if __name__ == "__main__":
    main()
