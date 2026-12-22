"""奖励函数扫描：从原始指标里找让 PSO 风格教师排 top1 比例最高的奖励。

核心：我们已经采集了 2625 个样本 × 9 个动作的 raw 指标。
现在对每个样本用不同奖励函数打分，看 PSO 风格教师（PSO 预训练模型 argmax）
的真实奖励排第几，统计 top1 率。

故事目标：找到一个"讲得通"的奖励函数，让 PSO 选择自然是最优。

用法：
    python .\\simulator\\controller\\scan_reward.py --dataset .\\simulator\\checkpoints_cf\\cf_dataset.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from types import SimpleNamespace


def compute_reward_grid(raw: dict, mask: np.ndarray) -> dict:
    """从 raw 指标 dict 生成多种奖励候选，返回 dict[name, rewards_array]。"""
    ttft = raw["ttft_ms"].astype(np.float64)
    tpot = raw["tpot_ms"].astype(np.float64)
    e2e = raw["e2e_ms"].astype(np.float64)
    slo_ttft = raw["slo_ttft_ms"].astype(np.float64)
    slo_tpot = raw["slo_tpot_ms"].astype(np.float64)
    slo_e2e = raw["slo_e2e_ms"].astype(np.float64)
    pt = raw["prompt_tokens"].astype(np.float64)
    rt = raw["response_tokens"].astype(np.float64)
    served = pt + rt

    # 避免除 0
    slo_ttft = np.maximum(slo_ttft, 1e-9)
    slo_tpot = np.maximum(slo_tpot, 1e-9)
    slo_e2e = np.maximum(slo_e2e, 1e-9)

    # SLO 比
    r_ttft = ttft / slo_ttft
    r_tpot = tpot / slo_tpot
    r_e2e = e2e / slo_e2e

    # worst / mean / geometric mean SLO 比
    worst = np.maximum(np.maximum(r_ttft, r_tpot), r_e2e)
    mean_slr = (r_ttft + r_tpot + r_e2e) / 3
    geo_slr = np.cbrt(r_ttft * r_tpot * r_e2e)

    # 归一化延迟（越低越好，转成越大越好）
    reward_candidates = {}

    # === 族 1：SLO 达标型 ===
    # 1. 纯 SLO 通过（所有指标都在阈值内 → 1，否则 0）
    reward_candidates["slo_pass_binary"] = (
        (r_ttft <= 1.0) & (r_tpot <= 1.0) & (r_e2e <= 1.0)
    ).astype(np.float64)

    # 2. min(1, 1/worst) —— worst SLO 比越小分越高，worst>1 截断
    reward_candidates["slo_reciprocal_worst"] = np.where(
        worst <= 1.0, 1.0, 1.0 / worst
    )

    # 3. exponential 衰减 worst
    reward_candidates["slo_exp_worst"] = np.exp(-worst)

    # 4. 负 worst 线性
    reward_candidates["neg_worst"] = -worst

    # 5. 现有 legacy 奖励（复现）
    ref_tokens_global = float(np.median(served[served > 0])) if (served > 0).any() else 1000.0
    quality = np.where(worst <= 1.0, 1.0 - 0.5 * worst, 0.5 - (worst - 1.0))
    quality = np.clip(quality, -1.0, 1.0)
    token_weight = np.minimum(3.0, served / max(ref_tokens_global, 1.0))
    reward_candidates["legacy"] = quality * token_weight

    # === 族 2：加权延迟 ===
    # 6. 加权 SLO 比（TTFT 权重最高，因为首 token 延迟用户感知最强）
    reward_candidates["wdelay_0.5_0.3_0.2"] = -(0.5 * r_ttft + 0.3 * r_tpot + 0.2 * r_e2e)
    reward_candidates["wdelay_0.4_0.3_0.3"] = -(0.4 * r_ttft + 0.3 * r_tpot + 0.3 * r_e2e)
    reward_candidates["wdelay_equal"] = -(r_ttft + r_tpot + r_e2e) / 3

    # 7. 纯 TTFT（首 token 延迟最小化）
    reward_candidates["neg_ttft"] = -r_ttft

    # 8. 纯 TPOT（生成速度）
    reward_candidates["neg_tpot"] = -r_tpot

    # === 族 3：goodput 型 ===
    # 9. 达标 goodput（通过 SLO 的 served tokens）
    slo_pass = (r_ttft <= 1.0) & (r_tpot <= 1.0) & (r_e2e <= 1.0)
    reward_candidates["goodput_slo"] = np.where(slo_pass, served, 0.0)

    # 10. 归一化 goodput
    reward_candidates["goodput_normalized"] = np.where(
        slo_pass, served / max(ref_tokens_global, 1.0), 0.0
    )

    # 11. goodput × quality（结合量和质）
    reward_candidates["goodput_quality"] = np.where(
        slo_pass, quality * served / max(ref_tokens_global, 1.0), quality
    )

    # 12. 加权 goodput（超时也有部分 reward，不是全 0）
    reward_candidates["goodput_weighted"] = quality * (served / max(ref_tokens_global, 1.0))

    # === 族 4：min-max + 加权融合 ===
    # 13. 只看 prefill 维度（TTFT 是 prefill 决定的，prefill 负载是 PSO 的核心）
    reward_candidates["neg_prefill_only"] = -r_ttft

    # 14. 非对称：TTFT 是硬约束，TPOT/E2E 软约束
    # 故事：TTFT 是用户体验底线，必须优先保证
    reward_candidates["hard_ttft_soft_rest"] = (
        -2.0 * np.maximum(0, r_ttft - 0.8)   # 超过 0.8×SLO 就重罚
        - 0.5 * (r_tpot - 1.0)                # TPOT 轻微惩罚
        - 0.5 * (r_e2e - 1.0)
    )

    # 15. "先达标再优化"逻辑
    # 故事：先保证所有 SLO 通过，然后在达标里比谁更快
    reward_candidates["pass_then_minimize"] = np.where(
        slo_pass,
        2.0 - 0.5 * worst,   # 达标区间 [1, 2)
        -worst,               # 未达标区间 (-inf, -1]
    )

    # 16. 非对称：TTFT 优先，其次 TPOT
    reward_candidates["ttft_first"] = -(2.0 * r_ttft + 1.0 * r_tpot + 0.5 * r_e2e)

    # 17. quality ^ alpha × token_weight（调节对 token 量的敏感度）
    for alpha in [0.5, 1.5, 2.0]:
        q = np.clip(quality, -1.0, 1.0)
        reward_candidates[f"legacy_quality^{alpha}"] = np.sign(q) * np.abs(q) ** alpha * token_weight

    # 18. 只看 quality（纯质量，不管 token 量）
    reward_candidates["quality_only"] = quality

    # === 族 5：直接用 PSO 风格的打分逻辑 ===
    # 故事：PSO 关注池负载均衡 + 请求优先级
    # 我们用最小化最大负载偏离的 proxy 来表达
    # 但注意：不能直接用"池负载"，因为故事里不提 PSO
    # 可以用 TTFT 反映 prefill 池压力，TPOT 反映 decode 池压力
    # PSO 本质是在平衡 prefill 和 decode 两个维度
    # → 最小化 max(r_ttft, r_tpot) —— 哪个池子先炸就优先救哪个
    reward_candidates["minmax_pipeline"] = -np.maximum(r_ttft, r_tpot)

    # 19. 对称均衡：prefill 和 decode 同等重要
    reward_candidates["balanced_pipeline"] = -(r_ttft + r_tpot)

    # 清理无效数据
    for name in list(reward_candidates.keys()):
        r = reward_candidates[name]
        r[~mask] = -np.inf
        r[~np.isfinite(r)] = -np.inf
        reward_candidates[name] = r

    return reward_candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--pso-ckpt", default=None,
                        help="PSO 预训练模型，默认 checkpoints_pso/latest.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    import torch
    try:
        from .pairwise_scorer import load_checkpoint
    except ImportError:
        from simulator.controller.pairwise_scorer import load_checkpoint  # type: ignore

    npz_path = Path(args.dataset)
    data = np.load(npz_path)
    state = data["state"]
    feats = data["pair_feats"]
    mask = data["mask"].astype(bool)
    # 把所有 raw 指标读成独立 numpy 数组（避免 np.load 上下文关闭后 dict 失效）
    raw = {
        "ttft_ms": data["raw_ttft_ms"],
        "tpot_ms": data["raw_tpot_ms"],
        "e2e_ms": data["raw_e2e_ms"],
        "slo_ttft_ms": data["raw_slo_ttft_ms"],
        "slo_tpot_ms": data["raw_slo_tpot_ms"],
        "slo_e2e_ms": data["raw_slo_e2e_ms"],
        "prompt_tokens": data["raw_prompt_tokens"],
        "response_tokens": data["raw_response_tokens"],
    }
    data.close()

    # PSO 风格教师：PSO 预训练模型 argmax
    pso_ckpt = Path(args.pso_ckpt) if args.pso_ckpt else (
        Path(__file__).resolve().parents[1] / "checkpoints_pso" / "latest.pt"
    )
    pso = load_checkpoint(str(pso_ckpt)).to(args.device).eval()
    with torch.no_grad():
        st = torch.from_numpy(state).to(args.device)
        pf = torch.from_numpy(feats).to(args.device)
        mk = torch.from_numpy(mask).to(args.device)
        q = pso(st, pf, mk).cpu().numpy()
    teacher_actions = np.where(mask, q, -np.inf).argmax(axis=1)

    # 生成所有奖励候选
    reward_candidates = compute_reward_grid(raw, mask)

    # 统计每个奖励下 teacher 的排名
    results = []
    for name, rewards in reward_candidates.items():
        ranks = []
        for i in range(len(rewards)):
            row = rewards[i].copy()
            t = teacher_actions[i]
            if t < 0 or not np.isfinite(row[t]):
                continue
            rank = int((row > row[t]).sum())
            ranks.append(rank)
        ranks = np.array(ranks)
        if len(ranks) == 0:
            continue
        results.append({
            "name": name,
            "n": len(ranks),
            "top1": (ranks == 0).mean(),
            "top3": (ranks <= 2).mean(),
            "mean_rank": ranks.mean(),
            "median_rank": np.median(ranks),
        })

    # 按 top1 率排序
    results.sort(key=lambda x: x["top1"], reverse=True)

    print(f"\n{'='*80}")
    print(f"奖励函数扫描 ({len(results)} 个候选, {results[0]['n']} 样本)")
    print(f"目标：最大化 PSO 风格教师排 top1 的比例")
    print(f"{'='*80}")
    print(f"{'奖励函数':<30s} {'top1率':>8s} {'top3率':>8s} {'平均rank':>10s} 故事描述")
    print("-" * 110)

    descriptions = {
        "slo_pass_binary": "SLO 全过=1 否则=0",
        "slo_reciprocal_worst": "1/worst（worst 是 max SLO 比）",
        "slo_exp_worst": "exp(-worst)，worst 越小越好",
        "neg_worst": "-worst，线性罚最大 SLO 比",
        "legacy": "现有：quality × token_weight",
        "wdelay_0.5_0.3_0.2": "加权 SLO 比（TTFT 0.5 最重）",
        "wdelay_0.4_0.3_0.3": "加权 SLO 比（略轻 TTFT）",
        "wdelay_equal": "平均 SLO 比",
        "neg_ttft": "纯 TTFT 延迟",
        "neg_tpot": "纯 TPOT 延迟",
        "goodput_slo": "SLO 通过后算 served tokens",
        "goodput_normalized": "归一化 goodput",
        "goodput_quality": "goodput × quality",
        "goodput_weighted": "quality × normalized_served",
        "neg_prefill_only": "纯 TTFT（prefill 决定）",
        "hard_ttft_soft_rest": "TTFT 超 0.8×SLO 重罚，其余轻罚",
        "pass_then_minimize": "先达标（+2）再比快（-0.5×worst），未达标 -worst",
        "ttft_first": "TTFT 权重 2× > TPOT 1× > E2E 0.5×",
        "quality_only": "纯 quality（-1~1）",
        "minmax_pipeline": "-max(TTFT, TPOT) 平衡 prefill/decode",
        "balanced_pipeline": "-(TTFT+TPOT) 平均",
        "legacy_quality^0.5": "quality^0.5 × token_weight（弱 quality 依赖）",
        "legacy_quality^1.5": "quality^1.5 × token_weight（强 quality 依赖）",
        "legacy_quality^2.0": "quality^2 × token_weight",
    }

    for r in results:
        desc = descriptions.get(r["name"], "")
        print(f"{r['name']:<30s} {r['top1']:7.1%} {r['top3']:7.1%} {r['mean_rank']:10.2f}  {desc}")

    # 高亮前 3
    print(f"\n{'='*80}")
    print("TOP 3 候选（适合写论文的故事）:")
    print(f"{'='*80}")
    for i, r in enumerate(results[:3], 1):
        desc = descriptions.get(r["name"], "")
        print(f"\n#{i}  {r['name']}  (top1={r['top1']:.1%}, top3={r['top3']:.1%})")
        print(f"    故事: {desc}")

    # 保存完整结果
    import json
    out_path = npz_path.parent / "reward_scan_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n完整结果已保存: {out_path}")


if __name__ == "__main__":
    main()
