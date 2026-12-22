"""四个规模拓扑的可解释性画像 + 图2 数据。

回答：
1. 最优配对是固定的吗？—— 看 slot 分布是否集中
2. 有多少请求跨机？—— local_frac
3. 各拓扑的 SLO / 延迟 / 吞吐
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulator_v5.rl.training import train_pointwise as R  # noqa: E402
from simulator_v5.rl.agents.pointwise_bandit import load_checkpoint  # noqa: E402

NAME = {(750, 16): "T0 2x2 (4 cand)", (750, 19): "T1 3x2 (6 cand)",
        (750, 22): "T2 3x3 (9 cand)", (750, 11): "T3 3x3x1 (9 cand)"}
SEEDS = (777, 778, 779)


def main():
    models = {}
    for s in SEEDS:
        ck = Path(f"simulator_v5/checkpoints_pointwise/seed{s}.pt")
        if ck.exists():
            models[s] = load_checkpoint(ck, map_location="cpu")

    print(f"{'topology':20s} {'cross%':>7s} {'SLO':>6s} {'goodput':>8s} "
          f"{'TTFTp99':>8s} {'TPOTp99':>8s}   top slots")
    print("-" * 96)
    rows = []
    for w in R.WORLD_SET:
        k = (int(round(w["cross"])), int(round(w["qps"])))
        res = []
        for s, m in models.items():
            res.append(R.run_probe(m, R.CONFIG, 300, s, w, force="sample"))
        cross = 100 * (1 - np.mean([r["local_frac"] for r in res]))
        slo = np.mean([r.get("slo", float("nan")) for r in res])
        gp = np.mean([r.get("goodput", float("nan")) for r in res])
        t99 = np.mean([r.get("ttft_p99", float("nan")) for r in res])
        p99 = np.mean([r.get("tpot_p99", float("nan")) for r in res])
        agg = Counter()
        for r in res:
            for slot, c in r["slots"].items():
                agg[slot] += c
        tot = sum(agg.values()) or 1
        top = "  ".join(f"slot{s}={100*c/tot:.0f}%" for s, c in agg.most_common(3))
        print(f"{NAME[k]:20s} {cross:>6.1f}% {slo:>6.3f} {gp:>8.2f} "
              f"{t99:>8.0f} {p99:>8.1f}   {top}")
        rows.append((k, cross, slo, gp, t99, p99))

    print("\n注：slot 编号 = 候选枚举序（Prefill 外层 x Decode 内层），"
          "slot0/4 通常是两个本地强配对")


if __name__ == "__main__":
    main()
