"""零样本泛化：在训练中从未出现过的候选数（8 / 12）上评估已训练模型。

训练见过的候选数只有 4 / 6 / 9（2x2、3x2、3x3、3x3x1）。
这里用新增的 P4/D4 构造 8 / 12 候选的拓扑，模型结构不变（逐候选打分）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulator_v5.rl.training import train_pointwise as R  # noqa: E402
from simulator_v5.rl.agents.pointwise_bandit import load_checkpoint  # noqa: E402

SEEDS = (777, 778, 779)


def _zw(p, d, inst, cross, qps, tag):
    return {"prefill_pools": p, "decode_pools": d,
            "p_inst": {x: inst for x in p}, "d_inst": {x: inst for x in d},
            "cross": cross, "local": 20000.0, "qps": qps, "tag": tag,
            "max_pools_per_side": 4}


Z_WORLDS = [
    # Z0: 4P x 2D = 8 候选（4 个 Prefill 池：训练最多 3 个）
    _zw(["P1", "P2", "P3", "P4"], ["D1", "D3"], 2, 750.0, 32.0, "4Px2D"),
    # Z1: 3P x 4D = 12 候选（4 个 Decode 池）
    _zw(["P1", "P2", "P3"], ["D1", "D2", "D3", "D4"], 2, 750.0, 22.0, "3Px4D"),
    # Z2: 2P x 4D = 8 候选（两个最强 Prefill + 全部 Decode）
    _zw(["P1", "P4"], ["D1", "D2", "D3", "D4"], 2, 750.0, 24.0, "2Px4D"),
    # Z3: 4P x 3D = 12 候选 + 未见的机间带宽 400 Mbps
    _zw(["P1", "P2", "P3", "P4"], ["D1", "D2", "D3"], 2, 400.0, 32.0, "4Px3D@400M"),
]


def main():
    models = [load_checkpoint(Path(f"simulator_v5/checkpoints_pointwise/seed{s}.pt"),
                              map_location="cpu") for s in SEEDS]
    print(f"{'zero-shot topology':22s} {'cand':>5s} {'random':>8s} {'greedy':>8s} "
          f"{'sample':>8s} {'gain':>8s} {'SLO':>6s}")
    print("-" * 74)
    for w in Z_WORLDS:
        ncand = len(w["prefill_pools"]) * len(w["decode_pools"])
        rnd = np.mean([R.run_probe(models[0], R.CONFIG, 300, 9000 + i, w,
                                   random_pick=True)["r"] for i in range(2)])
        am = np.mean([R.run_probe(m, R.CONFIG, 300, s, w)["r"]
                      for m, s in zip(models, SEEDS)])
        sm = [R.run_probe(m, R.CONFIG, 300, s, w, force="sample")
              for m, s in zip(models, SEEDS)]
        sv = np.mean([x["r"] for x in sm])
        slo = np.mean([x.get("slo", np.nan) for x in sm])
        print(f"{w['tag']:22s} {ncand:>5d} {rnd:>8.3f} {am:>8.3f} {sv:>8.3f} "
              f"{sv - rnd:>+8.3f} {slo:>6.3f}")


if __name__ == "__main__":
    main()
