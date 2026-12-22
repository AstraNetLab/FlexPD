"""诊断脚本：训练结束前先跑这 5 项，不必等图。

1. 逐 epoch 分块表  2. 特征共线性/常数维  3. 单调性（regret vs adv）
4. 相关性矩阵 top 对  5. 奖励分解（q_ttft / q_tpot / quality / w_token）
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

FEATURES = [
    "log_prompt", "log_response",
    "P_flops", "D_mem_bw", "link_mbps",
    "p_match", "n_match", "d_match",
    "p_health", "d_health", "net_health",
]


def load(d):
    rows = []
    for p in sorted(pathlib.Path(d).glob("run_seed*.jsonl")):
        seed = int(p.stem.replace("run_seed", ""))
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["seed"] = seed
                rows.append(r)
    return pd.DataFrame(rows)


def block(ep, w=4):
    return (ep - 1) // w * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="simulator_v5/result/s1_r5/logs")
    a = ap.parse_args()

    df = load(a.log_dir)
    if df.empty:
        print(f"没有数据：{a.log_dir}")
        return
    df["block"] = block(df["ep"])

    print("=" * 78)
    print("1. 分 n_v 收敛表（只报同类难度内的进展；不报全局，全局波动来自 n_v 调度）")
    g = df.groupby(["n_cand", "seed", "ep"]).agg(
        regret=("regret", "mean"), reward=("reward", "mean"),
        gp=("goodput_tokens", "sum"), slo=("slo_hit", "mean"),
        ent=("ent_norm", "mean"),
    ).reset_index()
    for nv, sub in g.groupby("n_cand"):
        per_ep = sub.groupby("ep").agg(
            {"regret": "mean", "reward": "mean", "gp": "mean", "slo": "mean", "ent": "mean"})
        x = per_ep.index.to_numpy(float)
        y = per_ep["regret"].to_numpy(float)
        k = float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")
        ratio = float(y[-1] / y[0]) if len(y) >= 2 and y[0] != 0 else float("nan")
        print(f"  n_v={int(nv)}  ({len(x)} 个 ep: {[int(v) for v in x]})")
        print(f"    regret 首={y[0]:.4f} 末={y[-1]:.4f} 末/首={ratio:.3f} 斜率={k:+.5f}/ep")
        print(f"    reward={per_ep['reward'].mean():+.3f}  goodput/ep={per_ep['gp'].mean():.0f}  "
              f"slo={per_ep['slo'].mean():.3f}  ent_norm={per_ep['ent'].mean():.3f}")
    print("  注意：跨 n_v 的 regret 不可比（n_v 越大，hindsight max 上限越高）")

    print("\n" + "=" * 78)
    print("2. 特征检查（共线性 / 常数维）")
    F = np.array(df["feats"].tolist(), dtype=float)
    sd = F.std(axis=0)
    for i, n in enumerate(FEATURES):
        flag = "  <-- 常数维(无信息)" if sd[i] < 1e-6 else ""
        print(f"  f{i:02d} {n:16s} mean={F[:, i].mean():10.4f} std={sd[i]:9.4f}{flag}")
    C = np.corrcoef(F, rowvar=False)
    pairs = []
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            if np.isfinite(C[i, j]):
                pairs.append((abs(C[i, j]), FEATURES[i], FEATURES[j], C[i, j]))
    pairs.sort(reverse=True)
    print("  |corr| > 0.95 的特征对（严重共线，等价于特征冗余）:")
    hits = [p for p in pairs if p[0] > 0.95]
    for _, a1, b1, r in hits[:10]:
        print(f"    {a1} ~ {b1}: r={r:+.4f}")
    if not hits:
        print("    无")

    print("\n" + "=" * 78)
    print("3. 单调性（分 n_v；regret 与 adv 应负相关，reward 与 adv 应正相关）")
    for (nv, seed), sub in df.groupby(["n_cand", "seed"]):
        if len(sub) < 30:
            continue
        c1 = sub[["regret", "adv"]].corr().iloc[0, 1]
        c2 = sub[["reward", "adv"]].corr().iloc[0, 1]
        v1 = "PASS" if c1 < -0.1 else "FAIL"
        v2 = "PASS" if c2 > 0.1 else "FAIL"
        print(f"  n_v={int(nv)} seed{seed}: corr(regret,adv)={c1:+.4f} [{v1}]   "
              f"corr(reward,adv)={c2:+.4f} [{v2}]")

    print("\n" + "=" * 78)
    print("4. 相关性矩阵（与 adv 的相关性排序）")
    cor = [(FEATURES[i], float(np.corrcoef(F[:, i], df["adv"].fillna(0))[0, 1]))
           for i in range(len(FEATURES))]
    for n, r in sorted(cor, key=lambda t: -abs(t[1])):
        print(f"  {n:16s} r={r:+.4f}")

    print("\n" + "=" * 78)
    print("5. 奖励分解（分 n_v，避免把候选数差异当成奖励差异）")
    for nv, sub in df.groupby("n_cand"):
        print(f"  n_v={int(nv)}  q_ttft={sub.q_ttft.mean():+.3f}  "
              f"q_tpot={sub.q_tpot.mean():+.3f}  quality={sub.quality.mean():+.3f}  "
              f"w_token={sub.w_token.mean():.3f}  reward={sub.reward.mean():+.3f}")
    if "action_link" in df:
        print("  按链路分组的 reward / slo_hit:")
        for link, sub in df.groupby("action_link"):
            print(f"    {link:6s} n={len(sub):6d}  reward={sub.reward.mean():+.3f}  "
                  f"slo_hit={sub.slo_hit.mean():.3f}  q_ttft={sub.q_ttft.mean():+.3f}  "
                  f"q_tpot={sub.q_tpot.mean():+.3f}")
        share = df["action_link"].value_counts(normalize=True)
        print("  链路占比: " + ", ".join(f"{k}={v:.3f}" for k, v in share.items()))


if __name__ == "__main__":
    main()
