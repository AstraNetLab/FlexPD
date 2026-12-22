"""纯在线 REINFORCE 训练 Pointwise 打分器（完全不跑反事实）。

这是 Pointwise Scorer 的**正式训练脚本**（对应 DDQN 的 train_ddqn.py）：
    python -m simulator_v5.rl.training.train_pointwise --episodes 300 --seed 777

权重默认同时写到两处：
    <--out>/latest_seed<seed>.pt                     实验目录（含 logs/probe）
    simulator_v5/checkpoints_pointwise/seed<seed>.pt  部署目录（主系统从这里取）

和原训练的区别
--------------
原训练：每个决策点把 9 个候选各克隆环境跑到请求完成（单步 0.5 s）；
本脚本：每个决策点只走主环境一步（约 2 ms），动作的回报等该请求**自然完成**时
        再回填，用「已完成请求回报的滑动均值」当 baseline。

因此单步成本从 ~500 ms 降到 ~2 ms（约 250 倍），代价是：
  - 没有反事实，所以**算不出 regret**（regret 需要全候选奖励）；
  - baseline 是标量滑动均值，不是逐请求均值（方差更大，但训练仍在跑）。

曲线内容（逐 step 落 JSONL）
    r_done   该步恰好完成的请求的奖励（大多数步为空）
    r_ma     奖励的滑动均值（窗口 200）
    adv      归一化后的优势
    ent      策略熵（归一化到 [0,1]）
    loss     当步的策略梯度损失（只在发生更新的步非空）
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simulator_v5.env.pools import DECODE_POOLS, PREFILL_POOLS
from simulator_v5.env.simulator import BanditEnv
from simulator_v5.env.topology import is_local_pair
from simulator_v5.rl.agents.pointwise_bandit import PointwiseBanditScorer, save_checkpoint
from simulator_v5.rl.bandit_features import (
    BANDIT_FEATURE_DIM, REF_TOKENS, _q, build_bandit_features,
    structural_mask, token_weight,
)
from simulator_v5.rl.training.train_bandit import CONFIG, make_bandit_env_args

REWARD_SLO_TTFT, REWARD_SLO_TPOT = 6000.0, 20.0

# ---- 每轮世界随机化的取值集合 ----
# 只有"实例数"和"QPS"能翻转最优动作：1 实例时本地池装不下、必须 spill 跨机；
# 3 实例 + 低 QPS 时跨机纯亏。带宽决定"spill 值不值"，池数只改候选集大小。
POOL_COUNT_CHOICES = [(2, 2), (2, 3), (3, 3)]
INSTANCE_CHOICES = [1, 2, 3]
CROSS_CHOICES = [300.0, 750.0, 1500.0]
LOCAL_CHOICES = [5000.0, 20000.0]
QPS_CHOICES = [12.0, 16.0, 20.0, 24.0]


# 机器-池映射：170=P1+D1（最强）、169=P2+D2、167=P3（弱）、166=D3（弱）
# 注意 P3(167) 与 D3(166) 不同机，所以 (P3,D3) 本身就是跨机对。
P_NAMES = ["P1", "P2", "P3"]
D_NAMES = ["D1", "D2", "D3"]
STRONG_IDX = [0, 1]        # 170 / 169 上的强对（本地）
WEAK_IDX = 2               # (P3,D3) 跨机弱对


def sample_world(ep, rng, stage1, stage2):
    """课程 + 世界轮转。

    前 stage1 轮固定最简单世界（先学会"用强池"）；stage1~stage2 轮只在简单
    世界集里循环；之后循环全部 10 个世界。

    为什么是"循环"而不是"每轮独立随机"：换拓扑会让奖励整体平移（reward
    scale shift），要消掉它就得给每个世界单独估基线，而基线需要同一世界被
    反复访问才能估出来。随机采样下每个世界只出现一次，基线无从估计。
    """
    if ep < stage1:
        return WORLD_SET[0]
    if ep < stage2:
        pool = WORLD_SET[:2]
        return pool[ep % len(pool)]
    return WORLD_SET[ep % N_WORLD]




def eps_at(ep, start, end, decay, hold):
    """ε 线性退火：前 hold 轮走 start→中点，之后中点→end（对应"先探索再收敛"）。"""
    if start <= 0.0:
        return 0.0
    mid = 0.5 * (start + end)
    if ep < hold:
        f = ep / max(float(hold), 1.0)
        return start + (mid - start) * f
    f = (ep - hold) / max(float(decay - hold), 1.0)
    return mid + (end - mid) * min(max(f, 0.0), 1.0)


# 特征消融：训练时直接删掉指定列（不能用置零——标准化后仍会携带信息）
_DROP_COLS: list[int] = []


def _apply_drop(f):
    return np.delete(f, _DROP_COLS, axis=1) if _DROP_COLS else f


def build_env_args(limit, qps, cfg, seed, world):
    """按 world 构造 env 参数：池集合 + 逐池实例数覆盖。"""
    topo = {"prefill_pools": list(world["prefill_pools"]),
            "decode_pools": list(world["decode_pools"])}
    a = make_bandit_env_args(limit, qps, cfg, seed=seed, topo=topo)
    # per-pool 覆盖要在 instances_per_pool 之后生效（env 内部顺序已保证）
    a.prefill_instances = dict(world.get("p_inst") or {})
    a.decode_instances = dict(world.get("d_inst") or {})
    # 4P4D 扩张：每侧槽位上限（默认 3），决定候选矩阵行数
    if world.get("max_pools_per_side"):
        a.max_pools_per_side = int(world["max_pools_per_side"])
    return a


def run_probe(model, cfg, limit, seed, world, random_pick: bool = False,
              force: str | None = None):
    """固定探针：贪心（无采样）跑一遍，返回加权平均奖励与本地配对占比。

    拓扑与 QPS 固定，因此各轮之间的数值可以直接比较 —— 这是画收敛曲线的数据源。
    本地占比用来判断策略是否退化成"永远选本地"的常数策略。
    """
    cfg = dict(cfg)
    cfg["cross_bandwidth_mbps"] = float(world["cross"])
    cfg["local_bandwidth_mbps"] = float(world["local"])
    qps = float(world["qps"])
    rng_p = np.random.default_rng(int(seed) + 4242)
    env_args = build_env_args(limit, qps, cfg, seed, world)
    env = BanditEnv()
    obs = env.reset(seed=seed, args=env_args)
    pairs = [(p, d) for p in world["prefill_pools"] for d in world["decode_pools"]]
    handled = 0
    tot = 0.0
    cnt = 0
    n_local = 0
    n_pick = 0
    counts = {}
    while not env.done:
        if obs is None:
            env.step(0)
            obs = env.peek_observation()
            continue
        mask = structural_mask(env, obs)
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            env.step(0)
            obs = env.peek_observation()
            continue
        feats = _apply_drop(build_bandit_features(env, obs))[valid]
        if force:
            # 强制策略探针（oracle 上界分析用）：不看模型打分
            if force == "local":
                cand = [int(s) for s in valid if s < len(pairs) and is_local_pair(*pairs[s])]
            elif force == "cross":
                cand = [int(s) for s in valid if s < len(pairs) and not is_local_pair(*pairs[s])]
            elif force == "weak":          # 固定选 P3->D3（slot 8）
                cand = [int(s) for s in valid if int(s) == 8]
            elif force == "sample":        # 按模型 softmax 概率采样（而非 argmax）
                lg = model.score(feats).astype(np.float64)
                pr = np.exp(lg - lg.max())
                pr = pr / pr.sum()
                cand = [int(valid[int(rng_p.choice(len(valid), p=pr))])]
            elif force.startswith("f_") or force == "eff":
                # 单特征策略：直接用某一维特征排序选候选（诊断健康度是否够用）
                col = {"f_p": 8, "f_d": 9, "f_net": 10}.get(force)
                if col is None:                       # f_eff = 两侧有效剩余算力取瓶颈
                    # p_health / d_health 是"健康度"（1=完全空闲），故剩余能力 = 标称 × 健康度
                    pr = np.exp(feats[:, 2]) * np.clip(feats[:, 8], 0, 1)
                    dr = np.exp(feats[:, 3]) * np.clip(feats[:, 9], 0, 1)
                    score = np.minimum(pr, dr)
                    cand = [int(valid[int(np.argmax(score))])]
                else:
                    sign = 1.0 if col == 10 else -1.0   # net_health 越大越好，其余越小越好
                    cand = [int(valid[int(np.argmax(sign * feats[:, col]))])]
            else:
                cand = [int(s) for s in valid]
            if not cand:
                cand = [int(s) for s in valid]
            slot = int(cand[int(rng_p.integers(0, len(cand)))])
        elif random_pick:
            # 均匀随机基线：完全不看模型打分，用于给出"瞎选"的参照水平
            slot = int(valid[int(rng_p.integers(0, len(valid)))])
        else:
            slot = int(valid[int(np.argmax(model.score(feats)))])
        counts[slot] = counts.get(slot, 0) + 1
        if slot < len(pairs) and is_local_pair(*pairs[slot]):
            n_local += 1
        n_pick += 1
        obs = env.step(slot).observation
        n_done = len(env.decode_completions)
        if n_done > handled:
            for k in list(env.decode_completions.keys())[handled:]:
                arrival, prompt, resp = env.request_by_id[k]
                r, _t, _p = reward_of(arrival, prompt, resp,
                                      env.decode_completions[k],
                                      env.prefill_completions.get(k))
                tot += r
                cnt += 1
            handled = n_done
    out = {"r": tot / cnt if cnt else float("nan"), "n": cnt,
           "local_frac": n_local / max(n_pick, 1), "slots": counts}
    try:                                    # 附加 SLO / 延迟 / 吞吐指标（失败不影响主结果）
        from simulator_v5.env.lifecycle import build_request_records
        recs = build_request_records(env)
        out["slo"] = float(np.mean([1.0 if x.all_slo_met else 0.0 for x in recs]))
        out["ttft_p50"] = float(np.percentile([x.ttft_ms for x in recs], 50))
        out["ttft_p99"] = float(np.percentile([x.ttft_ms for x in recs], 99))
        out["tpot_p99"] = float(np.percentile([x.tpot_ms for x in recs], 99))
        out["goodput"] = len(recs) / (max(x.e2e_ms for x in recs) / 1000.0)
    except Exception:
        pass
    return out


# ---- 跨世界评估集：固定 12 个世界 ----
# 为什么要跨世界：在固定拓扑上，"最优动作"是个常数，策略几轮就学完，
# 评估曲线必然饱和。只有跨世界平均才能反映"按上下文切换策略"的能力。
# 评估集特意覆盖"弱池实例数反超强池"的情形（w_inst 最大 5）。
def _w(strong, s_inst, w_inst, cross, local, qps, d_strong=None):
    strong = list(strong)
    dstrong = list(d_strong) if d_strong is not None else strong
    p_idx = sorted(strong) + [WEAK_IDX]
    d_idx = sorted(dstrong) + [WEAK_IDX]
    p = {P_NAMES[i]: int(s_inst) for i in strong}
    d = {D_NAMES[i]: int(s_inst) for i in dstrong}
    p[P_NAMES[WEAK_IDX]] = int(w_inst)
    d[D_NAMES[WEAK_IDX]] = int(w_inst)
    return {"prefill_pools": [P_NAMES[i] for i in p_idx],
            "decode_pools": [D_NAMES[i] for i in d_idx],
            "p_inst": p, "d_inst": d,
            "cross": float(cross), "local": float(local), "qps": float(qps),
            "tag": f"{len(p_idx)}Px{len(d_idx)}D s{s_inst}w{w_inst}"}


EVAL_WORLDS = [
    _w([0, 1], 2, 2, 750.0, 20000.0, 20.0),     # 基准（全池）
    _w([0, 1], 1, 10, 10000.0, 20000.0, 40.0),  # 弱池 10 实例 + 机间 10G（跨机可能更优）
    _w([0], 1, 10, 8000.0, 5000.0, 40.0),       # 机内 5G + 弱池 10 实例
    _w([0, 1], 2, 8, 5000.0, 10000.0, 45.0),
    _w([1], 2, 9, 10000.0, 15000.0, 50.0),
    _w([0], 1, 2, 750.0, 20000.0, 15.0),        # 低载（对照：应全选本地）
    _w([1], 2, 5, 1000.0, 12000.0, 50.0),
    _w([0, 1], 2, 2, 2000.0, 10000.0, 50.0),
    _w([0], 1, 10, 3000.0, 5000.0, 30.0),
    _w([0, 1], 2, 6, 7000.0, 8000.0, 40.0),
    _w([1], 1, 10, 9000.0, 5000.0, 45.0),
    _w([0, 1], 1, 4, 1800.0, 11000.0, 35.0),
]


# ---------------------------------------------------------------- 训练世界集
# 为什么要离散化：换拓扑会让奖励整体平移（reward scale shift），要消掉它就必须
# 给每个世界估一个基线；而基线需要该世界被反复访问才能估出来。所以不用"每轮
# 独立随机"，改成固定的世界循环复用 —— 这是 per-world baseline 的前提。
#
# 四个拓扑只变候选数（4 / 6 / 9 / 9），负载率都控制在 ~45%，
# 用于验证"规模变化下都能收敛到同样的水平"。
# QPS 按 prefill 侧总吞吐等比缩放：2x2=(P1+P3)*2≈31146，3x2=(P1+P2+P3)*2≈43896，3x3x1≈21948。
WORLD_SET = [
    # T0 最小规模：2 Prefill x 2 Decode = 4 个候选
    _w([0], 2, 2, 750.0, 20000.0, 16.0),
    # T1 非方阵：3 Prefill x 2 Decode = 6 个候选
    _w([0, 1], 2, 2, 750.0, 20000.0, 19.0, d_strong=[0]),
    # T2 标准：3x3 = 9 个候选
    _w([0, 1], 2, 2, 750.0, 20000.0, 22.0),
    # T3 半容量：3x3 每池 1 实例 = 9 个候选（候选数同 T2，容量减半）
    _w([0, 1], 1, 1, 750.0, 20000.0, 11.0),
]
N_WORLD = len(WORLD_SET)


def run_eval_suite(model, base_cfg, limit, seed, random_pick: bool = False):
    """在 WORLD_SET 上评估，返回跨世界均值 + 逐世界明细。"""
    rows = []
    for w in WORLD_SET:
        r = run_probe(model, base_cfg, limit, seed, w, random_pick=random_pick)
        r.update({"tag": w["tag"], "qps": w["qps"],
                  "cross": w["cross"], "local": w["local"]})
        rows.append(r)
    return {
        "r": float(np.mean([x["r"] for x in rows])),
        "local_frac": float(np.mean([x["local_frac"] for x in rows])),
        "per_world": rows,
    }



def reward_of(arrival_ms, prompt, response, dc, pc):
    ttft = float(getattr(dc, "first_token_ms", 0.0) or 0.0) - float(arrival_ms)
    if ttft <= 0.0:
        ttft = float(getattr(pc, "ttft_ms", 0.0) or 0.0)
    tpot = float(getattr(dc, "tpot_ms", 0.0) or 0.0)
    q = 0.7 * _q(max(ttft, 0.0) / REWARD_SLO_TTFT) + 0.3 * _q(max(tpot, 0.0) / REWARD_SLO_TPOT)
    w = token_weight(float(prompt) + float(response), REF_TOKENS)
    return q * w, ttft, tpot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--qps", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--entropy-coef", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=8, help="每累积多少个已完成请求做一次更新")
    ap.add_argument("--baseline-alpha", type=float, default=0.05)
    ap.add_argument("--out", default="simulator_v5/result/s1_online")
    ap.add_argument("--ckpt-dir", default="simulator_v5/checkpoints_pointwise",
                    help="部署权重目录；每个 episode 同步覆盖 seed<seed>.pt，空字符串=不写")
    # ---- 每轮世界随机化（让"最优动作"随环境变化，而不是常数）----
    ap.add_argument("--randomize", action="store_true",
                    help="课程式世界随机化（由易到难三阶段）")
    ap.add_argument("--world-seed", type=int, default=None, help="世界采样种子，缺省同 --seed")
    ap.add_argument("--stage1-eps", type=int, default=30, help="阶段1（固定简单世界）轮数")
    ap.add_argument("--stage2-eps", type=int, default=80, help="阶段2（加带宽/QPS）轮数")
    # ---- ε 混合退火（探索 → 利用）----
    ap.add_argument("--eps-start", type=float, default=0.0, help="首轮探索率；0=关闭 ε 混合")
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--eps-decay", type=int, default=200,
                    help="ε 从 start 线性降到 end 所经历的轮数")
    ap.add_argument("--eps-hold", type=int, default=50,
                    help="前 N 轮只走前半段退火（start → 中点），对应'先探索'阶段")
    # ---- 固定探针评估 ----
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--probe-limit", type=int, default=300)
    ap.add_argument("--probe-qps", type=float, default=20.0)
    # 只测随机基线（用与训练相同的 episode 长度，保证口径一致）后退出
    ap.add_argument("--baseline-only", action="store_true")
    # 特征消融：逗号分隔的列索引（0 起），训练时直接删除这些列
    ap.add_argument("--drop-feats", default=None, help="例：'5,6,7' 去掉匹配三维")    # ---- 数据集抽段：每轮从大池里随机抽 limit 条，而不是固定重放前 1000 条 ----
    ap.add_argument("--dataset", default=None, help="覆盖 CONFIG['dataset']")
    ap.add_argument("--pool-limit", type=int, default=None, help="可抽样的请求总池大小")
    ap.add_argument("--resample", action="store_true",
                    help="每轮用不同 shuffle_seed 从大池抽 limit 条（每轮都是新数据）")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    out = Path(args.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    jsonl = (out / "logs" / f"run_seed{args.seed}.jsonl").open("w", encoding="utf-8")
    probe_jsonl = (out / "logs" / f"probe_seed{args.seed}.jsonl").open("w", encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.default_rng(args.seed)
    rng = np.random.default_rng(args.seed)
    wrng = np.random.default_rng(args.world_seed if args.world_seed is not None else args.seed + 9000)
    global _DROP_COLS
    _DROP_COLS = [int(x) for x in (args.drop_feats or "").split(",") if x.strip()]
    if _DROP_COLS:
        print(f"[ablation] 删除特征列 {_DROP_COLS}，输入维度 {BANDIT_FEATURE_DIM - len(_DROP_COLS)}",
              flush=True)
    model = PointwiseBanditScorer(
        feat_dim=BANDIT_FEATURE_DIM - len(_DROP_COLS), hidden=CONFIG["hidden"]).to("cuda")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    base_cfg = dict(CONFIG)
    base_cfg["cross_bandwidth_mbps"] = 750.0
    base_cfg["local_bandwidth_mbps"] = 20000.0
    if args.dataset:
        base_cfg["dataset"] = args.dataset
    if args.pool_limit:
        base_cfg["dataset_pool_limit"] = args.pool_limit

    # per-world baseline：每个世界维护独立的 (均值, 方差)。
    # 换拓扑会让奖励整体平移，用全局 baseline 时这个平移会污染梯度；
    # 按世界分桶后 adv = (r - b_w) / sd_w 只反映"该世界内选得好不好"。
    b_w: dict = {}
    v_w: dict = {}
    # 训练前先评估一次：这条曲线需要一个真实的"未训练"起点
    if args.probe_every > 0:
        # 均匀随机基线（ep=-2）：完全不看特征的"瞎选"，作为各拓扑曲线上的参照水平
        rnd = run_eval_suite(model, base_cfg,
                             args.limit if args.baseline_only else args.probe_limit,
                             args.seed, random_pick=True)
        rnd.update({"ep": -2, "eps": 1.0})
        probe_jsonl.write(json.dumps(rnd) + "\n")
        probe_jsonl.flush()
        print("[baseline random] " + " ".join(
            f"{x['tag']}@qps{x['qps']:.0f}={x['r']:+.3f}" for x in rnd["per_world"]), flush=True)
        if args.baseline_only:
            (out / "random_baseline.json").write_text(
                json.dumps(rnd, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[baseline-only] -> {out / 'random_baseline.json'}", flush=True)
            return
        ev0 = run_eval_suite(model, base_cfg, args.probe_limit, args.seed)
        ev0.update({"ep": -1, "eps": 0.0})
        probe_jsonl.write(json.dumps(ev0) + "\n")
        probe_jsonl.flush()
        print(f"[eval 未训练] 跨世界={ev0['r']:+.4f} "
              f"平均本地={100*ev0['local_frac']:.1f}%", flush=True)
    for ep in range(args.episodes):
        # ---- 每轮世界：随机化时让"最优动作"随环境变化，而不是常数 ----
        if args.randomize:
            world = sample_world(ep, wrng, args.stage1_eps, args.stage2_eps)
        else:
            world = {"prefill_pools": list(P_NAMES), "decode_pools": list(D_NAMES),
                     "p_inst": {n: 2 for n in P_NAMES},
                     "d_inst": {n: 2 for n in D_NAMES},
                     "cross": 750.0, "local": 20000.0, "qps": args.qps, "tag": "fixed"}
        cfg = dict(base_cfg)
        cfg["cross_bandwidth_mbps"] = world["cross"]
        cfg["local_bandwidth_mbps"] = world["local"]
        # 每轮换一份请求：从大池里按 shuffle_seed 重新抽 limit 条
        if args.resample:
            cfg["shuffle_seed"] = args.seed * 100000 + ep
        qps = world["qps"] if args.randomize else args.qps
        pairs = [(p, d) for p in world["prefill_pools"] for d in world["decode_pools"]]
        eps_now = eps_at(ep, args.eps_start, args.eps_end, args.eps_decay, args.eps_hold)
        # 世界标识：tag 会重复（不同 world 可能同名不同带宽），所以带上参数一起做 key
        wkey = (world["tag"], float(world["cross"]), float(world["local"]), float(world["qps"]))

        env_args = build_env_args(args.limit, qps, cfg, args.seed + ep, world)
        env = BanditEnv()
        obs = env.reset(seed=args.seed + ep, args=env_args)
        pending = {}          # request_id -> (feats, action_idx, pi, rid)
        buf = []              # 待更新的已完成转移
        handled = 0           # 已处理的完成数（decode_completions 是插入有序的）
        r_hist = deque(maxlen=200)
        step = 0
        n_local_pick = 0
        loss_marks = []
        while not env.done:
            if obs is None:
                env.step(0)
                obs = env.peek_observation()
                continue
            mask = structural_mask(env, obs)
            valid = np.flatnonzero(mask)
            if len(valid) == 0:
                env.step(0)
                obs = env.peek_observation()
                continue
            feats = _apply_drop(build_bandit_features(env, obs))[valid]
            logits = model.score(feats)
            z = np.exp(logits - logits.max())
            pi_raw = z / z.sum()
            # ε 混合：pi = (1-ε)·softmax + ε·均匀。ε 只在有效候选内混合，
            # 探索永不归零，避免 ε→0 时策略退化成 argmax 后锁死。
            if eps_now > 0.0:
                pi = (1.0 - eps_now) * pi_raw + eps_now / len(pi_raw)
            else:
                pi = pi_raw
            a = int(rng.choice(len(valid), p=pi))
            # 重要性权重：动作按混合策略 μ 采样，但目标是优化 π。
            # 不加这一步时，ε 越高随机动作的方差越占主导，梯度互相抵消
            # （实测 ε≈0.36 时 10 轮评估值完全不变 = 学不动）。
            w_imp = float(np.clip(pi_raw[a] / max(pi[a], 1e-8), 0.0, 10.0))
            slot = int(valid[a])
            if slot < len(pairs) and is_local_pair(*pairs[slot]):
                n_local_pick += 1
            rid = (obs.current_request or {}).get("request_id")
            pending[rid] = (feats, a, pi_raw, w_imp)
            obs = env.step(slot).observation
            step += 1

            # 回填已完成请求的奖励
            n_done = len(env.decode_completions)
            new_r, new_adv = None, None
            step_rewards = []
            if n_done > handled:
                keys = list(env.decode_completions.keys())[handled:]
                handled = n_done
                for k in keys:
                    rec = pending.pop(k, None)
                    if rec is None:
                        continue
                    arrival, prompt, resp = env.request_by_id[k]
                    dc = env.decode_completions[k]
                    pc = env.prefill_completions.get(k)
                    r, _ttft, _tpot = reward_of(arrival, prompt, resp, dc, pc)
                    b = float(b_w.get(wkey, 0.0))
                    sd = float(np.sqrt(max(v_w.get(wkey, 1.0), 1e-8)))
                    adv = (r - b) / sd
                    buf.append((rec[0], rec[1], rec[2], adv * rec[3]))
                    step_rewards.append(r)
                    new_r, new_adv = r, adv
                # baseline 每「步」更新一次（同一步内可能完成多个请求，
                # 若逐个更新会让 EMA 在一瞬间被这一批请求的均值替换掉）
                m = float(np.mean(step_rewards))
                b_old = b_w.get(wkey)
                b_new = m if b_old is None else \
                    (1 - args.baseline_alpha) * b_old + args.baseline_alpha * m
                dev = m - b_new
                v_w[wkey] = dev * dev if wkey not in v_w else \
                    (1 - args.baseline_alpha) * v_w[wkey] + args.baseline_alpha * dev * dev
                b_w[wkey] = b_new
                r_hist.extend(step_rewards)

            loss_val = None
            if len(buf) >= args.batch:
                opt.zero_grad()
                total = 0.0
                for feats_i, a_i, pi_i, adv_i in buf:
                    lg = model(torch.from_numpy(feats_i).to(next(model.parameters()).device))
                    logp = torch.log_softmax(lg, dim=0)
                    ent = -(torch.exp(logp) * logp).sum()
                    ent_norm = ent / np.log(max(len(feats_i), 2))
                    total = total + (-float(adv_i) * logp[a_i] - args.entropy_coef * ent_norm)
                loss = total / len(buf)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_val = float(loss.detach().cpu())
                loss_marks.append(loss_val)
                buf.clear()

            jsonl.write(json.dumps({
                "ep": ep, "step": step, "n_valid": int(len(valid)),
                "n_done": len(step_rewards),
                "r_step": float(np.mean(step_rewards)) if step_rewards else None,
                "r_done": new_r, "r_ma": float(np.mean(r_hist)) if r_hist else None,
                "adv": new_adv, "loss": loss_val,
                "b_ema": b_w.get(wkey), "ent": float(-(pi * np.log(pi + 1e-12)).sum() / np.log(max(len(pi), 2))),
                "eps": eps_now, "slot": slot,
                "is_local": bool(is_local_pair(*pairs[slot]) if slot < len(pairs) else False),
                "world": world["tag"],
                "w_inst": int(sum((world.get("p_inst") or {}).values())),
                "w_cross": world["cross"], "w_qps": qps, "w_npools": len(pairs),
            }) + "\n")

        jsonl.flush()
        save_checkpoint(model, out / f"latest_seed{args.seed}.pt")
        if args.ckpt_dir:
            # 部署目录：主系统 pointwise 调度器直接从这里加载
            deploy_dir = Path(args.ckpt_dir)
            deploy_dir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(model, deploy_dir / f"seed{args.seed}.pt")
        rm = float(np.mean(r_hist)) if r_hist else float("nan")
        lf = n_local_pick / max(step, 1)
        print(f"[ep {ep:03d}] {world['tag']} qps={qps:>4.0f} cross={world['cross']:>6.0f} "
              f"eps={eps_now:.2f} steps={step} 完成={handled} r_ma={rm:+.4f} "
              f"本地={100*lf:>5.1f}% loss={np.mean(loss_marks) if loss_marks else float('nan'):+.4f}",
              flush=True)

        if args.probe_every > 0 and (ep + 1) % args.probe_every == 0:
            ev = run_eval_suite(model, base_cfg, args.probe_limit, args.seed)
            ev.update({"ep": ep, "eps": eps_now})
            probe_jsonl.write(json.dumps(ev) + "\n")
            probe_jsonl.flush()
            ref = ev["per_world"][0]      # 第 1 个世界 = T0 基准
            print(f"    [eval ep{ep:03d}] 跨世界={ev['r']:+.4f} "
                  f"[T0={ref['r']:+.4f}", flush=True)

    jsonl.close()
    probe_jsonl.close()
    print(f"写出 {out}/logs/run_seed{args.seed}.jsonl")


if __name__ == "__main__":
    main()
