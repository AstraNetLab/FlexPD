"""离线反事实数据集：采集与训练。

背景：在线 bandit 训练每个决策只有 1 个动作有监督标签（其余 8 个动作的真实
回报未知），样本效率很低。这个脚本利用仿真器可 clone 的特性，在抽样的决策点
上把 9 个配对**各真的跑一遍**，得到全标签 (s, a, r) 数据集，再离线回归。

train_pairwise.py 的在线训练路径完全不动，两种方式可随时切换。

用法（仓库根目录 E:\\FILES\\SDN\\MyProject 下）：

    # 1) 只采集数据集
    python -m simulator_v5.rl.training.train_counterfactual --mode collect

    # 2) 只做离线训练（需要先有数据集）
    python -m simulator_v5.rl.training.train_counterfactual --mode train

    # 3) 采集 + 训练一条龙
    python -m simulator_v5.rl.training.train_counterfactual --mode both

    # 也可以直接跑脚本
    python simulator\\controller\\train_counterfactual.py --mode both

离线训练产出的权重默认写到 simulator/checkpoints_cf/，不覆盖在线训练的
simulator/checkpoints/latest.pt；对比时记得传 --model-path。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# 允许 `python simulator/controller/train_counterfactual.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulator_v5.env.simulator import PAIRS, BanditEnv  # type: ignore
    from simulator_v5.rl.training.train_pairwise import (  # type: ignore
        CONFIG as PAIRWISE_CONFIG,
        evaluate, greedy_action, make_env_args, reference_tokens, resolve_reward_fn,
    )
    from simulator_v5.rl.training.train_pso_supervised import pso_teacher_action  # type: ignore
else:
    from ...env.simulator import PAIRS, BanditEnv
    from .train_pairwise import (
        CONFIG as PAIRWISE_CONFIG,
        evaluate, greedy_action, make_env_args, reference_tokens, resolve_reward_fn,
    )
    from .train_pso_supervised import pso_teacher_action


_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "checkpoints_cf"

CONFIG = {
    # ---- 采集 ----
    # 采集分布必须与在线训练的真实工作负载一致（qps 50/60/70、limit 1000），
    # 否则离线数据集里 P/D 池压力与在线训练不一致，学到的排序边界会失真。
    "collect_episodes": 30,
    "collect_limit": 1000,
    "train_qps_range": (50.0, 70.0),      # 与在线训练 CONFIG["train_qps"] 同区间
    # 指定 qps 列表后按 episode 轮换取值（覆盖 train_qps_range）；None 表示从区间均匀随机抽
    "collect_qps": [50.0, 60.0, 70.0],
    "sample_every": 4,                    # 每 k 个决策采集一次（1000 决策点 → 250 个样本）
    "behavior_eps": 0.3,                  # 采集时的探索率，保证 9 个动作都有覆盖
    # 采集时的行为策略列表，每个 episode 轮换；用于覆盖不同状态分布。
    # 可选: pso / model / round_robin / random；默认 pso（不调用神经网络，采集快）
    "behaviors": ["pso"],
    "max_rollout_steps": 1500,            # rollout 上限，应 >= collect_limit
    "dataset": str(_DEFAULT_DIR / "cf_dataset.npz"),

    # ---- 离线训练 ----
    "epochs": 500,
    "batch_size": 256,
    "lr": 3e-4,
    "hidden": 128,
    "state_dim": 7,
    "pair_dim": 6,
    "eval_limit": 1000,
    "eval_qps": {"main": 60, "low": 10},
    "eval_every": 10,
    "eval_episodes": 1,
    # pointwise：标准化奖励的 Smooth L1 回归；pairwise：标准 RankNet 偏好排序。
    "train_objective": "pointwise",
    # 原始奖励差绝对值不超过该阈值时视为平局，不构造偏好 pair。
    "pairwise_tie_threshold": 1e-6,
    # 可选的兼容预训练权重；只加载模型参数，优化器始终重新创建。
    "init_model": None,

    # ---- 通用 ----
    "seed": 42,
    "reward_mode": "legacy",                 # legacy / goodput；采集、训练与评估统一使用
    "device": "cuda",
    "log_csv": str(_DEFAULT_DIR / "train_log_cf.csv"),
    "checkpoint_dir": str(_DEFAULT_DIR),
    "mode": "both",
}


def _deps():
    """延迟导入 torch 相关依赖。"""
    if __package__ in (None, ""):
        from simulator_v5.rl.agents.ddqn import (  # type: ignore
            PairwiseScorer, load_checkpoint, resolve_checkpoint_path, save_checkpoint,
        )
    else:
        from ..agents.ddqn import (
            PairwiseScorer, load_checkpoint, resolve_checkpoint_path, save_checkpoint,
        )
    return PairwiseScorer, save_checkpoint, load_checkpoint, resolve_checkpoint_path


def _find_record(records, request_id):
    for record in records:
        if record.request_id == request_id:
            return record
    return None


def _behavior_action(obs, model, device, eps: float) -> int:
    valid = np.flatnonzero(obs.mask)
    if model is None:
        return int(np.random.choice(valid))
    if eps > 0 and np.random.rand() < eps:
        return int(np.random.choice(valid))
    return greedy_action(model, obs, 0.0, device)


def _behavior_action_multi(obs, model, device, behavior: str, rr_counter: int, env=None) -> tuple[int, int]:
    """按 behavior 类型选择动作，返回 (action, 新的 rr_counter)。

    - pso:  用 PSO 教师动作（与预训练一致，不调用神经网络）
    - round_robin: 在有效动作上轮询
    - random: 在有效动作上均匀随机
    - model:  用加载的模型做 ε-greedy
    """
    valid = np.flatnonzero(obs.mask)
    if behavior == "pso":
        return pso_teacher_action(env, obs), rr_counter
    if behavior == "round_robin":
        return int(valid[rr_counter % len(valid)]), rr_counter + 1
    if behavior == "random":
        return int(np.random.choice(valid)), rr_counter
    # 默认 model
    return _behavior_action(obs, model, device, 0.0), rr_counter


def _rollout_reward(env, obs, action, request_id, ref_tokens, reward_fn):
    """在决策点复制环境并执行 action，滚到该请求完成后按所选口径计算奖励。

    后续决策统一用 PSO 教师动作，不调用神经网络，保证采集速度和奖励口径一致。
    返回 (reward, raw_metrics)；raw_metrics 用于离线重算任意奖励函数。
    """
    sub = env.clone()
    result = sub.step(action)
    record = _find_record(result.completed, request_id)
    steps = 0
    max_steps = 1500
    while record is None and not sub.done and steps < max_steps:
        next_obs = sub.peek_observation()
        if next_obs is not None and next_obs.current_request is not None:
            next_action = pso_teacher_action(sub, next_obs)
        else:
            next_action = 0
        result = sub.step(next_action)
        record = _find_record(result.completed, request_id)
        steps += 1
    if record is None:
        nan = float("nan")
        return nan, {
            "ttft_ms": nan, "tpot_ms": nan, "e2e_ms": nan,
            "slo_ttft_ms": nan, "slo_tpot_ms": nan, "slo_e2e_ms": nan,
            "prompt_tokens": 0, "response_tokens": 0,
        }
    metrics = {
        "ttft_ms": float(record.ttft_ms),
        "tpot_ms": float(record.tpot_ms),
        "e2e_ms": float(record.e2e_ms),
        "slo_ttft_ms": float(record.slo_ttft_ms),
        "slo_tpot_ms": float(record.slo_tpot_ms),
        "slo_e2e_ms": float(record.slo_e2e_ms),
        "prompt_tokens": int(record.prompt_tokens),
        "response_tokens": int(record.response_tokens),
    }
    return reward_fn(record, ref_tokens), metrics


# ============================================================================
# 采集
# ============================================================================

def collect(config: dict, device: str) -> Path:
    _scorer, _save, load_checkpoint, resolve_checkpoint_path = _deps()
    reward_fn = resolve_reward_fn(config.get("reward_mode", "legacy"))

    model = None
    behaviors = list(config.get("behaviors", ["pso"]))
    # 只有 behavior 包含 model 时才需要加载权重；pso/random/round_robin 都不碰神经网络。
    if "model" in behaviors:
        init_model = config.get("init_model")
        policy_path = Path(init_model) if init_model else resolve_checkpoint_path(None)
        if policy_path.exists():
            model = load_checkpoint(policy_path).to(device)
            print(f"behavior policy: {policy_path.resolve()}")
        else:
            print("behavior policy: 均匀随机（未找到已有权重）")
    else:
        print("behavior policy: 不使用神经网络（pso/random/round_robin）")

    valid_behaviors = {"pso", "model", "round_robin", "random"}
    bad = set(behaviors) - valid_behaviors
    if bad:
        raise SystemExit(f"未知 behavior: {bad}，可选 {sorted(valid_behaviors)}")
    print(f"behaviors={behaviors}（每个 episode 轮换）")

    # qps 调度：指定列表则按 episode 轮换，否则从区间均匀随机抽
    qps_schedule = config.get("collect_qps")
    if qps_schedule:
        qps_schedule = [float(q) for q in qps_schedule]
        if any(q <= 0 for q in qps_schedule):
            raise SystemExit(f"collect_qps 必须全为正数: {qps_schedule}")
        print(f"collect_qps={qps_schedule}（每个 episode 轮换）")
    else:
        qps_schedule = None
        print(f"collect_qps=随机 {config['train_qps_range']}")

    states, feats, masks, rewards, qps_list = [], [], [], [], []
    # 每个动作的原始指标，shape (n_samples, n_actions)，用于离线重算奖励
    raw_metrics_keys = [
        "ttft_ms", "tpot_ms", "e2e_ms",
        "slo_ttft_ms", "slo_tpot_ms", "slo_e2e_ms",
        "prompt_tokens", "response_tokens",
    ]
    raw_metrics = {k: [] for k in raw_metrics_keys}
    reward_mode = config.get("reward_mode", "legacy")
    print(f"reward_mode={reward_mode}（同时保存原始指标，后续可切换 reward_mode 重算）")
    t_start = time.perf_counter()

    for ep in range(config["collect_episodes"]):
        behavior = behaviors[ep % len(behaviors)]
        qps = qps_schedule[ep % len(qps_schedule)] if qps_schedule else float(
            np.random.uniform(*config["train_qps_range"])
        )
        env = BanditEnv()
        obs = env.reset(
            seed=config["seed"] + ep,
            args=make_env_args(config["collect_limit"], qps),
        )
        # 与在线训练口径一致：当前工作负载数据集中位数，token 权重基准
        ref_tokens = reference_tokens(dataset_path=PAIRWISE_CONFIG.get("dataset"))

        ep_t0 = time.perf_counter()
        n_samples = 0
        n_actions = 0
        idx = 0
        rr_counter = 0
        log_every = max(1, config["collect_limit"] // 10)  # 每个 episode 约打印 10 次进度
        while not env.done and obs is not None:
            if idx % config["sample_every"] == 0 and obs.current_request is not None:
                request_id = obs.current_request["request_id"]
                r = np.full(len(PAIRS), np.nan, dtype=np.float32)
                # 每个动作的原始指标，shape (n_actions,)
                per_action_metrics = {k: np.full(len(PAIRS), np.nan, dtype=np.float32) for k in raw_metrics_keys}
                for action in range(len(PAIRS)):
                    if not obs.mask[action]:
                        continue
                    r[action], m = _rollout_reward(
                        env, obs, action, request_id, ref_tokens, reward_fn,
                    )
                    for k in raw_metrics_keys:
                        per_action_metrics[k][action] = m[k]
                if not np.all(np.isnan(r)):
                    states.append(obs.state.copy())
                    feats.append(obs.pair_feats.copy())
                    masks.append(obs.mask.copy())
                    rewards.append(r)
                    qps_list.append(qps)
                    for k in raw_metrics_keys:
                        raw_metrics[k].append(per_action_metrics[k])
                    n_samples += 1
                    n_actions += int(np.sum(~np.isnan(r)))
            # episode 的行为策略只决定访问哪些状态；rollout 内部统一用 PSO 教师做后续决策。
            if behavior == "model":
                step_action = _behavior_action(obs, model, device, config["behavior_eps"])
            else:
                step_action, rr_counter = _behavior_action_multi(
                    obs, model, device, behavior, rr_counter, env,
                )
            obs = env.step(step_action).observation
            idx += 1
            if idx % log_every == 0:
                print(f"  [ep {ep:03d}] 决策 {idx}/{config['collect_limit']} "
                      f"已采样 {n_samples} 标签 {n_actions} | "
                      f"{time.perf_counter() - ep_t0:.1f}s")

        print(f"[collect {ep:03d}] behavior={behavior} qps={qps:.1f} 决策 {idx} 采样 {n_samples} "
              f"标签 {n_actions} | {time.perf_counter() - ep_t0:.1f}s")

    if not states:
        raise SystemExit("没有采集到任何样本，请调小 sample_every 或增大 collect_limit")

    dataset = Path(config["dataset"])
    dataset.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset,
        state=np.asarray(states, dtype=np.float32),
        pair_feats=np.asarray(feats, dtype=np.float32),
        mask=np.asarray(masks, dtype=bool),
        rewards=np.asarray(rewards, dtype=np.float32),
        qps=np.asarray(qps_list, dtype=np.float32),
        reward_mode=np.asarray(reward_mode),
        # 原始指标：换奖励函数时可离线重算，无需重新采集
        raw_ttft_ms=np.asarray(raw_metrics["ttft_ms"], dtype=np.float32),
        raw_tpot_ms=np.asarray(raw_metrics["tpot_ms"], dtype=np.float32),
        raw_e2e_ms=np.asarray(raw_metrics["e2e_ms"], dtype=np.float32),
        raw_slo_ttft_ms=np.asarray(raw_metrics["slo_ttft_ms"], dtype=np.float32),
        raw_slo_tpot_ms=np.asarray(raw_metrics["slo_tpot_ms"], dtype=np.float32),
        raw_slo_e2e_ms=np.asarray(raw_metrics["slo_e2e_ms"], dtype=np.float32),
        raw_prompt_tokens=np.asarray(raw_metrics["prompt_tokens"], dtype=np.int32),
        raw_response_tokens=np.asarray(raw_metrics["response_tokens"], dtype=np.int32),
    )

    reward_arr = np.asarray(rewards, dtype=np.float32)
    valid = ~np.isnan(reward_arr)
    full = np.all(valid, axis=1).sum()
    print(f"\n数据集已保存: {dataset.resolve()}")
    print(f"  决策点 {len(states)}，有效 (s,a) 标签 {int(valid.sum())}，"
          f"9 个动作全标签的决策点 {int(full)}")
    print(f"  平均每点有效动作 {valid.sum() / max(1, len(states)):.2f}，"
          f"采集耗时 {(time.perf_counter() - t_start) / 60:.1f} 分钟")
    return dataset


# ============================================================================
# 离线训练
# ============================================================================

def _build_preference_pairs(mask, rewards, tie_threshold: float):
    """为每个状态构造 i<j 的非平局偏好对，标签 1 表示左侧奖励更高。

    只保存动作索引，不复制 state/pair feature；无效动作及 NaN/Inf 奖励均不参与。
    返回 left/right、pair 有效掩码和偏好标签，形状均为 (样本数, 最大 pair 数)。
    """
    mask = np.asarray(mask, dtype=bool)
    rewards = np.asarray(rewards)
    if mask.shape != rewards.shape or rewards.ndim != 2:
        raise ValueError("mask 与 rewards 必须是形状相同的二维数组")
    if tie_threshold < 0:
        raise ValueError("pairwise_tie_threshold 不能为负数")

    n_samples, n_actions = rewards.shape
    max_pairs = n_actions * (n_actions - 1) // 2
    left = np.zeros((n_samples, max_pairs), dtype=np.int64)
    right = np.zeros((n_samples, max_pairs), dtype=np.int64)
    pair_mask = np.zeros((n_samples, max_pairs), dtype=bool)
    labels = np.zeros((n_samples, max_pairs), dtype=np.float32)
    valid_reward = mask & np.isfinite(rewards)

    for row in range(n_samples):
        pair_idx = 0
        for i in range(n_actions):
            if not valid_reward[row, i]:
                continue
            for j in range(i + 1, n_actions):
                if not valid_reward[row, j]:
                    continue
                diff = float(rewards[row, i] - rewards[row, j])
                if abs(diff) <= tie_threshold:
                    continue
                left[row, pair_idx] = i
                right[row, pair_idx] = j
                labels[row, pair_idx] = 1.0 if diff > 0 else 0.0
                pair_mask[row, pair_idx] = True
                pair_idx += 1
    return left, right, pair_mask, labels


def _ranknet_terms(q, left, right, labels, pair_mask):
    """先索引有效 pair 再相减，避免无效动作的 -inf 产生 NaN。"""
    import torch

    rows, pairs = torch.nonzero(pair_mask, as_tuple=True)
    i = left[rows, pairs]
    j = right[rows, pairs]
    logits = q[rows, i] - q[rows, j]
    return logits, labels[rows, pairs]


def _pairwise_correct(logits, labels):
    """预测方向与偏好一致才正确；logit=0 的 Q 值平局不算正确。"""
    return logits * (labels * 2.0 - 1.0) > 0


def _top1_regret(q, rewards, valid):
    """在有限奖励标签上计算 max(r)-r[argmax(q)]，并返回所选动作。"""
    chosen = q.masked_fill(~valid, float("-inf")).argmax(dim=1)
    best = rewards.masked_fill(~valid, float("-inf")).max(dim=1).values
    picked = rewards.gather(1, chosen.unsqueeze(1)).squeeze(1)
    return best - picked, chosen


def _recompute_rewards(data, mask, reward_fn, ref_tokens):
    """从 NPZ 中的原始指标重算每个动作的奖励，换奖励函数不用重新采集。

    用 SimpleNamespace 包装原始指标，复用 reward_fn 保证与采集时口径一致。
    mask=False 或原始指标为 NaN 的动作，奖励置 NaN。
    """
    from types import SimpleNamespace

    raw_keys = [
        "ttft_ms", "tpot_ms", "e2e_ms",
        "slo_ttft_ms", "slo_tpot_ms", "slo_e2e_ms",
        "prompt_tokens", "response_tokens",
    ]
    raw = {k: data[f"raw_{k}"] for k in raw_keys}
    n_samples, n_actions = mask.shape
    rewards = np.full((n_samples, n_actions), np.nan, dtype=np.float32)
    for s in range(n_samples):
        for a in range(n_actions):
            if not mask[s, a]:
                continue
            if not np.isfinite(raw["ttft_ms"][s, a]):
                continue
            record = SimpleNamespace(
                request_id="",
                ttft_ms=float(raw["ttft_ms"][s, a]),
                tpot_ms=float(raw["tpot_ms"][s, a]),
                e2e_ms=float(raw["e2e_ms"][s, a]),
                slo_ttft_ms=float(raw["slo_ttft_ms"][s, a]),
                slo_tpot_ms=float(raw["slo_tpot_ms"][s, a]),
                slo_e2e_ms=float(raw["slo_e2e_ms"][s, a]),
                prompt_tokens=int(raw["prompt_tokens"][s, a]),
                response_tokens=int(raw["response_tokens"][s, a]),
            )
            rewards[s, a] = reward_fn(record, ref_tokens)
    return rewards


def train_offline(config: dict, device: str) -> Path:
    import torch
    import torch.nn.functional as F

    PairwiseScorer, save_checkpoint, load_checkpoint, _resolve = _deps()

    dataset = Path(config["dataset"])
    if not dataset.exists():
        raise SystemExit(f"找不到数据集: {dataset}\n请先运行 --mode collect")

    objective = config.get("train_objective", "pointwise")
    if objective not in ("pointwise", "pairwise", "classification"):
        raise SystemExit(f"未知 train_objective={objective}，可选 pointwise / pairwise / classification")
    reward_mode = config.get("reward_mode", "legacy")
    reward_fn = resolve_reward_fn(reward_mode)
    ref_tokens = reference_tokens(dataset_path=PAIRWISE_CONFIG.get("dataset"))

    with np.load(dataset) as data:
        state = data["state"]
        feats = data["pair_feats"]
        mask = data["mask"].astype(bool)
        if objective == "classification":
            rewards = None  # classification 不需要 reward
        else:
            has_raw = all(f"raw_{k}" in data.files for k in (
                "ttft_ms", "tpot_ms", "e2e_ms", "slo_ttft_ms", "slo_tpot_ms", "slo_e2e_ms",
                "prompt_tokens", "response_tokens",
            ))
            if has_raw:
                rewards = _recompute_rewards(data, mask, reward_fn, ref_tokens)
                print(f"从原始指标重算奖励 reward_mode={reward_mode}")
            else:
                dataset_reward_mode = str(data["reward_mode"].item()) if "reward_mode" in data.files else "legacy"
                if dataset_reward_mode != reward_mode:
                    raise SystemExit(
                        f"数据集奖励口径为 {dataset_reward_mode}，当前 reward_mode={reward_mode}；"
                        "旧数据集不含原始指标，请重新采集"
                    )
                rewards = data["rewards"]

    valid = mask & np.isfinite(rewards)
    n_samples = int(state.shape[0])
    if n_samples == 0:
        raise SystemExit("数据集为空")
    if state.shape[1] != config["state_dim"] or feats.shape[2] != config["pair_dim"]:
        raise SystemExit(
            f"数据集特征维度不符: state={state.shape}, pair_feats={feats.shape}，"
            f"当前 v7 口径为 state_dim={config['state_dim']}, pair_dim={config['pair_dim']}；"
            "旧数据集请重新执行 --mode collect"
        )
    if not valid.any():
        raise SystemExit("数据集没有 mask 有效且奖励有限的标签")

    left, right, preference_mask, preference_labels = _build_preference_pairs(
        mask, rewards, config.get("pairwise_tie_threshold", 1e-6),
    )
    total_pairs = int(preference_mask.sum())
    if objective == "pairwise" and total_pairs == 0:
        raise SystemExit("数据集中没有非平局有效 pair，无法执行 Pairwise 训练")

    mu = float(np.mean(rewards[valid]))
    sd = float(np.std(rewards[valid]) + 1e-8)
    print(f"dataset: {dataset.resolve()} reward_mode={reward_mode} objective={objective}")
    print(f"  决策点 {n_samples}，有效标签 {int(valid.sum())}，"
          f"平均每点 {valid.sum() / n_samples:.2f} 个动作，非平局 pair {total_pairs}")
    normalization = "训练时做全局标准化" if objective == "pointwise" else "Pairwise 只使用原始奖励的相对顺序"
    print(f"  奖励均值 {mu:+.3f}，标准差 {sd:.3f}（{normalization}）")

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    init_model = config.get("init_model")
    if init_model is not None:
        model = load_checkpoint(Path(init_model), map_location="cpu")
        expected = (config["state_dim"], config["pair_dim"], config["hidden"])
        actual = (model.state_dim, model.pair_dim, model.hidden)
        if actual != expected:
            raise SystemExit(
                f"初始化权重结构 {actual} 与当前配置 {expected} 不一致，"
                "请调整 state_dim / pair_dim / hidden"
            )
        model = model.to(device)
        print(f"初始化权重: {Path(init_model).resolve()}（优化器重新创建）")
    else:
        model = PairwiseScorer(
            state_dim=config["state_dim"], pair_dim=config["pair_dim"], hidden=config["hidden"],
        ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])

    S = torch.from_numpy(state).to(device)
    Pf = torch.from_numpy(feats).to(device)
    Mk = torch.from_numpy(valid).to(device)
    R = torch.from_numpy(rewards.astype(np.float32)).to(device)
    target = np.where(valid, (rewards - mu) / sd, 0.0).astype(np.float32)
    T = torch.from_numpy(target).to(device)
    action_mask = torch.from_numpy(mask).to(device)
    L = torch.from_numpy(left).to(device)
    Rgt = torch.from_numpy(right).to(device)
    Pm = torch.from_numpy(preference_mask).to(device)
    Py = torch.from_numpy(preference_labels).to(device)

    eval_config = {
        "limit": config["eval_limit"],
        "qps": config["eval_qps"]["main"],
        "device": device,
        "eval_episodes": config["eval_episodes"],
        "reward_mode": reward_mode,
        # 评估必须与采集/在线训练使用同一工作负载池
        "dataset": PAIRWISE_CONFIG.get("dataset"),
        "dataset_pool_limit": PAIRWISE_CONFIG.get("dataset_pool_limit"),
    }
    ckpt_dir = Path(config["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(config["log_csv"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    # 原有列保持不动，新诊断列只追加到末尾，兼容 analyze_training.py。
    writer.writerow(["episode", "step", "epsilon", "loss", "mean_reward",
                     "buffer_size", "eval_all_slo", "eval_goodput", "eval_ttft_p99",
                     "episode_sec", "sim_sec", "eval_reward",
                     "qps", "eval_all_slo_low", "eval_goodput_low", "eval_reward_low",
                     "train_objective", "pair_count", "pairwise_accuracy", "top1_regret"])

    best_slo = -1.0  # 跟踪评估期间最好的 all_slo

    for epoch in range(config["epochs"]):
        ep_t0 = time.perf_counter()
        model.train()
        perm = np.random.permutation(n_samples)
        loss_total = 0.0
        loss_weight = 0
        picked = []
        pair_seen = 0
        pair_correct = 0
        regret_sum = 0.0
        regret_count = 0
        for start in range(0, n_samples, config["batch_size"]):
            idx = perm[start:start + config["batch_size"]]
            b_idx = torch.from_numpy(idx).to(device)
            q = model(S[b_idx], Pf[b_idx], action_mask[b_idx])
            b_valid = Mk[b_idx]
            if not bool(b_valid.any()):
                continue
            logits, preferences = _ranknet_terms(
                q, L[b_idx], Rgt[b_idx], Py[b_idx], Pm[b_idx],
            )

            loss = None
            current_weight = 0
            if objective == "pointwise":
                loss = F.smooth_l1_loss(q[b_valid], T[b_idx][b_valid])
                current_weight = 1  # 保持原有“各 batch 损失等权”的日志口径
            elif logits.numel() > 0:
                # 标准 RankNet：P(i 优于 j)=sigmoid(Q_i-Q_j)，所有非平局 pair 等权。
                loss = F.binary_cross_entropy_with_logits(logits, preferences)
                current_weight = int(logits.numel())

            # 没有非平局 pair 的 Pairwise batch 不做反向传播，也不更新参数。
            if loss is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_total += float(loss.item()) * current_weight
                loss_weight += current_weight

            pair_seen += int(logits.numel())
            if logits.numel() > 0:
                pair_correct += int(_pairwise_correct(logits.detach(), preferences).sum().item())
            # 诊断策略回报和 regret 时排除无有效奖励的动作，不能直接用原 q.argmax。
            regrets, chosen = _top1_regret(q.detach(), R[b_idx], b_valid)
            regret_sum += float(regrets.sum().item())
            regret_count += int(regrets.numel())
            picked.append(float(T[b_idx].gather(1, chosen.unsqueeze(1)).mean().item()))

        mean_loss = loss_total / loss_weight if loss_weight else float("nan")
        mean_picked = float(np.mean(picked)) if picked else float("nan")
        pairwise_accuracy = pair_correct / pair_seen if pair_seen else float("nan")
        top1_regret = regret_sum / regret_count if regret_count else float("nan")

        do_eval = epoch % config["eval_every"] == 0 or epoch == config["epochs"] - 1
        main = low = None
        if do_eval:
            model.eval()
            main = evaluate(model, eval_config, config["eval_episodes"],
                            qps=config["eval_qps"]["main"])
            low = evaluate(model, eval_config, config["eval_episodes"],
                           qps=config["eval_qps"]["low"])
            print(f"[ep {epoch:03d}] loss={mean_loss:.4f} "
                  f"policy_r={mean_picked:+.3f} pair_n={pair_seen} "
                  f"pair_acc={pairwise_accuracy:.4f} top1_regret={top1_regret:.4f} "
                  f"slo@{config['eval_qps']['main']:.0f}={main['all_slo']:.4f} "
                  f"slo@{config['eval_qps']['low']:.0f}={low['all_slo']:.4f} "
                  f"goodput={main['goodput']:.1f} reward={main['reward']:+.3f} "
                  f"| {time.perf_counter() - ep_t0:.1f}s")
        else:
            # 非评估 epoch 也打印一行，避免长时间无输出。
            print(f"[ep {epoch:03d}] loss={mean_loss:.4f} "
                  f"policy_r={mean_picked:+.3f} pair_n={pair_seen} "
                  f"pair_acc={pairwise_accuracy:.4f} top1_regret={top1_regret:.4f} "
                  f"| {time.perf_counter() - ep_t0:.1f}s")

        writer.writerow([
            epoch, int(valid.sum()), 0.0, f"{mean_loss:.5f}", f"{mean_picked:.4f}",
            n_samples,
            main["all_slo"] if main else "",
            main["goodput"] if main else "",
            main["ttft_p99"] if main else "",
            f"{time.perf_counter() - ep_t0:.2f}", "",
            main["reward"] if main else "",
            f"{config['eval_qps']['main']:.0f}",
            low["all_slo"] if low else "",
            low["goodput"] if low else "",
            low["reward"] if low else "",
            objective, pair_seen, f"{pairwise_accuracy:.5f}", f"{top1_regret:.5f}",
        ])
        log_file.flush()
        save_checkpoint(model, ckpt_dir / "latest.pt")
        if do_eval and main and main["all_slo"] > best_slo:
            best_slo = main["all_slo"]
            save_checkpoint(model, ckpt_dir / "best.pt")
            print(f"  -> 新 best.pt (all_slo={best_slo:.4f})")

    log_file.close()

    # 训练完自动画图
    try:
        from ..analysis.analyze_training import plot_curves
        plot_curves(log_path, ckpt_dir / "curves.png")
    except ImportError:
        try:
            from simulator_v5.rl.analysis.analyze_training import plot_curves  # type: ignore
            plot_curves(log_path, ckpt_dir / "curves.png")
        except Exception as exc:
            print(f"训练曲线绘制跳过: {exc}")
    except Exception as exc:
        print(f"训练曲线绘制跳过: {exc}")

    print(f"\n离线训练完成。权重 -> {ckpt_dir.resolve()}")
    print(f"  latest.pt: 最后一个 epoch")
    print(f"  best.pt  : eval all_slo 最高 ({best_slo:.4f})")
    return ckpt_dir / "latest.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="离线反事实数据集采集与训练")
    parser.add_argument("--mode", choices=["collect", "train", "both"], default=CONFIG["mode"])
    parser.add_argument("--device", default=None, help="覆盖 CONFIG 的 device，如 cpu / cuda")
    parser.add_argument("--dataset", type=Path, default=Path(CONFIG["dataset"]))
    parser.add_argument("--collect-episodes", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-objective", choices=["pointwise", "pairwise"],
                        default=CONFIG["train_objective"])
    parser.add_argument("--pairwise-tie-threshold", type=float, default=None)
    parser.add_argument("--init-model", type=Path, default=None)
    parser.add_argument("--behaviors", type=str, default=None,
                        help="逗号分隔的行为策略，如 model,round_robin,random")
    parser.add_argument("--qps", type=str, default=None,
                        help="逗号分隔的 qps 列表，按 episode 轮换，如 5,10,15,20,25,30,35")
    parser.add_argument("--reward-mode", type=str, default=None,
                        choices=["legacy", "goodput", "goodput_slo", "goodput_slo_smooth"],
                        help="奖励函数口径")
    args = parser.parse_args()

    if args.device:
        CONFIG["device"] = args.device
    CONFIG["dataset"] = str(args.dataset)
    CONFIG["train_objective"] = args.train_objective
    if args.reward_mode:
        CONFIG["reward_mode"] = args.reward_mode
    if args.collect_episodes is not None:
        CONFIG["collect_episodes"] = args.collect_episodes
    if args.sample_every is not None:
        CONFIG["sample_every"] = args.sample_every
    if args.epochs is not None:
        CONFIG["epochs"] = args.epochs
    if args.pairwise_tie_threshold is not None:
        CONFIG["pairwise_tie_threshold"] = args.pairwise_tie_threshold
    if args.init_model is not None:
        CONFIG["init_model"] = str(args.init_model)
    if args.behaviors is not None:
        CONFIG["behaviors"] = [b.strip() for b in args.behaviors.split(",") if b.strip()]
    if args.qps is not None:
        CONFIG["collect_qps"] = [float(q) for q in args.qps.split(",") if q.strip()]

    if args.mode in ("collect", "both"):
        collect(CONFIG, CONFIG["device"])
    if args.mode in ("train", "both"):
        train_offline(CONFIG, CONFIG["device"])


if __name__ == "__main__":
    main()
