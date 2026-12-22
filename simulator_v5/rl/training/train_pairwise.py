"""Pairwise Scorer + Bandit 主训练脚本。

用法（配置在下方 CONFIG 里改，不必传命令行参数）：

    # 方式一：从仓库根目录 E:\\FILES\\SDN\\MyProject 运行
    cd E:\\FILES\\SDN\\MyProject
    python -m simulator_v5.rl.training.train_pairwise --mode train

    # 方式二：直接运行脚本（在任意目录都可以）
    python simulator\\controller\\train_pairwise.py --mode train

注意：不能在 simulator/ 目录里用 `python -m simulator...`，
因为 cwd 不在包名的上一级，Python 找不到顶层包 simulator。

流程：
1. BanditEnv 每个 arrival 是一个决策点
2. ε-greedy 选 (P,D) 配对，二级调度固定 round_robin
3. 请求完成时按 request_id 回填奖励
4. 攒够 batch_size 后做 bandit 回归

奖励函数通过 CONFIG["reward_mode"] 切换：
- "legacy"：token 权重 × 时延质量
- "goodput"：token 权重 × SLO 达标增益
训练、评估和反事实采集均使用同一选择口径。
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

# 允许 `python simulator/controller/train_pairwise.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulator_v5.env.simulator import BanditEnv, PAIRS  # type: ignore
    from simulator_v5.env.topology import DEFAULT_DATASET  # type: ignore
    from simulator_v5.controller.slo_config import SLO_TTFT_MS  # type: ignore
else:
    from ...env.simulator import BanditEnv, PAIRS
    from ...env.topology import DEFAULT_DATASET
    from ...controller.slo_config import SLO_TTFT_MS


DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset" / "data"
DATASETS = {
    "azure": str(DEFAULT_DATASET),
    "burstgpt": str(DATASET_DIR / "BurstGPT_1.csv"),
}


def resolve_dataset(value=None) -> str:
    """解析内置数据集别名或自定义 CSV 路径，并在训练前检查文件是否存在。"""
    if value is None:
        return str(DEFAULT_DATASET)
    text = str(value).strip()
    path = Path(DATASETS.get(text.lower(), text)).expanduser()
    if not path.is_file():
        aliases = " / ".join(DATASETS)
        raise ValueError(f"数据集不存在: {value}；可用别名: {aliases}，或传入 CSV 文件路径")
    return str(path.resolve())


def _torch_deps():
    """延迟导入 torch 依赖：保证 --mode plot 在没有 torch 时也能用。"""
    if __package__ in (None, ""):
        from simulator_v5.rl.agents.ddqn import (  # type: ignore
            PairwiseScorer, default_checkpoint_path, save_checkpoint,
        )
        from simulator_v5.rl.training.replay_buffer import ReplayBuffer  # type: ignore
        from simulator_v5.rl.training.trainer import train_step_bandit  # type: ignore
    else:
        from ..agents.ddqn import PairwiseScorer, default_checkpoint_path, save_checkpoint
        from .replay_buffer import ReplayBuffer
        from .trainer import train_step_bandit
    return PairwiseScorer, default_checkpoint_path, save_checkpoint, ReplayBuffer, train_step_bandit


# ============================================================================
# 全局配置（改这里即可，不需要命令行参数）
# ============================================================================
# 权重固定存到包内 simulator/checkpoints/，与 pairwise_scorer.default_checkpoint_path() 一致，
# 避免"从仓库根目录训练、却要去别处找权重"的路径漂移。
_DEFAULT_CHECKPOINT_DIR = str(Path(__file__).resolve().parents[2] / "checkpoints")

CONFIG = {
    "episodes": 300,
    "limit": 1000,
    "qps": 60,                                    # 兼容字段：--mode eval 默认使用，与 eval_qps.main 一致
    "train_qps": [50, 60, 70],                    # 小 / 中 / 大三个工作点，差别足够大
    "eval_qps": {"main": 60, "low": 10},          # 跟训练区间对齐，跨 episode 可比
    "seed": 42,
    "lr": 3e-4,
    "batch_size": 256,
    "buffer_capacity": 100_000,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_episodes": 200,
    "updates_per_step": 4,
    "hidden": 128,
    # 特征口径 v6：双塔 dueling，5 维 state + 6 维 pair
    "state_dim": 7,
    "pair_dim": 6,
    # 标称链路带宽 / RTT（实机前端显示数值）
    "local_bandwidth_mbps": 20000.0,
    "cross_bandwidth_mbps": 1000.0,
    "local_rtt_ms": 0.05,
    "cross_rtt_ms": 0.2,
    # 数据集：只读前 dataset_pool_limit 行作为候选池（None=全量），再打乱取前 limit 条
    # 当前实验固定用 BurstGPT 前 1000 条，奖励口径与 simulator_v2 一致（legacy）
    "dataset": str(DATASET_DIR / "BurstGPT_1.csv"),
    "dataset_pool_limit": 1000,
    "shuffle_seed": 42,
    # 池子 drop / expand（默认关闭 = 固定 3×3 拓扑）
    "pool_dropout_prob": 0.0,
    "pool_expand_prob": 0.0,
    "min_pools_per_side": 2,
    "reward_mode": "legacy",                      # legacy=旧口径；goodput=v2 与 token goodput 同向
    "reward_normalize": True,
    "eval_every": 10,
    "eval_episodes": 1,
    "device": "cuda",
    "mode": "train",
    "log_csv": "train_log.csv",
    "checkpoint_dir": _DEFAULT_CHECKPOINT_DIR,
}


# ============================================================================
# 奖励
# ============================================================================

# 参考 token 量：全数据集 (prompt + response) token 数的中位数，进程内只算一次
_REF_TOKENS_CACHE: dict = {}


def _dataset_median_tokens(dataset_path) -> float:
    """流式扫描数据集，返回全部请求 (prompt + response) token 数的中位数。"""
    if __package__ in (None, ""):
        from simulator_v5.dataset.readers import read_workload_rows  # type: ignore
    else:
        from ...dataset.readers import read_workload_rows

    totals = [prompt + response for _ts, prompt, response in read_workload_rows(dataset_path)]
    return float(np.median(totals)) if totals else 1.0


def reference_tokens(env=None, dataset_path=None) -> float:
    """指定数据集的全集中位数，固定不变；训练/评估/反事实共用同一尺度。

    env 参数仅为兼容旧调用保留，不参与计算；dataset_path 缺省使用 DEFAULT_DATASET。
    """
    dataset_path = dataset_path or DEFAULT_DATASET
    key = str(dataset_path)
    if key not in _REF_TOKENS_CACHE:
        _REF_TOKENS_CACHE[key] = _dataset_median_tokens(dataset_path)
    return _REF_TOKENS_CACHE[key]


def reward_parts(record, ref_tokens: float):
    """最简线性奖励的两个因子：时延质量、token 权重。

    - worst = max(ttft 比, tpot 比, e2e 比)，SLO 全部从记录里读
    - 达标：quality = 1 - 0.5·worst，落在 [0.5, 1]
    - 超时：quality = 0.5 - (worst-1)，线性下降，下限 -1
    - token_weight = min(3, 服务 token / 全集中位数)
    """
    ttft_ratio = record.ttft_ms / max(record.slo_ttft_ms, 1e-9)
    tpot_ratio = record.tpot_ms / max(record.slo_tpot_ms, 1e-9)
    e2e_ratio = record.e2e_ms / max(record.slo_e2e_ms, 1e-9)
    worst = max(ttft_ratio, tpot_ratio, e2e_ratio)
    if worst <= 1.0:
        quality = 1.0 - 0.5 * worst
    else:
        quality = 0.5 - (worst - 1.0)
    quality = max(-1.0, quality)
    served = float(record.prompt_tokens) + float(record.response_tokens)
    token_weight = min(3.0, served / max(ref_tokens, 1e-9))
    return float(quality), float(token_weight)


def compute_train_reward(record, ref_tokens: float) -> float:
    """训练奖励（legacy）：token 权重 × 时延质量（不再有 ramp / 均衡 / 拥挤 / 平方惩罚）。"""
    quality, token_weight = reward_parts(record, ref_tokens)
    return float(token_weight * quality)


# ---------------------------------------------------------------------------
# 奖励 v2（reward_mode="goodput"）：与 token goodput 直接同向
# ---------------------------------------------------------------------------
# goodput 的定义是「三项 SLO 全部达标的请求的 (prompt+response) token 数 / 时长」。
# 固定 qps、固定请求数时，时长近似不变，所以 goodput ∝ 达标 token 总量。
# 因此单请求奖励直接取「达标 token 数」即可让奖励累加值正比于 goodput：
#   r_i = min(cap, served/ref) × gain_i
#   gain_i = 1.0                     达标
#          = 0.25·(2−worst) − 0.05·max(0,worst−2)   超时（附近连续、远处轻微负）
# 与 legacy 的区别：
#   - 达标从 0.5~1.0 改成恒等于 1.0 → 奖励累加值 = 达标 token 总量
#   - 失败从最低 −1.0 抬高到最低 −0.25 → 不再让惩罚项主导梯度
#   - token 上限 3 → 6（覆盖到 p99），避免大请求被截断而扭曲 goodput 口径
NEAR_WEIGHT = 0.25
OVER_WEIGHT = 0.05
OVER_START = 2.0
GAIN_FLOOR = -0.25
TOKEN_CAP = 6.0


def goodput_reward_parts(record, ref_tokens: float):
    """返回 (gain, token_weight)；gain 单调于 SLO 达标程度，达标恒为 1.0。"""
    ttft_ratio = record.ttft_ms / max(record.slo_ttft_ms, 1e-9)
    tpot_ratio = record.tpot_ms / max(record.slo_tpot_ms, 1e-9)
    e2e_ratio = record.e2e_ms / max(record.slo_e2e_ms, 1e-9)
    worst = max(ttft_ratio, tpot_ratio, e2e_ratio)

    if worst <= 1.0:
        gain = 1.0
    else:
        # worst ∈ [1, 2]：线性给部分分，保证"接近达标"仍有梯度
        near = max(0.0, 1.0 - (worst - 1.0))
        # worst > 2：轻微负值，避免全部请求失败时奖励恒为 0（Q 无梯度）
        over = max(0.0, worst - OVER_START)
        gain = max(GAIN_FLOOR, NEAR_WEIGHT * near - OVER_WEIGHT * over)

    served = float(record.prompt_tokens) + float(record.response_tokens)
    token_weight = min(TOKEN_CAP, served / max(ref_tokens, 1e-9))
    return float(gain), float(token_weight)


def compute_goodput_reward(record, ref_tokens: float) -> float:
    """训练奖励 v2：token 权重 × 达标增益，累加后正比于 token goodput。"""
    gain, token_weight = goodput_reward_parts(record, ref_tokens)
    return float(token_weight * gain)


# ---------------------------------------------------------------------------
# 奖励 v3（reward_mode="goodput_slo"）：SLO 硬约束 + goodput 最大化
# ---------------------------------------------------------------------------
# 论文叙事用：SLO 全过是硬约束（reward > 0），未过则 reward = 0。
# 达标后 reward = served_tokens / median_tokens（归一化 goodput）。
# 扫描显示：这个奖励让 PSO 风格教师在 98.3% 样本上排 top1。
def compute_goodput_slo_reward(record, ref_tokens: float) -> float:
    ttft_ratio = record.ttft_ms / max(record.slo_ttft_ms, 1e-9)
    tpot_ratio = record.tpot_ms / max(record.slo_tpot_ms, 1e-9)
    e2e_ratio = record.e2e_ms / max(record.slo_e2e_ms, 1e-9)
    if ttft_ratio <= 1.0 and tpot_ratio <= 1.0 and e2e_ratio <= 1.0:
        served = float(record.prompt_tokens) + float(record.response_tokens)
        return float(served / max(ref_tokens, 1e-9))
    return 0.0


# ---------------------------------------------------------------------------
# 奖励 v4（reward_mode="goodput_slo_smooth"）：SLO 软约束 + goodput 最大化
# ---------------------------------------------------------------------------
# 把硬 0/1 阶跃换成四个连续分量的加权和：
#   ttft_slack = clip(1 - ttft_ms/slo_ttft_ms, 0, 1)  （越高越好，1=刚好达标）
#   tpot_slack = clip(1 - tpot_ms/slo_tpot_ms, 0, 1)
#   e2e_slack  = clip(1 - e2e_ms/slo_e2e_ms,  0, 1)
#   goodput    = served_tokens / ref_tokens
#
# 加权：0.35*ttft + 0.25*tpot + 0.20*e2e + 0.20*goodput
# 全过 SLO → reward ≈ 0.8 + 0.2*goodput ； 全超时 → reward ≈ 0
# 梯度在整个区间上连续，pairwise 能学到真实的排序边界。
def compute_goodput_slo_smooth_reward(record, ref_tokens: float) -> float:
    def _slack(ms, slo_ms):
        return max(0.0, min(1.0, 1.0 - float(ms) / max(float(slo_ms), 1e-9)))

    ttft = _slack(record.ttft_ms, record.slo_ttft_ms)
    tpot = _slack(record.tpot_ms, record.slo_tpot_ms)
    e2e = _slack(record.e2e_ms, record.slo_e2e_ms)
    served = float(record.prompt_tokens) + float(record.response_tokens)
    gp = served / max(ref_tokens, 1e-9)
    return float(0.35 * ttft + 0.25 * tpot + 0.20 * e2e + 0.20 * gp)


def resolve_reward_fn(mode: str):
    """按 reward_mode 选择奖励函数；legacy 保持原口径不变。"""
    if mode == "goodput_slo_smooth":
        return compute_goodput_slo_smooth_reward
    if mode == "goodput_slo":
        return compute_goodput_slo_reward
    if mode == "goodput":
        return compute_goodput_reward
    if mode == "legacy":
        return compute_train_reward
    raise ValueError(f"未知 reward_mode: {mode}（可选 goodput_slo_smooth / goodput_slo / goodput / legacy）")


def resolve_reward_parts(mode: str):
    """选择与当前奖励函数配套的两个因子，保证日志分项与总奖励口径一致。"""
    if mode == "goodput_slo_smooth":
        return lambda r, t: (
            0.35 * max(0.0, min(1.0, 1.0 - float(r.ttft_ms) / max(float(r.slo_ttft_ms), 1e-9))) +
            0.25 * max(0.0, min(1.0, 1.0 - float(r.tpot_ms) / max(float(r.slo_tpot_ms), 1e-9))) +
            0.20 * max(0.0, min(1.0, 1.0 - float(r.e2e_ms) / max(float(r.slo_e2e_ms), 1e-9))),
            0.20 * float((r.prompt_tokens + r.response_tokens) / max(t, 1e-9)),
        )
    if mode == "goodput_slo":
        return lambda r, t: (
            1.0 if (r.ttft_ms / max(r.slo_ttft_ms, 1e-9) <= 1.0 and
                    r.tpot_ms / max(r.slo_tpot_ms, 1e-9) <= 1.0 and
                    r.e2e_ms / max(r.slo_e2e_ms, 1e-9) <= 1.0) else 0.0,
            float((r.prompt_tokens + r.response_tokens) / max(t, 1e-9)),
        )
    if mode == "goodput":
        return goodput_reward_parts
    if mode == "legacy":
        return reward_parts
    raise ValueError(f"未知 reward_mode: {mode}（可选 goodput_slo_smooth / goodput_slo / goodput / legacy）")
    raise ValueError(f"未知 reward_mode: {mode}（可选 goodput_slo / goodput / legacy）")


class RewardNormalizer:
    """固定常数的在线标准化（Welford），不依赖 episode 内 min-max。"""

    def __init__(self, clip: float = 5.0):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.clip = clip

    def __call__(self, x: float) -> float:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        if self.n < 2:
            return float(x)
        var = self.m2 / (self.n - 1)
        std = max(var ** 0.5, 1e-3)
        return float(np.clip((x - self.mean) / std, -self.clip, self.clip))


def linear_decay(start: float, end: float, episode: int, decay_episodes: int) -> float:
    if decay_episodes <= 0:
        return end
    frac = min(1.0, episode / float(decay_episodes))
    return start + (end - start) * frac


# ============================================================================
# 环境
# ============================================================================

def make_env_args(limit: int, qps: float, config: Optional[dict] = None) -> SimpleNamespace:
    """构造 BanditEnv 的 args。config 缺省时用本模块的 CONFIG（含带宽 / RTT / 池子开关）。"""
    cfg = CONFIG if config is None else config
    return SimpleNamespace(
        dataset=cfg.get("dataset", DEFAULT_DATASET),
        limit=limit,
        qps=qps,
        scenario="dynamic",
        time_scale=None,
        slo_ttft_ms=SLO_TTFT_MS,   # 统一在 controller/slo_config.py 中配置
        slo_tpot_ms=20.0,
        slo_e2e_ms=21500.0,
        max_num_batched_tokens=4096,
        distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=cfg.get("local_bandwidth_mbps", 20000.0),
        cross_bandwidth_mbps=cfg.get("cross_bandwidth_mbps", 1000.0),
        local_rtt_ms=cfg.get("local_rtt_ms", 0.05),
        cross_rtt_ms=cfg.get("cross_rtt_ms", 0.2),
        compress_factor=1.0,
        shuffle_seed=cfg.get("shuffle_seed", 42),
        dataset_pool_limit=cfg.get("dataset_pool_limit", None),
        pool_dropout_prob=cfg.get("pool_dropout_prob", 0.0),
        pool_expand_prob=cfg.get("pool_expand_prob", 0.0),
        min_pools_per_side=cfg.get("min_pools_per_side", 2),
        policy="learned_scorer",
        model_path=None,
        # 拓扑规模与机器级网卡共享：默认保持旧行为，训练脚本可按评测口径覆盖
        instances_per_pool=cfg.get("instances_per_pool", 2),
        enable_nic_sharing=cfg.get("enable_nic_sharing", False),
        nic_bandwidth_mbps=cfg.get("nic_bandwidth_mbps", 1000.0),
        nic_efficiency=cfg.get("nic_efficiency", 1.0),
        nic_queue=cfg.get("nic_queue", "ps"),
        # 二级调度覆盖：None 表示沿用一级策略的默认二级策略
        instance_prefill_policy=cfg.get("instance_prefill_policy"),
        instance_decode_policy=cfg.get("instance_decode_policy"),
        # None=全局统一 SLO；"tier"=逐请求 SLO 分档（QoServe 风格）
        per_request_slo=cfg.get("per_request_slo"),
    )


def greedy_action(model: "PairwiseScorer", obs, epsilon: float, device: str) -> int:
    import torch

    valid = np.flatnonzero(obs.mask)
    if np.random.rand() < epsilon:
        return int(np.random.choice(valid))
    state = torch.from_numpy(obs.state).unsqueeze(0).to(device)
    pf = torch.from_numpy(obs.pair_feats).unsqueeze(0).to(device)
    mask = torch.from_numpy(obs.mask).unsqueeze(0).to(device)
    with torch.no_grad():
        q = model(state, pf, mask)
    return int(q.argmax(-1).item())


# ============================================================================
# 训练
# ============================================================================

def evaluate(model: "PairwiseScorer", config, episodes: int = 1, qps: float = None) -> dict:
    """贪心策略在固定 qps 下跑评估，返回平均指标（含贪心策略下的平均奖励）。"""
    qps = config["qps"] if qps is None else qps
    totals = {"all_slo": 0.0, "goodput": 0.0, "ttft_p99": 0.0, "reward": 0.0}
    reward_fn = resolve_reward_fn(config.get("reward_mode", "legacy"))
    for i in range(episodes):
        env_args = make_env_args(config["limit"], qps, config)
        env = BanditEnv()
        env.reset(args=env_args)
        # 与训练一致：使用当前数据集的中位数作为 token 权重基准
        ref_tokens = reference_tokens(dataset_path=config.get("dataset"))
        while not env.done:
            obs = env.peek_observation()
            if obs is None:
                env.step(0)
                continue
            a = greedy_action(model, obs, 0.0, config["device"])
            env.step(a)
        result = env.get_result()
        att = result["slo_attainment"]
        totals["all_slo"] += att["all"]
        totals["goodput"] += result["goodput_tokens_per_second"]
        totals["ttft_p99"] += result["latency"]["ttft"]["p99"]
        records = result["request_records"]
        if records:
            totals["reward"] += float(np.mean([
                reward_fn(
                    SimpleNamespace(
                        ttft_ms=r["ttft_ms"],
                        tpot_ms=r["tpot_ms"],
                        e2e_ms=r["e2e_ms"],
                        slo_ttft_ms=env_args.slo_ttft_ms,
                        slo_tpot_ms=env_args.slo_tpot_ms,
                        slo_e2e_ms=env_args.slo_e2e_ms,
                        prompt_tokens=r.get("prompt_tokens", 0),
                        response_tokens=r.get("response_tokens", 0),
                    ),
                    ref_tokens,
                )
                for r in records
            ]))
    return {k: v / max(1, episodes) for k, v in totals.items()}


def train(config: dict) -> PairwiseScorer:
    import torch

    PairwiseScorer, _default_ckpt, save_checkpoint, ReplayBuffer, train_step_bandit = _torch_deps()

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    device = config["device"]
    model = PairwiseScorer(
        state_dim=config["state_dim"],
        pair_dim=config["pair_dim"],
        hidden=config["hidden"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    buffer = ReplayBuffer(config["buffer_capacity"], mode="bandit")
    reward_norm = RewardNormalizer() if config["reward_normalize"] else (lambda x: x)
    reward_mode = config.get("reward_mode", "legacy")
    reward_fn = resolve_reward_fn(reward_mode)
    reward_parts_fn = resolve_reward_parts(reward_mode)

    log_path = Path(config["log_csv"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    # 除总奖励外记录累计奖励与两个奖励因子，便于判断策略好坏
    log_writer.writerow(["episode", "step", "epsilon", "loss", "mean_reward", "cumsum_r",
                         "buffer_size", "eval_all_slo", "eval_goodput", "eval_ttft_p99",
                         "episode_sec", "sim_sec", "eval_reward",
                         "qps", "eval_all_slo_low", "eval_goodput_low", "eval_reward_low",
                         "mean_quality", "mean_token_weight", "train_goodput"])
    print(f"device={device} episodes={config['episodes']} limit={config['limit']} "
          f"reward_mode={reward_mode} train_qps={config['train_qps']} "
          f"eval_qps={config['eval_qps']} updates_per_step={config['updates_per_step']}")

    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(config["episodes"]):
        env = BanditEnv()
        # round-robin 分层轮转：每个 episode 按固定顺序走过所有 qps，
        # 保证每轮都覆盖所有负载区间，跨 episode 比较更干净
        qps_list = config["train_qps"]
        train_qps = float(qps_list[ep % len(qps_list)])
        obs = env.reset(
            seed=config["seed"] + ep,
            args=make_env_args(config["limit"], train_qps, config),
        )
        pending_map = {}
        # 当前数据集中位数，token 权重基准，跨 episode 固定
        ref_tokens = reference_tokens(dataset_path=config.get("dataset"))
        eps = linear_decay(config["eps_start"], config["eps_end"], ep, config["eps_decay_episodes"])
        step_idx = 0
        rewards_this_ep = []
        # 奖励两因子分项累计；legacy 第一项为 quality，goodput 第一项为 gain
        quality_this_ep = []
        token_weight_this_ep = []
        cum_r = 0.0      # 本 episode 奖励累计和，判断策略好坏优先看它
        # 训练侧实测 goodput：达标 token 总数 / 最后完成时刻，便于核对奖励与吞吐是否同向
        slo_tokens_ep = 0
        last_done_ms = 0.0
        ep_t0 = time.perf_counter()
        sim_sec = 0.0
        infer_sec = 0.0
        update_sec = 0.0
        n_updates = 0

        while not env.done:
            _t = time.perf_counter()
            a = greedy_action(model, obs, eps, device)
            infer_sec += time.perf_counter() - _t
            idx = buffer.next_write_idx()
            buffer.push(obs.state, obs.pair_feats, obs.mask, a)
            rid = obs.current_request["request_id"] if obs.current_request else None
            if rid is not None:
                pending_map[rid] = idx

            _t = time.perf_counter()
            result = env.step(a)
            sim_sec += time.perf_counter() - _t

            for rec in result.completed:
                last_done_ms = max(last_done_ms, float(rec.completed_ms))
                if (rec.ttft_ms <= rec.slo_ttft_ms and rec.tpot_ms <= rec.slo_tpot_ms
                        and rec.e2e_ms <= rec.slo_e2e_ms):
                    slo_tokens_ep += int(rec.prompt_tokens) + int(rec.response_tokens)
                if rec.request_id in pending_map:
                    trans_idx = pending_map.pop(rec.request_id)
                    quality, token_weight = reward_parts_fn(rec, ref_tokens)
                    r = reward_fn(rec, ref_tokens)
                    buffer.set_reward(trans_idx, reward_norm(r))
                    rewards_this_ep.append(r)
                    quality_this_ep.append(quality)
                    token_weight_this_ep.append(token_weight)
                    cum_r += r

            loss = 0.0
            if len(buffer) >= config["batch_size"]:
                _t = time.perf_counter()
                for _ in range(config["updates_per_step"]):
                    loss = train_step_bandit(model, buffer, opt, config["batch_size"], device)
                update_sec += time.perf_counter() - _t
                n_updates += config["updates_per_step"]

            step_idx += 1
            if step_idx % 200 == 0:
                # 中途日志带上截至当前的累计奖励与两个因子均值
                cur_q = float(np.mean(quality_this_ep)) if quality_this_ep else 0.0
                cur_tw = float(np.mean(token_weight_this_ep)) if token_weight_this_ep else 0.0
                log_writer.writerow([ep, step_idx, f"{eps:.4f}", f"{loss:.5f}",
                                     f"{(np.mean(rewards_this_ep) if rewards_this_ep else 0.0):.4f}",
                                     f"{cum_r:.3f}", len(buffer)] + [""] * 10
                                    + [f"{cur_q:.4f}", f"{cur_tw:.4f}", ""])
                log_file.flush()

            obs = result.observation

        mean_r = float(np.mean(rewards_this_ep)) if rewards_this_ep else 0.0
        mean_quality = float(np.mean(quality_this_ep)) if quality_this_ep else 0.0
        mean_tw = float(np.mean(token_weight_this_ep)) if token_weight_this_ep else 0.0
        # 训练侧实测 goodput（token/s），用于核对 mean_r 是否与吞吐同向
        train_goodput = (slo_tokens_ep / (last_done_ms / 1000.0)) if last_done_ms > 0 else 0.0
        eval_metrics = {"all_slo": "", "goodput": "", "ttft_p99": "", "reward": "",
                        "all_slo_low": "", "goodput_low": "", "reward_low": ""}
        eval_sec = 0.0
        do_eval = ep % config["eval_every"] == 0 or ep == config["episodes"] - 1
        if do_eval:
            _t = time.perf_counter()
            main = evaluate(model, config, config["eval_episodes"], qps=config["eval_qps"]["main"])
            low = evaluate(model, config, config["eval_episodes"], qps=config["eval_qps"]["low"])
            eval_sec = time.perf_counter() - _t
            eval_metrics = {**main,
                            "all_slo_low": low["all_slo"],
                            "goodput_low": low["goodput"],
                            "reward_low": low["reward"]}
        ep_sec = time.perf_counter() - ep_t0

        if do_eval:
            print(f"[ep {ep:03d}] eps={eps:.3f} loss={loss:.4f} "
                  f"mean_r={mean_r:+.3f} cum={cum_r:.1f} "
                  f"q={mean_quality:.3f} tw={mean_tw:.2f} "
                  f"slo@{config['eval_qps']['main']:.0f}={eval_metrics['all_slo']:.4f} "
                  f"slo@{config['eval_qps']['low']:.0f}={eval_metrics['all_slo_low']:.4f} "
                  f"goodput={eval_metrics['goodput']:.1f} tg={train_goodput:.0f} | {ep_sec:.1f}s "
                  f"(sim {sim_sec:.1f} / infer {infer_sec:.1f} / "
                  f"update {update_sec:.1f}[{n_updates}] / eval {eval_sec:.1f}) "
                  f"qps={train_qps:.0f} buf={len(buffer)}")

        log_writer.writerow([ep, step_idx, f"{eps:.4f}", f"{loss:.5f}", f"{mean_r:.4f}",
                             f"{cum_r:.3f}", len(buffer), eval_metrics["all_slo"],
                             eval_metrics["goodput"], eval_metrics["ttft_p99"],
                             f"{ep_sec:.2f}", f"{sim_sec:.2f}", eval_metrics["reward"],
                             f"{train_qps:.0f}", eval_metrics["all_slo_low"],
                             eval_metrics["goodput_low"], eval_metrics["reward_low"],
                             f"{mean_quality:.4f}", f"{mean_tw:.4f}",
                             f"{train_goodput:.1f}"])
        log_file.flush()

        save_checkpoint(model, checkpoint_dir / f"scorer_ep{ep}.pt")
        save_checkpoint(model, checkpoint_dir / "latest.pt")

    log_file.close()
    print(f"training done. checkpoints -> {checkpoint_dir.resolve()}, log -> {log_path.resolve()}")
    return model


def load_training_log(csv_path: Path) -> dict:
    """读取 train_log.csv，返回画图需要的序列（不依赖 matplotlib）。"""
    episodes, losses, rewards = [], [], []
    eval_eps, eval_slo, eval_goodput = [], [], []
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("episode"):
                continue
            ep = int(row["episode"])
            episodes.append(ep)
            losses.append(float(row["loss"]) if row.get("loss") else float("nan"))
            rewards.append(float(row["mean_reward"]) if row.get("mean_reward") else float("nan"))
            if row.get("eval_all_slo"):
                eval_eps.append(ep)
                eval_slo.append(float(row["eval_all_slo"]))
                eval_goodput.append(float(row["eval_goodput"]) if row.get("eval_goodput") else float("nan"))
    return {
        "episodes": episodes, "losses": losses, "rewards": rewards,
        "eval_eps": eval_eps, "eval_slo": eval_slo, "eval_goodput": eval_goodput,
    }


def _finite(values):
    """过滤 NaN / inf，避免异常值破坏自适应坐标轴范围。"""
    return [v for v in values if v == v and v not in (float("inf"), float("-inf"))]


def _smooth_series(values, window: int):
    """居中滑动平均，用于把高频振荡的原始曲线压成趋势线。

    - 窗口内自动跳过 NaN，避免日志缺行导致平滑曲线断裂
    - 首尾不足一个窗口的位置用可得数据计算，不做边界补零（避免两端被拉偏）
    - window <= 1 时原样返回
    """
    n = len(values)
    if window <= 1 or n == 0:
        return list(values)
    half = window // 2
    smoothed = []
    for i in range(n):
        chunk = [v for v in values[max(0, i - half): min(n, i + half + 1)] if v == v]
        smoothed.append(sum(chunk) / len(chunk) if chunk else float("nan"))
    return smoothed


def _auto_window(n: int, min_window: int = 5, max_window: int = 61) -> int:
    """按样本量自动选择平滑窗口：约为总点数的 1/30，并限制在 [min_window, max_window] 内。

    窗口强制为奇数，保证居中平滑时左右对称。
    """
    if n <= 0:
        return 1
    window = max(min_window, min(max_window, n // 30))
    if window % 2 == 0:
        window += 1
    return window


def _apply_adaptive_ylim(ax, values, pad_ratio: float = 0.08) -> None:
    """按数据实际范围自适应设置 y 轴范围（上下各留 pad_ratio 比例的空白）。

    兼容三种情况：
    - 数据为空：保持 matplotlib 默认行为
    - 数据为常数：围绕该值构造对称区间，避免纵轴塌缩成一条线
    - 数据正常：按 min/max 加边距
    """
    finite = _finite(values)
    if not finite:
        return
    lo, hi = min(finite), max(finite)
    if hi - lo < 1e-9:
        span = max(abs(hi), 1.0) * 0.1
        ax.set_ylim(lo - span, hi + span)
        return
    pad = (hi - lo) * pad_ratio
    ax.set_ylim(lo - pad, hi + pad)


def plot_training_curves(csv_path: Path, output_path: Path) -> Path:
    """读取 train_log.csv，画 loss / mean_reward / eval_all_slo 三条曲线。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise RuntimeError("绘图需要 matplotlib，请先执行: pip install matplotlib")

    series = load_training_log(csv_path)
    episodes, losses, rewards = series["episodes"], series["losses"], series["rewards"]
    eval_eps, eval_slo = series["eval_eps"], series["eval_slo"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=140)

    axes[0].plot(episodes, losses, color="#c0392b", linewidth=1.2)
    axes[0].set_title("Bandit loss")
    axes[0].set_xlabel("episode")
    axes[0].set_ylabel("smooth L1")
    axes[0].grid(alpha=0.3)

    # 原始奖励曲线作为浅色背景，保留真实波动幅度；平滑曲线在前，便于观察趋势
    smooth_window = _auto_window(len(rewards))
    smoothed_rewards = _smooth_series(rewards, smooth_window)
    axes[1].plot(episodes, rewards, color="#2c7fb8", linewidth=0.6, alpha=0.25, label="raw")
    axes[1].plot(episodes, smoothed_rewards, color="#1f6feb", linewidth=1.8,
                 label=f"smoothed (MA {smooth_window})")
    axes[1].set_title("Mean raw reward per episode")
    axes[1].set_xlabel("episode")
    axes[1].set_ylabel("reward")
    # 奖励范围随数据自适应：惩罚项可低至 -1，token 加权项可超过 1，不能写死区间
    _apply_adaptive_ylim(axes[1], rewards)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower right")

    axes[2].plot(eval_eps, eval_slo, marker="o", color="#27ae60", label="all_slo")
    axes[2].set_title("Greedy policy evaluation")
    axes[2].set_xlabel("episode")
    axes[2].set_ylabel("all_slo")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pairwise Scorer bandit training")
    parser.add_argument("--mode", choices=["train", "eval", "plot"], default=CONFIG["mode"])
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--log-csv", type=Path, default=Path(CONFIG["log_csv"]))
    parser.add_argument("--plot-path", type=Path, default=Path(CONFIG["log_csv"]).with_name("training_curves.png"))
    parser.add_argument("--device", default=None, help="覆盖 CONFIG 的 device，如 cpu / cuda")
    parser.add_argument("--episodes", type=int, default=None, help="覆盖 CONFIG 的 episodes（用于快速对比）")
    args = parser.parse_args()

    if args.device:
        CONFIG["device"] = args.device
    if args.episodes is not None:
        CONFIG["episodes"] = args.episodes

    if args.mode == "plot":
        path = plot_training_curves(args.log_csv, args.plot_path)
        print(f"curve saved -> {path.resolve()}")
        return

    if args.mode == "eval":
        _PairwiseScorer, default_checkpoint_path, _save, _buf, _step = _torch_deps()
        if __package__ in (None, ""):
            from simulator_v5.rl.agents.ddqn import load_checkpoint, resolve_checkpoint_path  # type: ignore
        else:
            from ..agents.ddqn import load_checkpoint, resolve_checkpoint_path
        model_path = resolve_checkpoint_path(args.model_path)
        print(f"loading model: {Path(model_path).resolve()}")
        model = load_checkpoint(model_path)
        metrics = evaluate(model, CONFIG, CONFIG["eval_episodes"])
        print(f"eval: {metrics}")
        return

    train(CONFIG)


if __name__ == "__main__":
    main()
