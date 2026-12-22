"""Pairwise Scorer + Bandit 主训练脚本。

用法（配置在下方 CONFIG 里改，不必传命令行参数）：

    # 方式一：从仓库根目录 E:\\FILES\\SDN\\MyProject 运行
    cd E:\\FILES\\SDN\\MyProject
    python -m simulator.controller.train_pairwise --mode train

    # 方式二：直接运行脚本（在任意目录都可以）
    python simulator\\controller\\train_pairwise.py --mode train

注意：不能在 simulator/ 目录里用 `python -m simulator...`，
因为 cwd 不在包名的上一级，Python 找不到顶层包 simulator。

流程：
1. BanditEnv 每个 arrival 是一个决策点
2. ε-greedy 选 (P,D) 配对，二级调度固定 round_robin
3. 请求完成时按 request_id 回填奖励
4. 攒够 batch_size 后做 bandit 回归
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# 允许 `python simulator/controller/train_pairwise.py` 直接运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simulator.controller.rl_env import BanditEnv, PAIRS  # type: ignore
    from simulator.controller.controller_bandwidth_simulation import DEFAULT_DATASET  # type: ignore
    from simulator.controller.slo_config import SLO_TTFT_MS  # type: ignore
else:
    from .rl_env import BanditEnv, PAIRS
    from .controller_bandwidth_simulation import DEFAULT_DATASET
    from .slo_config import SLO_TTFT_MS


def _torch_deps():
    """延迟导入 torch 依赖：保证 --mode plot 在没有 torch 时也能用。"""
    if __package__ in (None, ""):
        from simulator.controller.pairwise_scorer import (  # type: ignore
            PairwiseScorer, default_checkpoint_path, save_checkpoint,
        )
        from simulator.controller.replay_buffer import ReplayBuffer  # type: ignore
        from simulator.controller.trainer import train_step_bandit  # type: ignore
    else:
        from .pairwise_scorer import PairwiseScorer, default_checkpoint_path, save_checkpoint
        from .replay_buffer import ReplayBuffer
        from .trainer import train_step_bandit
    return PairwiseScorer, default_checkpoint_path, save_checkpoint, ReplayBuffer, train_step_bandit


# ============================================================================
# 全局配置（改这里即可，不需要命令行参数）
# ============================================================================
# 权重固定存到包内 simulator/checkpoints/，与 pairwise_scorer.default_checkpoint_path() 一致，
# 避免"从仓库根目录训练、却要去别处找权重"的路径漂移。
_DEFAULT_CHECKPOINT_DIR = str(Path(__file__).resolve().parents[1] / "checkpoints")

CONFIG = {
    "episodes": 300,
    "limit": 1000,
    "qps": 200,                                   # 兼容字段：--mode eval 默认使用
    "train_qps": [50,60,70],                    # 小 / 中 / 大三个工作点，差别足够大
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
    "state_dim": 5,
    "pair_dim": 10,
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
    import csv as _csv
    totals = []
    with Path(dataset_path).open(newline="", encoding="utf-8") as handle:
        for row in _csv.DictReader(handle):
            totals.append(int(float(row["Request tokens"])) + int(float(row["Response tokens"])))
    return float(np.median(totals)) if totals else 1.0


def reference_tokens(env=None) -> float:
    """全集中位数，固定不变；训练/评估/反事实共用同一尺度。

    env 参数仅为兼容旧调用保留，不参与计算。
    """
    key = str(DEFAULT_DATASET)
    if key not in _REF_TOKENS_CACHE:
        _REF_TOKENS_CACHE[key] = _dataset_median_tokens(DEFAULT_DATASET)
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
    """训练奖励：token 权重 × 时延质量（不再有 ramp / 均衡 / 拥挤 / 平方惩罚）。"""
    quality, token_weight = reward_parts(record, ref_tokens)
    return float(token_weight * quality)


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

def make_env_args(limit: int, qps: float) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=DEFAULT_DATASET,
        limit=limit,
        qps=qps,
        scenario="dynamic",
        time_scale=None,
        slo_ttft_ms=SLO_TTFT_MS,   # 统一在 controller/slo_config.py 中配置
        slo_tpot_ms=20.0,
        slo_e2e_ms=21500.0,
        max_num_batched_tokens=4096,
        distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=36000.0,
        cross_bandwidth_mbps=1000.0,
        compress_factor=1.0,
        policy="learned_scorer",   # 二级固定 round_robin
        model_path=None,
    )


def greedy_action(model: "PairwiseScorer", obs, epsilon: float, device: str) -> int:
    import torch

    valid = np.flatnonzero(obs.mask)
    if np.random.rand() < epsilon:
        return int(np.random.choice(valid))
    s = torch.from_numpy(obs.state).unsqueeze(0).to(device)
    pf = torch.from_numpy(obs.pair_feats).unsqueeze(0).to(device)
    mask = torch.from_numpy(obs.mask).unsqueeze(0).to(device)
    with torch.no_grad():
        q = model(s, pf, mask)
    return int(q.argmax(-1).item())


# ============================================================================
# 训练
# ============================================================================

def evaluate(model: "PairwiseScorer", config, episodes: int = 1, qps: float = None) -> dict:
    """贪心策略在固定 qps 下跑评估，返回平均指标（含贪心策略下的平均奖励）。"""
    qps = config["qps"] if qps is None else qps
    totals = {"all_slo": 0.0, "goodput": 0.0, "ttft_p99": 0.0, "reward": 0.0}
    for i in range(episodes):
        env_args = make_env_args(config["limit"], qps)
        env = BanditEnv()
        env.reset(args=env_args)
        # 与训练一致：使用全集中位数作为 token 权重基准
        ref_tokens = reference_tokens()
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
                compute_train_reward(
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
          f"train_qps={config['train_qps']} eval_qps={config['eval_qps']} "
          f"updates_per_step={config['updates_per_step']}")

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
            args=make_env_args(config["limit"], train_qps),
        )
        pending_map = {}
        # 全集中位数，token 权重基准，跨 episode 固定
        ref_tokens = reference_tokens()
        eps = linear_decay(config["eps_start"], config["eps_end"], ep, config["eps_decay_episodes"])
        step_idx = 0
        rewards_this_ep = []
        # 奖励两因子分项累计，episode 结束时取均值写日志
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
                    quality, token_weight = reward_parts(rec, ref_tokens)
                    r = token_weight * quality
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
            from simulator.controller.pairwise_scorer import load_checkpoint, resolve_checkpoint_path  # type: ignore
        else:
            from .pairwise_scorer import load_checkpoint, resolve_checkpoint_path
        model_path = resolve_checkpoint_path(args.model_path)
        print(f"loading model: {Path(model_path).resolve()}")
        model = load_checkpoint(model_path)
        metrics = evaluate(model, CONFIG, CONFIG["eval_episodes"])
        print(f"eval: {metrics}")
        return

    train(CONFIG)


if __name__ == "__main__":
    main()
