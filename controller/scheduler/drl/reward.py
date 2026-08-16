# controller/scheduler/drl/reward.py
"""Reward 计算。

设计原则（线性模式，默认）：
  1. 满足 SLO (ratio ≤ 1)：满分 1.0
  2. 未满足但接近 SLO：按距离线性递减，梯度恒定 -1
  3. 严重超时 (ratio ≥ 2，即 2 倍 SLO)：截断为 0，避免负值
  4. 提前完成不额外加分，避免模型偏好短输出

几何直观（linear 模式）:
    reward
     1.0 ──────╮
               ╲
                ╲
     0.0 ────────╰─────────────
          0    1    2    3   ratio
               SLO  2·SLO

对比模式（exp 模式，原指数衰减）:
    reward
     1.0 ──────╮
               ╲╲
                ╲╲╲
     0.0 ────────╲╲╲╲╲╲╲╲╲──
          0    1    2    3   ratio
               SLO

线性模式相比指数模式的优势：
  - 梯度恒定（-1），远离 SLO 时学习信号不衰减
  - Q 值范围稳定在 [0, 1]，更易收敛
  - 可解释性强：ratio=1.5 → reward=0.5
"""
import numpy as np


def _linear_reward(ratio: float) -> float:
    """分段线性奖励。

    ratio ≤ 1: reward = 1.0（满足 SLO）
    1 < ratio < 2: reward = 2 - ratio（线性递减）
    ratio ≥ 2: reward = 0.0（截断）
    """
    if ratio <= 1.0:
        return 1.0
    if ratio >= 2.0:
        return 0.0
    return 2.0 - ratio


def _exp_reward(ratio: float, decay: float = 2.0) -> float:
    """指数衰减奖励（原方案，供对比实验）。

    ratio ≤ 1: reward = 1.0
    ratio > 1: reward = exp(-decay * (ratio - 1))
    """
    if ratio <= 1.0:
        return 1.0
    return float(np.exp(-decay * (ratio - 1.0)))


def compute_reward(ttft_ms: float, tpot_ms: float,
                   ttft_slo_ms: float, tpot_slo_ms: float,
                   ttft_weight: float = 0.7, tpot_weight: float = 0.3,
                   reward_mode: str = "linear") -> float:
    """根据 TTFT/TPOT 计算 reward。

    参数:
        ttft_ms / tpot_ms: 实测延迟（毫秒）
        ttft_slo_ms / tpot_slo_ms: SLO 阈值（毫秒）
        ttft_weight / tpot_weight: 加权（应满足和为 1）
        reward_mode: "linear"（默认，分段线性）或 "exp"（指数衰减，对比用）

    返回: [0, 1] 区间的 reward
    """
    # ---------- 异常值处理 ----------
    if ttft_ms is None or ttft_ms <= 0:
        return 0.0
    if tpot_ms is None or tpot_ms < 0:
        tpot_ms = 0.0

    # ---------- 计算 ratio ----------
    ttft_ratio = ttft_ms / ttft_slo_ms if ttft_slo_ms > 0 else 1.0
    tpot_ratio = tpot_ms / tpot_slo_ms if tpot_slo_ms > 0 else 1.0

    # ---------- 按 mode 计算 ----------
    if reward_mode == "exp":
        ttft_reward = _exp_reward(ttft_ratio)
        tpot_reward = _exp_reward(tpot_ratio)
    else:
        # 默认 linear
        ttft_reward = _linear_reward(ttft_ratio)
        tpot_reward = _linear_reward(tpot_ratio)

    # ---------- 加权 ----------
    total = ttft_weight * ttft_reward + tpot_weight * tpot_reward
    return max(0.0, min(1.0, total))


def compute_reward_detailed(ttft_ms: float, tpot_ms: float,
                            ttft_slo_ms: float, tpot_slo_ms: float,
                            ttft_weight: float = 0.7, tpot_weight: float = 0.3,
                            reward_mode: str = "linear") -> dict:
    """计算 reward 并返回详细分解（用于日志）。

    返回示例:
        {
            'reward': 0.65,
            'ttft_ratio': 1.3,
            'tpot_ratio': 0.8,
            'ttft_reward': 0.7,    # 2 - 1.3 = 0.7
            'tpot_reward': 1.0,    # 满足
            'mode': 'linear'
        }
    """
    if ttft_ms is None or ttft_ms <= 0:
        return {'reward': 0.0, 'ttft_ratio': None, 'tpot_ratio': None,
                'ttft_reward': 0.0, 'tpot_reward': 0.0, 'mode': reward_mode}
    if tpot_ms is None or tpot_ms < 0:
        tpot_ms = 0.0

    ttft_ratio = ttft_ms / ttft_slo_ms if ttft_slo_ms > 0 else 1.0
    tpot_ratio = tpot_ms / tpot_slo_ms if tpot_slo_ms > 0 else 1.0

    if reward_mode == "exp":
        ttft_reward = _exp_reward(ttft_ratio)
        tpot_reward = _exp_reward(tpot_ratio)
    else:
        ttft_reward = _linear_reward(ttft_ratio)
        tpot_reward = _linear_reward(tpot_ratio)

    total = max(0.0, min(1.0, ttft_weight * ttft_reward + tpot_weight * tpot_reward))

    return {
        'reward': total,
        'ttft_ratio': ttft_ratio,
        'tpot_ratio': tpot_ratio,
        'ttft_reward': ttft_reward,
        'tpot_reward': tpot_reward,
        'mode': reward_mode,
    }
