"""奖励计算 + 情境内 z-score 归一化。

关键设计：
  · r_base = 1 - TTFT / TTFT_SLO        绝对性能（监控用）
  · r_norm = (r_base - 桶基线均值) / 桶基线标准差
  · r_final = sigmoid(r_norm)            归一化后（训练用）

桶基线（BucketStats）：
  · online 模式：无界累积 → 基线漂移 → reward 曲线平（不推荐）
  · ema 模式   ：慢速 EMA → 漂移慢
  · fixed 模式 ：预训练后锁定 → 基线稳定（推荐）

  fixed 模式下，训练信号稳定，r_base 上升就是系统性能上升。
"""
from collections import defaultdict
import logging
import numpy as np


class BucketStats:
    """每个情境桶的奖励统计。

    三种模式：
      · online : 每次 update 直接累积 sum/sum_sq
      · ema    : 指数移动平均（α 控制漂移速度）
      · fixed  : 加载后不再更新（基线固定）
    """

    def __init__(self, mode: str = "fixed", ema_alpha: float = 0.005):
        self.mode = mode
        self.ema_alpha = ema_alpha

        # online 模式
        self.count = defaultdict(int)
        self.sum = defaultdict(float)
        self.sum_sq = defaultdict(float)

        # ema 模式
        self.ema_mean = defaultdict(float)
        self.ema_var = defaultdict(float)
        self.ema_initialized = set()

    def update(self, bucket: int, reward: float):
        """根据 mode 更新统计量。"""
        if self.mode == "online":
            self.count[bucket] += 1
            self.sum[bucket] += reward
            self.sum_sq[bucket] += reward * reward

        elif self.mode == "ema":
            alpha = self.ema_alpha
            if bucket not in self.ema_initialized:
                self.ema_mean[bucket] = reward
                self.ema_var[bucket] = 0.01
                self.ema_initialized.add(bucket)
                self.count[bucket] = 1
            else:
                old_mean = self.ema_mean[bucket]
                new_mean = (1 - alpha) * old_mean + alpha * reward
                diff = reward - old_mean
                new_var = (1 - alpha) * self.ema_var[bucket] + alpha * diff * diff
                self.ema_mean[bucket] = new_mean
                self.ema_var[bucket] = new_var
                self.count[bucket] += 1

        elif self.mode == "fixed":
            # 加载后不再更新（只统计次数，不用）
            self.count[bucket] += 1
        else:
            raise ValueError(f"Unknown stats_update_mode: {self.mode}")

    def get_mean_std(self, bucket: int, min_samples: int = 20):
        """返回 (mean, std)；样本不足返回 (None, None)。"""
        if self.mode == "online":
            n = self.count[bucket]
            if n < min_samples:
                return None, None
            mean = self.sum[bucket] / n
            var = self.sum_sq[bucket] / n - mean * mean
            std = max(np.sqrt(max(var, 0.0)), 1e-3)
            return mean, std

        elif self.mode == "ema":
            if bucket not in self.ema_initialized:
                return None, None
            if self.count[bucket] < min_samples:
                return None, None
            mean = self.ema_mean[bucket]
            std = max(np.sqrt(max(self.ema_var[bucket], 0.0)), 1e-3)
            return mean, std

        elif self.mode == "fixed":
            n = self.count[bucket]
            if n < min_samples:
                return None, None
            mean = self.sum[bucket] / n if n > 0 else 0.5
            var = max(self.sum_sq[bucket] / n - mean * mean, 0.0)
            std = max(np.sqrt(var), 1e-3)
            return mean, std

        return None, None

    # ---------- 序列化 ----------

    def to_dict(self):
        return {
            "mode": self.mode,
            "count": dict(self.count),
            "sum": dict(self.sum),
            "sum_sq": dict(self.sum_sq),
            "ema_mean": dict(self.ema_mean),
            "ema_var": dict(self.ema_var),
            "ema_initialized": list(self.ema_initialized),
        }

    def load_dict(self, d):
        if d is None:
            return
        self.mode = d.get("mode", self.mode)
        self.count = defaultdict(int, d.get("count", {}))
        self.sum = defaultdict(float, d.get("sum", {}))
        self.sum_sq = defaultdict(float, d.get("sum_sq", {}))
        self.ema_mean = defaultdict(float, d.get("ema_mean", {}))
        self.ema_var = defaultdict(float, d.get("ema_var", {}))
        self.ema_initialized = set(d.get("ema_initialized", []))

    def snapshot_baseline(self):
        """把当前统计快照成 fixed 基线。

        用 online 模式算完所有样本后调用，
        转成 fixed 并保持 sum/count 表达等价形式。
        """
        snapshot_mean = {}
        snapshot_std = {}
        for b in list(self.count.keys()):
            m, s = self.get_mean_std(b, min_samples=1)
            if m is not None:
                snapshot_mean[b] = m
                snapshot_std[b] = s

        self.mode = "fixed"
        # 用 1000 个虚拟样本表达该均值/方差
        N = 1000
        self.sum = defaultdict(float)
        self.sum_sq = defaultdict(float)
        self.count = defaultdict(int)
        for b in snapshot_mean:
            m = snapshot_mean[b]
            s = snapshot_std[b]
            self.sum[b] = m * N
            self.sum_sq[b] = (s * s + m * m) * N
            self.count[b] = N
        self.ema_mean = defaultdict(float)
        self.ema_var = defaultdict(float)
        self.ema_initialized = set()

        logging.info("[BucketStats] snapshot to fixed: %d buckets",
                     len(snapshot_mean))


def compute_base_reward(ttft: float, ttft_slo: float = 6.0) -> float:
    """绝对奖励 = 1 - TTFT / SLO，clip 到 [0, 1]。"""
    if ttft is None:
        return 0.0
    return float(np.clip(1.0 - ttft / ttft_slo, 0.0, 1.0))


def normalize_reward(r_base: float, bucket: int, stats: BucketStats,
                      min_samples: int = 20, sigmoid_scale: float = 1.0) -> float:
    """桶内 z-score 归一化。

    r_norm = (r_base - 桶均值) / 桶标准差
    r_final = sigmoid(r_norm)
    """
    mean, std = stats.get_mean_std(bucket, min_samples)
    if mean is None:
        # 桶内样本不足，直接用绝对值
        return r_base
    z = (r_base - mean) / std
    r_final = 1.0 / (1.0 + np.exp(-z / sigmoid_scale))
    return float(r_final)