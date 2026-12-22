"""各种调度器策略。

所有"打分型"策略都支持 top_k 参数：
  top_k = 1        → argmax / argmin
  1 < top_k < N    → top-K 里随机选
  top_k >= N       → 全部候选里随机选（等价 random）

分数约定：
  "越大越好"的策略（min_load / max_compute / min_network / fitness_*）：
    分数用"取负"或"直接用"的方式转成 max 方向，统一用 larger_is_better=True
  "越小越好"的策略（fitness_strict）：
    直接保留原 cost，用 larger_is_better=False
"""
import numpy as np
from .fitness import compute_fitness, compute_cost_strict


# ============================================================
# 共享工具：从分数里选 top-K
# ============================================================
def _select_top_k(scores_flat, k, larger_is_better, rng=None):
    """从 scores 里取 top-k 随机返回一个下标。

    Args:
        scores_flat: (N,) 一维分数
        k: 取前 k 个（<=1 → argmax/argmin；>=N → 全随机）
        larger_is_better: True 取最大；False 取最小
        rng: np.random.Generator，k>1 时用

    Returns:
        选中的下标（int）
    """
    scores_flat = np.asarray(scores_flat, dtype=np.float64)
    n = len(scores_flat)
    if n == 0:
        return 0
    # k <= 1：exact argmax/argmin（确定性，不用 rng）
    if k is None or k <= 1:
        return int(np.argmax(scores_flat) if larger_is_better else np.argmin(scores_flat))
    # k >= n：全随机
    if k >= n:
        if rng is None:
            rng = np.random.default_rng()
        return int(rng.integers(0, n))
    # 1 < k < n：top-K 随机
    if larger_is_better:
        top_idx = np.argsort(-scores_flat, kind="stable")[:k]
    else:
        top_idx = np.argsort(scores_flat, kind="stable")[:k]
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.choice(top_idx))


# ============================================================
# random / round_robin：无分数概念，top_k 忽略
# ============================================================
def strategy_random(pp, dp, ns, task, rng=None, top_k=1, **_):
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.integers(0, len(pp))), int(rng.integers(0, len(dp)))


def strategy_round_robin(pp, dp, ns, task, counter=0, top_k=1, rng=None, **_):
    M, N = len(pp), len(dp)
    idx = counter % (M * N)
    return idx // N, idx % N


# ============================================================
# 打分型策略：argmax 家族
# ============================================================
def strategy_min_load(pp, dp, ns, task, top_k=1, rng=None, **_):
    M, N = len(pp), len(dp)
    scores = np.zeros((M, N))
    for i, p in enumerate(pp):
        for j, d in enumerate(dp):
            # 负载越低越好 → 用负号变成 max 方向
            scores[i, j] = -(min(max(p.compute_load, 0.0), 1.0) + min(max(d.compute_load, 0.0), 1.0))
    idx = _select_top_k(scores.flatten(), top_k, larger_is_better=True, rng=rng)
    return idx // N, idx % N


def strategy_max_compute(pp, dp, ns, task, top_k=1, rng=None, **_):
    M, N = len(pp), len(dp)
    scores = np.zeros((M, N))
    for i, p in enumerate(pp):
        for j, d in enumerate(dp):
            scores[i, j] = p.flops + d.mem_bw
    idx = _select_top_k(scores.flatten(), top_k, larger_is_better=True, rng=rng)
    return idx // N, idx % N


def strategy_min_network(pp, dp, ns, task, top_k=1, rng=None, **_):
    M, N = len(pp), len(dp)
    scores = np.full((M, N), -100.0)  # 默认惩罚
    for i, p in enumerate(pp):
        for j, d in enumerate(dp):
            s = ns.get((p.pool_id, d.pool_id))
            if s and s.latency is not None and np.isfinite(s.latency):
                # 延迟越低越好 → 用负号
                scores[i, j] = -s.latency
    idx = _select_top_k(scores.flatten(), top_k, larger_is_better=True, rng=rng)
    return idx // N, idx % N


# ============================================================
# fitness 家族：使用 compute_fitness（max 方向）
# ============================================================
def strategy_fitness(pp, dp, ns, task, preset="hand_tuned",
                     weight_mode="fixed", top_k=1, rng=None, **_):
    F, _, _ = compute_fitness(pp, dp, ns, task,
                              weight_mode=weight_mode, preset=preset)
    idx = _select_top_k(F.flatten(), top_k, larger_is_better=True, rng=rng)
    M, N = F.shape
    return idx // N, idx % N


def strategy_fitness_strict(pp, dp, ns, task, top_k=1, rng=None, **_):
    """严格复现 pso_direct.py：cost 越小越好，用 argmin / top-K min。"""
    cost = compute_cost_strict(pp, dp, ns, task)
    idx = _select_top_k(cost.flatten(), top_k, larger_is_better=False, rng=rng)
    M, N = cost.shape
    return idx // N, idx % N


def strategy_fitness_sample(pp, dp, ns, task, top_k=1, rng=None, **_):
    """兼容旧版：等价于 fitness_hand_tuned + top_k 采样。
    如果 top_k<=1（用户没设），用默认 30% 比例。"""
    M, N = len(pp), len(dp)
    if top_k is None or top_k <= 1:
        top_k = max(2, int(M * N * 0.3))
    return strategy_fitness(pp, dp, ns, task,
                            preset="hand_tuned", top_k=top_k, rng=rng)


# ============================================================
# 工厂：为每组预设权重生成一个策略函数
# ============================================================
def _make_fitness_fn(preset=None, weight_mode="fixed"):
    def fn(pp, dp, ns, task, top_k=1, rng=None, **_):
        return strategy_fitness(
            pp, dp, ns, task,
            preset=preset or "hand_tuned",
            weight_mode=weight_mode,
            top_k=top_k,
            rng=rng,
        )
    return fn


# ============================================================
# 注册表
# ============================================================
STRATEGY_REGISTRY = {
    # 无分数概念
    "random":                strategy_random,  #
    "round_robin":           strategy_round_robin,
    # 简单打分型
    "min_load":              strategy_min_load,
    "max_compute":           strategy_max_compute,
    "min_network":           strategy_min_network,
    # strict：严格复现 pso_direct
    "fitness_strict":        strategy_fitness_strict,  #
    # 普通 fitness 家族（max 匹配度）
    "fitness_uniform":       _make_fitness_fn(preset="uniform"),  #
    "fitness_hand_tuned":    _make_fitness_fn(preset="hand_tuned"),  #
    "fitness_match_heavy":   _make_fitness_fn(preset="match_heavy"),  #
    "fitness_load_heavy":    _make_fitness_fn(preset="load_heavy"),  #
    "fitness_net_heavy":     _make_fitness_fn(preset="net_heavy"),  #
    "fitness_compute_heavy": _make_fitness_fn(preset="compute_heavy"),  #
    "fitness_time_based":    _make_fitness_fn(preset=None, weight_mode="time_based"),  #
    # 兼容旧 sample 名字
    "fitness_sample":        strategy_fitness_sample,
}