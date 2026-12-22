"""策略池（可配置启用/禁用）。

每个策略对应一种"调度哲学"，通过 yaml 的 enabled_strategies 配置。

默认推荐（数据分析结论）：
  · min_network      : 网络延迟最小（主要有效策略）
  · balanced         : 负载均衡 + 网络延迟（主要有效策略）
  · min_load         : 选最空闲池
  · capability_match : 请求-能力匹配
  · random           : 随机探索
"""
import numpy as np
import logging
from typing import List, Dict

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState


# ============================================================
# 打分函数（每个函数对应一种调度哲学）
# ============================================================

def score_min_load(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：选当前最空闲的池，避免排队。"""
    p_load = prefill_pools[i].compute_load
    d_load = decode_pools[j].compute_load
    return -(p_load + d_load)


def score_max_compute(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：选算力最强的池，最快处理。"""
    p_flops = [p.flops for p in prefill_pools]
    d_membw = [d.mem_bw for d in decode_pools]
    p_min, p_max = min(p_flops), max(p_flops)
    d_min, d_max = min(d_membw), max(d_membw)
    p_rank = (p_flops[i] - p_min) / (p_max - p_min + 1e-6)
    d_rank = (d_membw[j] - d_min) / (d_max - d_min + 1e-6)
    return p_rank + d_rank


def score_min_network(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：选网络延迟最小的路径，KV cache 传得快。"""
    pid_p = prefill_pools[i].pool_id
    pid_d = decode_pools[j].pool_id
    ns = network_states.get((pid_p, pid_d))
    lat = float(ns.latency) if (ns and np.isfinite(ns.latency)
                                 and ns.latency < 1e5) else 100.0
    return -lat


def score_capability_match(i, j, prefill_pools, decode_pools,
                            network_states, state):
    """哲学：请求大小与池能力匹配。

    大请求 → 强池（避免排队）
    小请求 → 弱池（避免浪费）
    """
    p_flops = prefill_pools[i].flops
    d_membw = decode_pools[j].mem_bw
    p_max = max([p.flops for p in prefill_pools]) + 1e-6
    d_max = max([d.mem_bw for d in decode_pools]) + 1e-6

    p_cap = p_flops / p_max
    d_cap = d_membw / d_max

    # state[0] 是 input_rank（请求大小）
    req_size = float(state[0]) if state is not None else 0.5

    p_match = 1.0 - abs(p_cap - req_size)
    d_match = 1.0 - abs(d_cap - req_size)
    return p_match + d_match


def score_balanced(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：同时考虑负载均衡 + 跨池延迟。"""
    p_loads = [min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools]
    d_loads = [min(max(d.compute_load, 0.0), 1.0) for d in decode_pools]
    p_dev = abs(p_loads[i] - np.mean(p_loads))
    d_dev = abs(d_loads[j] - np.mean(d_loads))

    pid_p = prefill_pools[i].pool_id
    pid_d = decode_pools[j].pool_id
    ns = network_states.get((pid_p, pid_d))
    lat = float(ns.latency) if (ns and np.isfinite(ns.latency)
                                 and ns.latency < 1e5) else 100.0

    return -(p_dev + d_dev + lat / 20.0)


def score_max_kv(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：选 KV 空间最大的池。"""
    d = decode_pools[j]
    return d.mem_bw * (1.0 - min(max(d.compute_load, 0.0), 1.0))


def score_random(i, j, prefill_pools, decode_pools, network_states, state):
    """哲学：完全随机，用于探索。"""
    return 0.0


# ============================================================
# 策略池注册表
# ============================================================

STRATEGY_POOL = {
    "min_load": {
        "fn": score_min_load,
        "philosophy": "选最空闲池，减少排队",
    },
    "max_compute": {
        "fn": score_max_compute,
        "philosophy": "选最强算力",
    },
    "min_network": {
        "fn": score_min_network,
        "philosophy": "选最低网络延迟",
    },
    "capability_match": {
        "fn": score_capability_match,
        "philosophy": "请求大小匹配池能力",
    },
    "balanced": {
        "fn": score_balanced,
        "philosophy": "负载均衡 + 网络延迟",
    },
    "max_kv": {
        "fn": score_max_kv,
        "philosophy": "选最大 KV 空间",
    },
    "random": {
        "fn": score_random,
        "philosophy": "随机探索",
    },
}


# ============================================================
# 启用列表管理
# ============================================================

_ACTIVE_STRATEGIES: List[str] = []


def set_active_strategies(names: List[str]):
    """设置启用哪些策略，由 algorithm.py 的 __init__ 调用。"""
    global _ACTIVE_STRATEGIES
    valid = [n for n in names if n in STRATEGY_POOL]
    invalid = [n for n in names if n not in STRATEGY_POOL]
    if invalid:
        logging.warning("[CTS-Strategies] Unknown ignored: %s", invalid)

    if not valid:
        valid = ["min_network", "balanced", "min_load", "random"]
        logging.warning("[CTS-Strategies] No valid, using default: %s", valid)

    _ACTIVE_STRATEGIES = valid
    logging.info("[CTS-Strategies] Active (%d): %s", len(valid), valid)


def get_active_strategies() -> List[str]:
    return _ACTIVE_STRATEGIES


def get_num_strategies() -> int:
    return len(_ACTIVE_STRATEGIES)


def score_all_pairs(strategy_idx: int, prefill_pools, decode_pools,
                     network_states, state):
    """用第 strategy_idx 个启用策略给所有池对打分。

    Returns:
        scores: List[float]
        pairs:  List[(i, j)]
    """
    if not _ACTIVE_STRATEGIES:
        raise RuntimeError(
            "Strategies not initialized. Call set_active_strategies() first."
        )
    name = _ACTIVE_STRATEGIES[strategy_idx]
    fn = STRATEGY_POOL[name]["fn"]

    scores, pairs = [], []
    for i in range(len(prefill_pools)):
        for j in range(len(decode_pools)):
            s = fn(i, j, prefill_pools, decode_pools, network_states, state)
            scores.append(float(s))
            pairs.append((i, j))
    return scores, pairs