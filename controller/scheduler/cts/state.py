"""16 维连续 state 提取 + 桶离散化（Tabular 模式用）。

State 构成:
  [0:4]   任务侧: input_rank, output_rank, input_raw, output_raw
  [4:12]  池侧:   p_flops_mean, p_load_mean, p_load_std, p_load_max,
                  d_membw_mean, d_load_mean, d_load_std, d_load_max
  [12:16] 网络侧: net_lat_mean, net_lat_std, net_bw_mean, net_bw_std

桶离散化:
  · 默认用固定阈值 [0.25, 0.5, 0.75]
  · 如果调用了 fit_bucket_edges(...)，则改用分位数边界
    （对窄分布维度更友好）
  · 边界可以通过 save_bucket_edges / load_bucket_edges 持久化
"""
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from common.schemas.identifier import InferenceIdentifier

_store = None
_config = None

# 分位数边界缓存（4 个维度 × 3 个分位点）
_BUCKET_EDGES: Optional[List[np.ndarray]] = None
_BUCKET_DIMS = [0, 5, 9, 12]


def set_state(store, config):
    global _store, _config
    _store = store
    _config = config


def get_store():
    return _store


def get_config():
    return _config


# ---------- 16 维 state 提取 ----------

def extract_state(
    identifier: InferenceIdentifier,
    prefill_pools: List[PoolInfo],
    decode_pools: List[PoolInfo],
    network_states: Dict[Tuple[int, int], PoolNetworkState],
) -> np.ndarray:
    """提取 16 维连续状态向量。"""
    # ---- 任务侧 4 维 ----
    input_rank = float(identifier.input_idx) / 31.0
    output_rank = float(identifier.output_idx) / 63.0
    input_raw = (float(identifier.input_idx) + 1.0) / 32.0
    output_raw = (float(identifier.output_idx) + 1.0) / 20.0

    # ---- 池侧 8 维 ----
    if prefill_pools:
        p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
        p_load = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32)
        p_flops_mean = float(p_flops.mean()) / 200.0
        p_load_mean = float(p_load.mean())
        p_load_std = float(p_load.std())
        p_load_max = float(p_load.max())
    else:
        p_flops_mean = p_load_mean = p_load_std = p_load_max = 0.0

    if decode_pools:
        d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
        d_load = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32)
        d_membw_mean = float(d_membw.mean()) / 800.0
        d_load_mean = float(d_load.mean())
        d_load_std = float(d_load.std())
        d_load_max = float(d_load.max())
    else:
        d_membw_mean = d_load_mean = d_load_std = d_load_max = 0.0

    # ---- 网络侧 4 维 ----
    n_lat, n_bw = [], []
    for ns in network_states.values():
        if np.isfinite(ns.latency) and ns.latency < 1e5:
            n_lat.append(ns.latency)
            n_bw.append(ns.bandwidth)

    if n_lat:
        n_lat_arr = np.array(n_lat, dtype=np.float32)
        n_bw_arr = np.array(n_bw, dtype=np.float32)
        net_lat_mean = float(n_lat_arr.mean()) / 20.0
        net_lat_std = float(n_lat_arr.std()) / 20.0
        net_bw_mean = float(n_bw_arr.mean()) / 40.0
        net_bw_std = float(n_bw_arr.std()) / 40.0
    else:
        net_lat_mean = net_lat_std = net_bw_mean = net_bw_std = 0.0

    return np.array([
        input_rank, output_rank, input_raw, output_raw,
        p_flops_mean, p_load_mean, p_load_std, p_load_max,
        d_membw_mean, d_load_mean, d_load_std, d_load_max,
        net_lat_mean, net_lat_std, net_bw_mean, net_bw_std,
    ], dtype=np.float32)


# ---------- 分位数边界拟合 ----------

def fit_bucket_edges(all_states: np.ndarray) -> None:
    """用一批 state 拟合分位数边界。"""
    global _BUCKET_EDGES
    if all_states is None or len(all_states) == 0:
        logging.warning("[CTS] fit_bucket_edges: empty states, skip")
        return

    edges_list = []
    for d in _BUCKET_DIMS:
        vals = all_states[:, d]
        edges = np.percentile(vals, [25, 50, 75])
        if edges[0] == edges[-1]:
            edges = edges + np.array([-0.01, 0.0, 0.01])
        edges_list.append(edges)

    _BUCKET_EDGES = edges_list

    logging.info("[CTS] bucket edges fitted:")
    for d, e in zip(_BUCKET_DIMS, edges_list):
        logging.info("  dim %2d: [%.4f, %.4f, %.4f]", d, e[0], e[1], e[2])


def reset_bucket_edges() -> None:
    """清空拟合的边界，恢复默认固定阈值。"""
    global _BUCKET_EDGES
    _BUCKET_EDGES = None


def save_bucket_edges() -> Optional[List[List[float]]]:
    """返回当前拟合的边界（用于保存到 checkpoint）。

    Returns:
        None 如果没拟合过；否则返回 list of list（可 pickle）
    """
    if _BUCKET_EDGES is None:
        return None
    return [e.tolist() for e in _BUCKET_EDGES]


def load_bucket_edges(edges: Optional[List[List[float]]]) -> None:
    """从 checkpoint 恢复拟合的边界。"""
    global _BUCKET_EDGES
    if edges is None:
        logging.info("[CTS] load_bucket_edges: no edges to load")
        return
    _BUCKET_EDGES = [np.array(e, dtype=np.float64) for e in edges]
    logging.info("[CTS] bucket edges restored from checkpoint:")
    for d, e in zip(_BUCKET_DIMS, _BUCKET_EDGES):
        logging.info("  dim %2d: [%.4f, %.4f, %.4f]", d, e[0], e[1], e[2])


# ---------- 桶离散化 ----------

def state_bucket(state: np.ndarray) -> int:
    """把 16 维 state 映射到 [0, 255] 的桶索引。"""
    if _BUCKET_EDGES is None:
        # 兜底：固定阈值
        def bucket_4(v):
            if v < 0.25: return 0
            if v < 0.50: return 1
            if v < 0.75: return 2
            return 3

        b0 = bucket_4(float(state[0]))
        b1 = bucket_4(float(state[5]))
        b2 = bucket_4(float(state[9]))
        b3 = bucket_4(min(float(state[12]), 0.99))
        return b0 * 64 + b1 * 16 + b2 * 4 + b3

    # 分位数边界
    b = 0
    for i, d in enumerate(_BUCKET_DIMS):
        e = _BUCKET_EDGES[i]
        sub = int(np.searchsorted(e, float(state[d])))
        b = b * 4 + min(sub, 3)
    return b