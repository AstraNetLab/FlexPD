"""Pointwise Scorer 一级调度算法（simulator_v5 contextual bandit 的实机实现）。

决策流程与仿真侧完全一致：
1. 为每个 (Prefill 池, Decode 池) 候选构造一行 11 维特征；
2. 把整张特征矩阵喂给逐候选打分 MLP，得到每个候选的分数；
3. 在分数排名前 topk 的候选里随机选一个（topk=1 即贪心）。

特征口径对齐 ``simulator_v5/rl/bandit_features.py``（BANDIT_FEATURE_VERSION=6）：
    [0] log1p(prompt_tokens)        [1] log1p(response_tokens)
    [2] log1p(P flops)              [3] log1p(D mem_bw)     [4] log1p(链路带宽 Mbps)
    [5] p_match  [6] n_match  [7] d_match
    [8] p_health [9] d_health [10] net_health
```
匹配度 = 1 - PSO 非对称容量损失；健康度 = 1 - s(负载)，s(x)=x/(1+x)；
链路健康度 = 1/(1+占用率)，永不塌缩为 0。能力项不乘实例数。
```
"""
import bisect
import json
import logging
import random
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier import InferenceIdentifier
from models import DEFAULT_OUTPUT_TOKENS

from .config import PointwiseConfig
from .scorer import FEATURE_NAMES, FEATURE_VERSION, PointwiseBanditScorer, load_checkpoint

log = logging.getLogger(__name__)

# ---------------- 全局单例（configure 时初始化） ----------------
_model: Optional[PointwiseBanditScorer] = None
_model_device: str = "cpu"
_config: Optional[PointwiseConfig] = None
_prompt_ranker: Optional["RequestRanker"] = None
_response_ranker: Optional["RequestRanker"] = None
_logger: Optional["ScheduleLogger"] = None


# ---------------------------------------------------------------------------
# 特征工具（与 simulator_v5 逐位对齐）
# ---------------------------------------------------------------------------
class RequestRanker:
    """滑动窗口分位计算器（窗口 500，与训练侧 REQUEST_RANK_WINDOW 一致）。"""

    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self.history_queue: deque = deque()
        self.sorted_values: List[int] = []

    def get_rank_after_update(self, value: int) -> float:
        if len(self.history_queue) >= self.window_size:
            old = self.history_queue.popleft()
            idx = bisect.bisect_left(self.sorted_values, old)
            if idx < len(self.sorted_values) and self.sorted_values[idx] == old:
                self.sorted_values.pop(idx)
        self.history_queue.append(value)
        bisect.insort(self.sorted_values, value)
        if not self.sorted_values:
            return 0.5
        idx = bisect.bisect_left(self.sorted_values, value)
        return max(min(idx / len(self.sorted_values), 0.99), 0.01)


def _clamp(v, lo, hi):
    return max(min(float(v), hi), lo)


def _saturate(x: float) -> float:
    """负载单调压缩 x/(1+x)，保留过载区梯度。"""
    x = max(0.0, float(x))
    return x / (1.0 + x)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """PSO 非对称容量损失：容量不足全额罚，容量过剩只罚一半。"""
    diff = float(capacity_rank) - float(request_rank)
    return 0.5 * diff if diff >= 0 else -diff


def _build_rank_map(values) -> List[float]:
    """值归一化到 0.01~0.99（分母为当前候选集合内的最大值）。"""
    vals = [max(float(v), 0.0) for v in values]
    max_v = max(vals) if vals else 0.0
    if max_v <= 0:
        return [0.5 for _ in vals]
    return [_clamp(v / max_v, 0.01, 0.99) for v in vals]


def _log1p(x: float) -> float:
    return float(np.log1p(max(0.0, float(x))))


def _kv_transfer_ms(tokens: int, bandwidth_mbps: float, rtt_ms: float = 0.0) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    kv_bytes = max(1, int(tokens)) * (_config.kv_bytes_per_token if _config else 57344) * \
               (_config.compress_factor if _config else 1.0)
    return rtt_ms + (kv_bytes * 8.0) / (bandwidth_mbps * 1000.0)


# ---------------------------------------------------------------------------
# 调度日志
# ---------------------------------------------------------------------------
class ScheduleLogger:
    """把每一次（或每 N 次）调度决策完整落盘为 JSONL。

    记录三类信息，便于事后逐决策复盘：
    1. 原始指标：请求原始长度、所有 P/D 池的全部字段、所有链路的全部字段；
    2. 模型输入：未做 running 标准化的 11 维特征 + 标准化后的值；
    3. 模型输出：每个候选的分数、topk 候选、最终选中的配对。

    两个独立的粒度旋钮：
    - ``sample_every_n``：每 N 次调度**记录** 1 条（1 = 全记）；
    - ``flush_every_n``：每积累 N 条记录才**写盘刷盘** 1 次（1 = 每条都落盘）。
    记录本身只是在内存里拼字符串，落盘才是 I/O 开销，所以可以把
    ``sample_every_n=1`` 与 ``flush_every_n=64`` 组合：一条不丢，但磁盘只被打扰 1/64。
    ``flush_interval_s`` 是按时间的兜底，防止低负载下缓冲区久不落盘。
    """

    MAX_BUFFER = 5000

    def __init__(self, path: str, sample_every_n: int = 1, flush_every_n: int = 1,
                 flush_interval_s: float = 5.0, feature_names: bool = True,
                 only_pairs: Optional[List[str]] = None):
        self.path = Path(path)
        self.sample_every_n = max(1, int(sample_every_n))
        self.flush_every_n = max(1, int(flush_every_n))
        self.flush_interval_s = max(0.0, float(flush_interval_s))
        self.feature_names = bool(feature_names)
        self.only_pairs = set(only_pairs or [])
        self._seq = 0
        self._buf: List[str] = []
        self._last_flush = time.monotonic()
        self._fh = None
        self._open()

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        if self.feature_names:
            self._append({
                "type": "meta",
                "ts": datetime.now().isoformat(timespec="seconds"),
                "feature_version": FEATURE_VERSION,
                "feature_dim": len(FEATURE_NAMES),
                "feature_names": list(FEATURE_NAMES),
                "sample_every_n": self.sample_every_n,
                "flush_every_n": self.flush_every_n,
            })
            self._flush(force=True)

    def _append(self, obj: dict) -> None:
        """只做内存拼接，不落盘。"""
        self._buf.append(json.dumps(obj, ensure_ascii=False))
        self._maybe_flush()

    def _maybe_flush(self, force: bool = False) -> None:
        if not self._buf or self._fh is None:
            return
        now = time.monotonic()
        if (force
                or len(self._buf) >= self.flush_every_n
                or len(self._buf) >= self.MAX_BUFFER
                or now - self._last_flush >= self.flush_interval_s):
            self._flush(force=True)

    def _flush(self, force: bool = False) -> None:
        if not self._buf or self._fh is None:
            return
        self._fh.write("\n".join(self._buf) + "\n")
        if force:
            self._fh.flush()
        self._buf.clear()
        self._last_flush = time.monotonic()

    def tick(self) -> int:
        """每次调度调用一次，返回自增序号。"""
        self._seq += 1
        return self._seq

    def should_write(self) -> bool:
        """本轮是否**记录**（采样旋钮）。"""
        return self._seq % self.sample_every_n == 0

    def write(self, record: dict) -> None:
        self._append(record)

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._flush(force=True)
                self._fh.close()
            finally:
                self._fh = None


def _pool_snapshot(p: PoolInfo) -> dict:
    """池的全部原始字段（含静态能力与实时聚合指标）。"""
    return {
        "pool_id": p.pool_id,
        "pool_type": p.pool_type.value,
        "ip": p.ip,
        "port": p.port,
        "region": p.region,
        "machine_id": p.machine_id,
        "instance_count": p.instance_count,
        "flops": p.flops,
        "mem_bw": p.mem_bw,
        "compute_load": p.compute_load,
        "nic_load": p.nic_load,
        "nic_bandwidth": p.nic_bandwidth,
        "max_nic_bandwidth": p.max_nic_bandwidth,
        "max_prompt_throughput": p.max_prompt_throughput,
        "max_decode_req_num": p.max_decode_req_num,
        "pcie_tx_mbps": p.pcie_tx_mbps,
        "pcie_rx_mbps": p.pcie_rx_mbps,
        "pcie_available_mbps": p.pcie_available_mbps,
        "pcie_rtt_ms": p.pcie_rtt_ms,
        "gpu_util": p.gpu_util,
        "gpu_mem_usage": p.gpu_mem_usage,
        "model_name": p.model_name,
    }


def _link_snapshot(ns: Optional[PoolNetworkState]) -> Optional[dict]:
    if ns is None:
        return None
    return {
        "prefill_pool_id": ns.prefill_pool_id,
        "decode_pool_id": ns.decode_pool_id,
        "bandwidth": ns.bandwidth,
        "max_bandwidth": ns.max_bandwidth,
        "latency": ns.latency,
        "same_machine": ns.same_machine,
        "pcie_bandwidth": ns.pcie_bandwidth,
        "pcie_rtt_ms": ns.pcie_rtt_ms,
    }


class Algorithm:
    """Pointwise Scorer 一级调度：逐候选打分 → topk 随机选。"""

    def select(self, prefill_pools, decode_pools, network_states, task):
        if _model is None:
            log.warning("[pointwise] 模型未加载，回退到 %s",
                        _config.fallback_algorithm if _config else "pso_direct")
            return self._fallback(prefill_pools, decode_pools, network_states, task)
        try:
            return self._select_impl(prefill_pools, decode_pools, network_states, task)
        except Exception as e:
            log.error("[pointwise] 推理异常，回退到 PSO: %s", e, exc_info=True)
            return self._fallback(prefill_pools, decode_pools, network_states, task)

    def _fallback(self, prefill_pools, decode_pools, network_states, task):
        from controller.scheduler.pso_direct import Algorithm as PSOAlgorithm
        return PSOAlgorithm().select(prefill_pools, decode_pools, network_states, task)

    # ------------------------------------------------------------------
    def _select_impl(self, prefill_pools: List[PoolInfo], decode_pools: List[PoolInfo],
                     network_states, task: SchedulingTask) -> Tuple[PoolInfo, PoolInfo]:
        import torch

        ident: InferenceIdentifier = task.identifier
        prompt_tokens = ident.decode_input_tokens()
        gen_tokens = ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS)

        if _prompt_ranker is None or _response_ranker is None:
            reset_ranker()

        # 请求规模分位（匹配度用；与训练侧同一套滑窗）
        prompt_rank = _prompt_ranker.get_rank_after_update(prompt_tokens)
        response_rank = _response_ranker.get_rank_after_update(gen_tokens)

        M = len(prefill_pools)
        N = len(decode_pools)
        if M == 0 or N == 0:
            return self._fallback(prefill_pools, decode_pools, network_states, task)

        # ---- 绝对能力 rank（prefill 用 flops，decode 用 mem_bw） ----
        p_ranks = _build_rank_map([p.flops for p in prefill_pools])
        d_ranks = _build_rank_map([d.mem_bw for d in decode_pools])

        p_loads = [float(p.compute_load or 0.0) for p in prefill_pools]
        d_loads = [float(d.compute_load or 0.0) for d in decode_pools]

        # ---- 遍历候选，收集链路原始量与派生量 ----
        net_map = network_states or {}
        rows: List[Tuple[int, int, PoolInfo, PoolInfo, Optional[PoolNetworkState]]] = []
        net_times: List[float] = []
        link_utils: List[float] = []
        link_bws: List[float] = []

        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns: Optional[PoolNetworkState] = net_map.get((p.pool_id, d.pool_id))
                max_bw = float(ns.max_bandwidth if ns else 0.0)
                rtt_ms = float(ns.latency if ns else 0.0)
                if max_bw <= 0 and ns is not None:
                    max_bw = float(ns.pcie_bandwidth if ns.same_machine else ns.bandwidth)
                net_times.append(_kv_transfer_ms(prompt_tokens, max_bw, rtt_ms))
                avail = float(ns.bandwidth if ns else 0.0)
                link_utils.append(_clamp(1.0 - avail / max_bw, 0.0, 1.0) if max_bw > 0 else 0.0)
                link_bws.append(max_bw)
                rows.append((i, j, p, d, ns))

        # ---- 网络耗时 min-max 分位（越快 rank 越高） ----
        finite = [t for t in net_times if t != float("inf")]
        min_t = min(finite) if finite else 0.0
        max_t = max(finite) if finite else 0.0
        denom = max(1e-9, max_t - min_t)
        net_ranks = [
            0.5 if t == float("inf") else _clamp(1.0 - (t - min_t) / denom, 0.01, 0.99)
            for t in net_times
        ]

        # ---- 构造 11 维特征 ----
        n_cand = len(rows)
        feats = np.zeros((n_cand, len(FEATURE_NAMES)), dtype=np.float32)
        log_prompt = _log1p(prompt_tokens)
        log_response = _log1p(gen_tokens)
        for idx, (i, j, p, d, _ns) in enumerate(rows):
            p_loss = _capacity_loss(p_ranks[i], prompt_rank)
            d_loss = _capacity_loss(d_ranks[j], response_rank)
            n_loss = _capacity_loss(net_ranks[idx], prompt_rank)
            feats[idx] = [
                log_prompt,
                log_response,
                _log1p(float(p.flops or 0.0)),
                _log1p(float(d.mem_bw or 0.0)),
                _log1p(link_bws[idx]),
                _clamp(1.0 - p_loss, 0.0, 1.0),
                _clamp(1.0 - n_loss, 0.0, 1.0),
                _clamp(1.0 - d_loss, 0.0, 1.0),
                _clamp(1.0 - _saturate(p_loads[i]), 0.0, 1.0),
                _clamp(1.0 - _saturate(d_loads[j]), 0.0, 1.0),
                1.0 / (1.0 + link_utils[idx]),
            ]

        # ---- 模型推理 ----
        with torch.no_grad():
            scores = _model.score(feats)

        # ---- topk 随机选 ----
        topk = max(1, _config.topk if _config else 1)
        k = min(topk, len(scores))
        top_indices = np.argsort(-scores)[:k].tolist()
        chosen_idx = int(random.choice(top_indices))
        _, _, p, d, ns = rows[chosen_idx]

        if _logger is not None:
            self._log_decision(
                task, ident, prompt_tokens, gen_tokens, prefill_pools, decode_pools,
                rows, feats, scores, top_indices, chosen_idx,
            )
        return p, d

    # ------------------------------------------------------------------
    def _log_decision(self, task, ident, prompt_tokens, gen_tokens,
                      prefill_pools, decode_pools, rows, feats, scores,
                      top_indices, chosen_idx) -> None:
        seq = _logger.tick()
        if not _logger.should_write():
            return
        normalized = _model.normalize(feats)
        cands = []
        for idx, (_i, _j, p, d, ns) in enumerate(rows):
            name = f"{p.ip}:{p.port}->{d.ip}:{d.port}"
            if _logger.only_pairs and name not in _logger.only_pairs:
                continue
            cands.append({
                "slot": idx,
                "prefill_pool_id": p.pool_id,
                "decode_pool_id": d.pool_id,
                "raw_features": [round(float(x), 6) for x in feats[idx]],
                "normalized_features": [round(float(x), 6) for x in normalized[idx]],
                "score": round(float(scores[idx]), 6),
                "link": _link_snapshot(ns),
            })
        if _logger.only_pairs and not cands:
            return
        chosen_p, chosen_d = rows[chosen_idx][2], rows[chosen_idx][3]
        _logger.write({
            "type": "decision",
            "seq": seq,
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "task_id": task.task_id,
            "user_ip": task.user_ip,
            "identifier_hex": task.identifier_hex,
            "request": {
                "prompt_tokens": int(prompt_tokens),
                "response_tokens": int(gen_tokens),
                "raw_identifier": str(ident),
            },
            "pools": {
                "prefill": [_pool_snapshot(p) for p in prefill_pools],
                "decode": [_pool_snapshot(d) for d in decode_pools],
            },
            "candidates": cands,
            "topk": int(max(1, _config.topk if _config else 1)),
            "top_slots": [int(x) for x in top_indices],
            "chosen": {
                "slot": int(chosen_idx),
                "prefill_pool_id": chosen_p.pool_id,
                "decode_pool_id": chosen_d.pool_id,
                "score": round(float(scores[chosen_idx]), 6),
            },
        })


# ---------------------------------------------------------------------------
# 配置入口
# ---------------------------------------------------------------------------
def reset_ranker(window: int = 500) -> None:
    global _prompt_ranker, _response_ranker
    _prompt_ranker = RequestRanker(window)
    _response_ranker = RequestRanker(window)


def open_logger(config: PointwiseConfig) -> None:
    """按配置打开/关闭调度日志（热切换时重建）。"""
    global _logger
    if _logger is not None:
        _logger.close()
        _logger = None
    if not config.log_enabled:
        return
    try:
        _logger = ScheduleLogger(
            config.log_path,
            sample_every_n=config.log_every_n,
            flush_every_n=config.log_flush_every_n,
            flush_interval_s=config.log_flush_interval_s,
            feature_names=config.log_feature_names,
            only_pairs=config.log_only_pairs,
        )
        log.info("[pointwise] 调度日志已开启: %s (sample_every_n=%d, flush_every_n=%d)",
                 config.log_path, config.log_every_n, config.log_flush_every_n)
    except Exception as exc:                                   # noqa: BLE001
        log.error("[pointwise] 调度日志打开失败，已关闭: %s", exc)
        _logger = None


def close_logger() -> None:
    global _logger
    if _logger is not None:
        _logger.close()
        _logger = None


def set_model(model: Optional[PointwiseBanditScorer]) -> None:
    global _model
    _model = model


def use_checkpoint(config: PointwiseConfig) -> None:
    """加载模型；失败时把 _model 置空，运行期自动回退。"""
    global _model, _model_device
    _model_device = config.device
    if not config.checkpoint_path:
        log.error("[pointwise] 未配置 checkpoint_path，将回退到 %s", config.fallback_algorithm)
        _model = None
        return
    try:
        model = load_checkpoint(config.checkpoint_path, map_location=config.device)
        _model = model.to(config.device)
        log.info("[pointwise] 模型加载成功: %s (device=%s, feat_dim=%d)",
                 config.checkpoint_path, config.device, model.feat_dim)
    except Exception as exc:                                   # noqa: BLE001
        log.error("[pointwise] 模型加载失败: %s，将回退到 %s", exc,
                  config.fallback_algorithm, exc_info=True)
        _model = None


__all__ = ["Algorithm", "ScheduleLogger", "open_logger", "close_logger",
           "reset_ranker", "use_checkpoint", "set_model"]
