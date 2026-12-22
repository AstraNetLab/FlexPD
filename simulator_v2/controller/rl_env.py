"""RL 环境：把联合事件驱动仿真剥开为 bandit 视角的 reset/step/clone 接口。

阶段一目标：
- 对外暴露 BanditEnv.reset() / step() / clone()
- 保留原 simulate() 作为薄封装，所有 6 个现有策略结果完全不变
- deepcopy 安全

注意：本文件不修改 slo_instance_scheduler.py，也不修改 vLLM 执行器。
"""

from __future__ import annotations

import copy
import heapq
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from .controller_bandwidth_simulation import (
        DECODE_POOLS,
        DECODE_RANKS,
        DEFAULT_DATASET,
        PREFILL_POOLS,
        PREFILL_RANKS,
        QWEN25_7B_KV_BYTES_PER_TOKEN,
        clamp,
        is_local_pair,
        link_bandwidth_mbps,
    )
    from ..gateway.slo_instance_scheduler import (
        SLOAwareDecodePoolSimulator,
        SLOAwarePrefillPoolSimulator,
        load_tpot_profile,
        load_ttft_profile,
    )
except ImportError:
    from controller_bandwidth_simulation import (
        DECODE_POOLS,
        DECODE_RANKS,
        DEFAULT_DATASET,
        PREFILL_POOLS,
        PREFILL_RANKS,
        QWEN25_7B_KV_BYTES_PER_TOKEN,
        clamp,
        is_local_pair,
        link_bandwidth_mbps,
    )
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from gateway.slo_instance_scheduler import (  # type: ignore
        SLOAwareDecodePoolSimulator,
        SLOAwarePrefillPoolSimulator,
        load_tpot_profile,
        load_ttft_profile,
    )

# SLO 统一配置：训练/评估/对比共用同一个 TTFT SLO
try:
    from .slo_config import SLO_TTFT_MS
except ImportError:
    from slo_config import SLO_TTFT_MS  # type: ignore


PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profile"
DIST_SERVE_DIRECT_PREFILL_BATCH_TOKENS = 4096

# 所有合法的 (P, D) 配对，顺序固定，对应 action_idx 0..N-1
PAIRS: List[Tuple[str, str]] = [(p, d) for p in PREFILL_POOLS for d in DECODE_POOLS]

# 请求规模分位的滑窗长度。PSO 默认 2000，但单 episode 只有 limit（约 1000）个请求，
# 2000 的窗口永远不会滑动；取 300 让窗口真正随流量组成滚动（与 PSO 在长流中的行为一致）。
REQUEST_RANK_WINDOW = 300


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class CompletedRecord:
    """一个请求的完成记录，用于计算 bandit reward。"""
    request_id: str
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    slo_ttft_ms: float
    slo_tpot_ms: float
    slo_e2e_ms: float
    # goodput 口径：输入 prompt token 与输出 response token 都计入
    prompt_tokens: int = 0
    response_tokens: int = 0
    # 完成时刻（仿真毫秒），用于日志侧统计整轮实测 goodput
    completed_ms: float = 0.0


@dataclass
class Observation:
    """决策点观察。"""
    state: np.ndarray            # shape (5,)
    pair_feats: np.ndarray       # shape (N, 10)
    mask: np.ndarray             # shape (N,)
    current_request: Optional[dict]   # 当前 arrival 请求原始 payload
    pair_names: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class StepResult:
    observation: Optional[Observation]
    completed: List[CompletedRecord]
    done: bool


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def profile_path(machine: str, kind: str) -> Path:
    if kind == "ttft":
        return PROFILE_ROOT / f"profile_{machine}" / "TTFT_predictor" / "artifacts" / "prefill_ttft_regressor.pkl"
    return PROFILE_ROOT / f"profile_{machine}" / "TPOT_predictor" / "artifacts" / "decode_tpot_regressor.pkl"


def build_prefill_pools(max_num_batched_tokens: int, instance_policy: str):
    return {
        name: SLOAwarePrefillPoolSimulator(
            name,
            load_ttft_profile(profile_path(spec.machine, "ttft")),
            instance_count=2,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=instance_policy,
        )
        for name, spec in PREFILL_POOLS.items()
    }


def build_decode_pools(instance_policy: str):
    return {
        name: SLOAwareDecodePoolSimulator(
            name,
            load_tpot_profile(profile_path(spec.machine, "tpot")),
            max_decode_req_num=int(spec.max_decode_req_num),
            instance_count=2,
            policy=instance_policy,
        )
        for name, spec in DECODE_POOLS.items()
    }


def kv_transfer_ms(tokens: int, bandwidth_mbps: float, compress_factor: float) -> float:
    if bandwidth_mbps <= 0:
        return float("inf")
    bytes_ = max(1, tokens) * QWEN25_7B_KV_BYTES_PER_TOKEN * compress_factor
    return (bytes_ * 8.0) / (bandwidth_mbps * 1000.0)


# P_equiv_instances / D_equiv_instances：实例数 × 相对算力（来自 PREFILL_RANKS/DECODE_RANKS）
def compute_equiv_instances() -> Tuple[Dict[str, float], Dict[str, float]]:
    p_equiv = {name: 2.0 * PREFILL_RANKS[name] for name in PREFILL_POOLS}
    d_equiv = {name: 2.0 * DECODE_RANKS[name] for name in DECODE_POOLS}
    return p_equiv, d_equiv


P_EQUIV_INSTANCES, D_EQUIV_INSTANCES = compute_equiv_instances()
MAX_P_EQUIV = max(P_EQUIV_INSTANCES.values())
MAX_D_EQUIV = max(D_EQUIV_INSTANCES.values())


# learned_scorer 的模型单例缓存：避免每个 arrival 重复 torch.load
_SCORER_CACHE: Dict[str, object] = {}


def _get_loaded_scorer(model_path=None):
    """按路径懒加载 PairwiseScorer，进程内缓存。"""
    from pathlib import Path as _Path

    if model_path is None:
        path = _Path(__file__).resolve().parents[1] / "checkpoints" / "latest.pt"
    else:
        path = _Path(model_path)
    key = str(path.resolve())
    if key not in _SCORER_CACHE:
        try:
            from .pairwise_scorer import load_checkpoint
        except ImportError:
            from pairwise_scorer import load_checkpoint
        _SCORER_CACHE[key] = load_checkpoint(path)
    return _SCORER_CACHE[key]


# ---------------------------------------------------------------------------
# BanditEnv
# ---------------------------------------------------------------------------

class BanditEnv:
    """单步 bandit 视角的联合仿真环境。

    每次 step() 处理一个 arrival 决策点，然后推进事件直到下一个 arrival 或堆空。
    """

    def __init__(self):
        self.policy: str = "round_robin"

    # ------------------------------------------------------------------ reset

    def reset(self, seed: int = 0, limit: int = 1000, qps: float = 200, dataset=None, args=None) -> Observation:
        """初始化并推进到第一个 arrival。"""
        # ---- 参数归一化 ----
        if args is None:
            from types import SimpleNamespace
            args = SimpleNamespace(
                dataset=dataset if dataset is not None else DEFAULT_DATASET,
                limit=limit,
                qps=qps,
                scenario="dynamic",
                time_scale=None,
                slo_ttft_ms=SLO_TTFT_MS,
                slo_tpot_ms=20.0,
                slo_e2e_ms=21500.0,
                max_num_batched_tokens=4096,
                distserve_prefill_batch_tokens=2048,
                local_bandwidth_mbps=36000.0,
                cross_bandwidth_mbps=1000.0,
                compress_factor=1.0,
                policy=self.policy,
            )
        self.args = args
        self.policy = args.policy

        # 若通过 args 传入，优先使用 args 中的 limit/qps
        limit = getattr(args, "limit", limit)
        qps = getattr(args, "qps", qps)

        time_scale = args.time_scale if args.time_scale else (100.0 if args.scenario == "burst" else 1.0)
        qps_val = qps if qps and qps > 0 else None

        try:
            from .joint_controller_instance_simulation import instance_policies_for_controller_policy
        except ImportError:
            from joint_controller_instance_simulation import instance_policies_for_controller_policy
        prefill_instance_policy, decode_instance_policy = instance_policies_for_controller_policy(
            args.policy,
            getattr(args, "instance_prefill_policy", None),
            getattr(args, "instance_decode_policy", None),
        )
        prefill_max_num_batched_tokens = (
            DIST_SERVE_DIRECT_PREFILL_BATCH_TOKENS
            if args.policy == "distserve"
            else args.max_num_batched_tokens
        )

        # ---- 拓扑与 profile ----
        self.prefill_pools = build_prefill_pools(prefill_max_num_batched_tokens, prefill_instance_policy)
        self.decode_pools = build_decode_pools(decode_instance_policy)
        self.prefill_profiles = {
            name: load_ttft_profile(profile_path(spec.machine, "ttft"))
            for name, spec in PREFILL_POOLS.items()
        }
        self.decode_profiles = {
            name: load_tpot_profile(profile_path(spec.machine, "tpot"))
            for name, spec in DECODE_POOLS.items()
        }

        # ---- 运行状态 ----
        self.events: List = []
        self._event_seq = 0
        self._rr_index = 0

        try:
            from .joint_controller_instance_simulation import RequestRanker
        except ImportError:
            from joint_controller_instance_simulation import RequestRanker
        self.prompt_ranker = RequestRanker(window_size=REQUEST_RANK_WINDOW)
        self.decode_ranker = RequestRanker(window_size=REQUEST_RANK_WINDOW)
        # 每个请求的 (prompt_rank, response_rank) 只算一次：
        # _build_observation 可能被 peek/step 重复调用，重复 rank_after_update
        # 会污染滑动窗口并让同一个请求拿到不同分位。
        self._rank_cache: Dict[str, Tuple[float, float]] = {}

        self.pair_counts: Counter = Counter()
        self.prefill_instance_counts: Counter = Counter()
        self.decode_instance_counts: Counter = Counter()
        self.network_bytes: defaultdict = defaultdict(float)
        self.network_busy_ms: defaultdict = defaultdict(float)
        self.network_available_ms: defaultdict = defaultdict(float)
        self.network_loads: Dict[Tuple[str, str], float] = {
            (p, d): 0.0 for p in PREFILL_POOLS for d in DECODE_POOLS
        }
        self.network_active_mbps: defaultdict = defaultdict(float)
        self.selected_pairs: Dict[str, Tuple[str, str]] = {}
        self.event_counts: Counter = Counter()
        self.prefill_completions: Dict = {}
        self.decode_completions: Dict = {}
        self.distserve_pending: deque = deque()
        self.distserve_dispatch_scheduled = False

        # ---- 加载请求并 push 事件 ----
        raw_requests = list(self._iter_dataset(args.dataset, limit, qps_val, time_scale))
        self.request_by_id = {
            rid: (arrival, prompt, response) for rid, arrival, prompt, response in raw_requests
        }
        for request_id, arrival_ms, prompt_tokens, response_tokens in raw_requests:
            self._push_event(
                arrival_ms, "arrival",
                {
                    "request_id": request_id,
                    "arrival_ms": arrival_ms,
                    "prompt_tokens": prompt_tokens,
                    "response_tokens": response_tokens,
                },
            )

        self.raw_requests = raw_requests

        # ---- deepcopy 安全断言 ----
        self._assert_deepcopy_safe()

        # ---- 推进到第一个 arrival ----
        return self._advance_to_next_arrival()

    # ------------------------------------------------------------------ step

    def step(self, action_idx: Optional[int] = None) -> StepResult:
        """处理当前 arrival 决策点，推进到下一个 arrival。

        参数 action_idx：
        - 对 pso_slo / round_robin / least_load / adaptive_variance：使用 PAIRS[action_idx]
        - 对 distserve / distserve_batched：忽略，内部自行处理
        - 若 action_idx 为 None 且 policy 非 distserve，按 policy 内部 select_pair_* 计算
        """
        if not self.events:
            return StepResult(observation=None, completed=[], done=True)

        completed: List[CompletedRecord] = []
        now_ms, _seq, event_type, payload = heapq.heappop(self.events)
        self.event_counts[event_type] += 1

        if event_type != "arrival":
            # 非 arrival 事件（理论上不会发生在 step 入口），处理后继续
            self._handle_event(now_ms, event_type, payload, completed)
            obs = self._advance_to_next_arrival(completed)
            return StepResult(observation=obs, completed=completed, done=obs is None)

        # ---- 处理 arrival ----
        self._handle_arrival(now_ms, payload, action_idx, completed)

        # ---- 推进到下一个 arrival ----
        obs = self._advance_to_next_arrival(completed)
        return StepResult(observation=obs, completed=completed, done=obs is None)

    # ------------------------------------------------------------------ done

    @property
    def done(self) -> bool:
        return len(self.events) == 0

    def peek_observation(self) -> Optional[Observation]:
        """查看当前堆顶 arrival 的观察（不消费事件），供推理/评估使用。"""
        if not self.events:
            return None
        _now_ms, _seq, event_type, payload = self.events[0]
        if event_type != "arrival":
            return None
        return self._build_observation(payload, _now_ms)

    # ------------------------------------------------------------------ clone

    def clone(self) -> "BanditEnv":
        return copy.deepcopy(self)

    # ================================================================ 内部

    def _push_event(self, time_ms: float, event_type: str, payload: Dict) -> None:
        self._event_seq += 1
        heapq.heappush(self.events, (time_ms, self._event_seq, event_type, payload))

    def _iter_dataset(self, dataset, limit, qps, time_scale):
        """读取数据集并生成 (request_id, 到达毫秒, prompt tokens, response tokens)。

        args.shuffle_seed 非 None 时，先取前 limit 条固定子集，再用该种子打乱这些请求
        送入仿真的先后顺序（请求集合与 timestamp 均不变，只是到达次序变化）。
        该打乱仅在 qps 模式（到达时刻由序号决定）下有效；dataset_timestamp 模式仍按
        原始时间戳排序入堆，打乱不会改变实际到达顺序。
        """
        import csv

        rows = []
        with dataset.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle), start=1):
                if limit is not None and index > limit:
                    break
                rows.append((index, row))

        shuffle_seed = getattr(self.args, "shuffle_seed", None)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(rows)

        for slot, (index, row) in enumerate(rows):
            raw_ts = float(row["Timestamp"])
            arrival_s = slot / qps if qps is not None else raw_ts / time_scale
            yield (
                f"req-{index}",
                arrival_s * 1000.0,
                max(1, int(float(row["Request tokens"]))),
                max(1, int(float(row["Response tokens"]))),
            )

    def _normalized_prefill_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                req.remaining_tokens
                for inst in pool.instances
                for req in inst.queue
            ) / max(1.0, PREFILL_POOLS[name].max_prompt_throughput)
            for name, pool in self.prefill_pools.items()
        }

    def _normalized_decode_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
                for inst in pool.instances
            ) / max(1.0, DECODE_POOLS[name].max_decode_req_num)
            for name, pool in self.decode_pools.items()
        }

    # 以下两个函数仅供 _build_observation 使用，口径与主系统 gateway 上报的
    # compute_load 一致；上面的 _normalized_* 仍保留给 pso_slo 等基线策略，
    # 避免改动它们的行为。

    def _observation_prefill_loads(self, now_ms: float) -> Dict[str, float]:
        """与主系统 prefill compute_load 同口径（clamp 0~3）：

        Σ(实例实时 prompt 吞吐) / 池级 max_prompt_throughput

        主系统 `max_prompt_throughput` 配置是每实例值、分母乘实例数；
        仿真中 PREFILL_POOLS 的常量已是池级值（2 实例），因此这里直接相除。
        保留 >1 的过载信息，主系统侧需同步去掉 min(..., 1.0) 的截断。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.prefill_pools.items():
            cap = max(1.0, float(PREFILL_POOLS[name].max_prompt_throughput))
            # prompt_throughput 是最近一批的 tokens/s；实例空闲（无批次在执行）时计 0
            tps = sum(
                inst.prompt_throughput
                for inst in pool.instances
                if inst.available_time_ms > now_ms
            )
            loads[name] = clamp(tps / cap, 0.0, 3.0)
        return loads

    def _observation_decode_loads(self) -> Dict[str, float]:
        """与主系统 decode compute_load 同口径（clamp 0~3）：

        Σ(running + waiting) / 池级 max_decode_req_num

        仿真中 `active` 即主系统的 running，`waiting` 即排队请求。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.decode_pools.items():
            cap = max(1.0, float(DECODE_POOLS[name].max_decode_req_num))
            reqs = sum(len(inst.active) + len(inst.waiting) for inst in pool.instances)
            loads[name] = clamp(reqs / cap, 0.0, 3.0)
        return loads

    # --------------------------------------------------------- 事件处理

    def _handle_arrival(self, now_ms, payload, action_idx, completed):
        try:
            from .joint_controller_instance_simulation import (
                select_pair_pso,
                select_pair_round_robin,
                select_pair_least_load,
                select_pair_max_compute,
                select_pair_adaptive_variance,
                select_distserve_prefill_instance,
                take_distserve_prefill_batch,
            )
        except ImportError:
            from joint_controller_instance_simulation import (
                select_pair_pso,
                select_pair_round_robin,
                select_pair_least_load,
                select_pair_max_compute,
                select_pair_adaptive_variance,
                select_distserve_prefill_instance,
                take_distserve_prefill_batch,
            )

        request_id = payload["request_id"]
        prompt_tokens = payload["prompt_tokens"]
        response_tokens = payload["response_tokens"]

        if self.args.policy == "distserve_batched":
            self.distserve_pending.append(payload)
            if not self.distserve_dispatch_scheduled:
                self.distserve_dispatch_scheduled = True
                self._push_event(now_ms, "distserve_dispatch", {})
            return

        if self.args.policy == "distserve":
            p_name, instance_id = select_distserve_prefill_instance(self.prefill_pools)
            self.selected_pairs[request_id] = (p_name, "")
            self.prefill_pools[p_name].enqueue_to_instance(
                instance_id, request_id, now_ms, prompt_tokens,
            )
            self.prefill_instance_counts[instance_id] += 1
            self._start_prefill_ready(p_name, now_ms)
            return

        prefill_loads = self._normalized_prefill_loads()
        decode_loads = self._normalized_decode_loads()
        req_rank, decode_req_rank = self._request_ranks(payload)

        if action_idx is not None:
            p_name, d_name = PAIRS[action_idx]
        elif self.args.policy == "pso_slo":
            p_name, d_name = select_pair_pso(
                req_rank, prompt_tokens, prefill_loads, decode_loads,
                self.network_loads, self.args,
            )
        elif self.args.policy == "round_robin":
            p_name, d_name, self._rr_index = select_pair_round_robin(self._rr_index)
        elif self.args.policy == "least_load":
            p_name, d_name = select_pair_least_load(prefill_loads, decode_loads)
        elif self.args.policy == "max_compute":
            p_name, d_name = select_pair_max_compute()
        elif self.args.policy == "adaptive_variance":
            p_name, d_name = select_pair_adaptive_variance(
                req_rank, decode_req_rank, prompt_tokens, response_tokens,
                prefill_loads, decode_loads, self.network_loads,
                self.prefill_profiles, self.decode_profiles, self.decode_pools,
                self.args,
            )
        elif self.args.policy == "learned_scorer":
            # 学习型一级调度：模型对 9 个配对的 pair 特征打分后取 argmax
            model = _get_loaded_scorer(getattr(self.args, "model_path", None))
            obs = self._build_observation(payload, now_ms)
            action = model.act(obs, deterministic=True)
            p_name, d_name = PAIRS[action]
        else:
            raise ValueError(f"unknown policy: {self.args.policy}")

        self.selected_pairs[request_id] = (p_name, d_name)
        self.pair_counts[f"{p_name}->{d_name}"] += 1
        instance_id = self.prefill_pools[p_name].enqueue(
            request_id, now_ms, prompt_tokens, self.args.slo_ttft_ms,
        )
        self.prefill_instance_counts[instance_id] += 1
        self._start_prefill_ready(p_name, now_ms)

    def _handle_event(self, now_ms, event_type, payload, completed):
        if event_type == "prefill_done":
            self._on_prefill_done(now_ms, payload, completed)
        elif event_type == "kv_start":
            self._on_kv_start(payload)
        elif event_type == "kv_done":
            self._on_kv_done(now_ms, payload, completed)
        elif event_type == "decode_step_done":
            self._on_decode_step_done(now_ms, payload, completed)
        elif event_type == "distserve_dispatch":
            self._on_distserve_dispatch(now_ms)
        else:
            raise ValueError(f"unknown event type: {event_type}")

    def _on_prefill_done(self, now_ms, payload, completed):
        try:
            from .joint_controller_instance_simulation import select_distserve_decode_instance
        except ImportError:
            from joint_controller_instance_simulation import select_distserve_decode_instance
        pool_name = payload["pool_name"]
        self.prefill_pools[pool_name].complete_batch(payload["instance_id"], payload["request_ids"])
        for completion in payload["completions"]:
            self.prefill_completions[completion.request_id] = completion
            p_name, d_name = self.selected_pairs[completion.request_id]
            if self.args.policy in ("distserve", "distserve_batched"):
                d_name, d_instance_id = select_distserve_decode_instance(self.decode_pools)
                self.selected_pairs[completion.request_id] = (p_name, d_name)
                self.pair_counts[f"{p_name}->{d_name}"] += 1
            transfer_end = self._schedule_kv_transfer(
                completion.request_id, completion.prompt_tokens,
                p_name, d_name, completion.complete_ms,
            )
            if self.args.policy in ("distserve", "distserve_batched"):
                _a, prompt_tokens, response_tokens = self.request_by_id[completion.request_id]
                self.decode_pools[d_name].enqueue_to_instance(
                    d_instance_id, completion.request_id, transfer_end,
                    prompt_tokens, response_tokens,
                )
                self.decode_instance_counts[d_instance_id] += 1
        self._start_prefill_ready(pool_name, now_ms)

    def _on_kv_start(self, payload):
        p_name = payload["p_name"]
        d_name = payload["d_name"]
        active_mbps = payload["active_mbps"]
        capacity = link_bandwidth_mbps(
            p_name, d_name, self.args.local_bandwidth_mbps, self.args.cross_bandwidth_mbps,
        )
        self.network_active_mbps[(p_name, d_name)] += active_mbps
        self.network_loads[(p_name, d_name)] = clamp(
            self.network_active_mbps[(p_name, d_name)] / max(capacity, 1e-9), 0.0, 1.0,
        )

    def _on_kv_done(self, now_ms, payload, completed):
        request_id = payload["request_id"]
        p_name = payload["p_name"]
        d_name = payload["d_name"]
        active_mbps = payload["active_mbps"]
        capacity = link_bandwidth_mbps(
            p_name, d_name, self.args.local_bandwidth_mbps, self.args.cross_bandwidth_mbps,
        )
        self.network_active_mbps[(p_name, d_name)] = max(
            0.0, self.network_active_mbps[(p_name, d_name)] - active_mbps,
        )
        self.network_loads[(p_name, d_name)] = clamp(
            self.network_active_mbps[(p_name, d_name)] / max(capacity, 1e-9), 0.0, 1.0,
        )
        if self.args.policy not in ("distserve", "distserve_batched"):
            _a, prompt_tokens, response_tokens = self.request_by_id[request_id]
            instance_id = self.decode_pools[d_name].enqueue(
                request_id, now_ms, prompt_tokens, response_tokens, self.args.slo_tpot_ms,
            )
            self.decode_instance_counts[instance_id] += 1
        self._start_decode_ready(d_name, now_ms)

    def _on_decode_step_done(self, now_ms, payload, completed):
        pool_name = payload["pool_name"]
        completions = self.decode_pools[pool_name].complete_step(payload["instance_id"])
        for completion in completions:
            self.decode_completions[completion.request_id] = completion
            completed.append(self._make_completed_record(completion))
        self._start_decode_ready(pool_name, now_ms)

    def _make_completed_record(self, decode_completion) -> "CompletedRecord":
        """把 decode 完成对象转成奖励计算所需的 CompletedRecord。"""
        rid = decode_completion.request_id
        arrival_ms, prompt_tokens, response_tokens = self.request_by_id[rid]
        prefill_completion = self.prefill_completions[rid]
        ttft_ms = float(prefill_completion.ttft_ms)
        tpot_ms = float(decode_completion.tpot_ms)
        e2e_ms = float(decode_completion.complete_ms - arrival_ms)
        slo_ttft_ms = float(self.args.slo_ttft_ms)
        slo_tpot_ms = float(self.args.slo_tpot_ms)
        slo_e2e_ms = float(self.args.slo_e2e_ms)
        return CompletedRecord(
            request_id=rid,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2e_ms=e2e_ms,
            slo_ttft_ms=slo_ttft_ms,
            slo_tpot_ms=slo_tpot_ms,
            slo_e2e_ms=slo_e2e_ms,
            prompt_tokens=int(prompt_tokens),
            response_tokens=int(response_tokens),
            completed_ms=float(decode_completion.complete_ms),
        )

    def _on_distserve_dispatch(self, now_ms):
        try:
            from .joint_controller_instance_simulation import (
                select_distserve_prefill_instance,
                take_distserve_prefill_batch,
            )
        except ImportError:
            from joint_controller_instance_simulation import (
                select_distserve_prefill_instance,
                take_distserve_prefill_batch,
            )
        self.distserve_dispatch_scheduled = False
        batch = take_distserve_prefill_batch(
            self.distserve_pending, self.args.distserve_prefill_batch_tokens,
        )
        if batch:
            p_name, instance_id = select_distserve_prefill_instance(self.prefill_pools)
            for request in batch:
                request_id = request["request_id"]
                self.selected_pairs[request_id] = (p_name, "")
                self.prefill_pools[p_name].enqueue_to_instance(
                    instance_id, request_id, request["arrival_ms"], request["prompt_tokens"],
                )
                self.prefill_instance_counts[instance_id] += 1
            self._start_prefill_ready(p_name, now_ms)
        if self.distserve_pending:
            self.distserve_dispatch_scheduled = True
            self._push_event(now_ms, "distserve_dispatch", {})

    # --------------------------------------------------------- 辅助

    def _start_prefill_ready(self, pool_name: str, now_ms: float) -> None:
        for batch in self.prefill_pools[pool_name].start_ready_batches(now_ms, self.args.slo_ttft_ms):
            self._push_event(
                batch.end_ms, "prefill_done",
                {
                    "pool_name": pool_name,
                    "instance_id": batch.instance_id,
                    "request_ids": batch.request_ids,
                    "completions": batch.completions,
                },
            )

    def _start_decode_ready(self, pool_name: str, now_ms: float) -> None:
        for step in self.decode_pools[pool_name].start_ready_steps(now_ms):
            self._push_event(
                step.end_ms, "decode_step_done",
                {"pool_name": pool_name, "instance_id": step.instance_id},
            )

    def _schedule_kv_transfer(self, request_id, prompt_tokens, p_name, d_name, ready_ms) -> float:
        bandwidth = link_bandwidth_mbps(
            p_name, d_name, self.args.local_bandwidth_mbps, self.args.cross_bandwidth_mbps,
        )
        transfer_ms = kv_transfer_ms(prompt_tokens, bandwidth, self.args.compress_factor)
        link_key = f"{p_name}->{d_name}"
        transfer_start = max(ready_ms, self.network_available_ms[link_key])
        transfer_end = transfer_start + transfer_ms
        self.network_available_ms[link_key] = transfer_end
        bytes_ = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
        self.network_busy_ms[link_key] += transfer_ms
        self.network_bytes[link_key] += bytes_
        active_mbps = (bytes_ * 8.0) / max(transfer_ms, 1e-9) / 1000.0
        payload = {
            "request_id": request_id,
            "p_name": p_name,
            "d_name": d_name,
            "link_key": link_key,
            "active_mbps": active_mbps,
        }
        self._push_event(transfer_start, "kv_start", payload)
        self._push_event(transfer_end, "kv_done", payload)
        return transfer_end

    def _advance_to_next_arrival(self, completed: Optional[List[CompletedRecord]] = None) -> Optional[Observation]:
        """循环处理事件直到遇到下一个 arrival 或堆空，返回该 arrival 的 observation。"""
        if completed is None:
            completed = []
        while self.events:
            now_ms, _seq, event_type, payload = self.events[0]
            if event_type == "arrival":
                return self._build_observation(payload, now_ms)
            now_ms, _seq, event_type, payload = heapq.heappop(self.events)
            self.event_counts[event_type] += 1
            self._handle_event(now_ms, event_type, payload, completed)
        return None

    # --------------------------------------------------------- 状态特征

    def _request_ranks(self, payload: dict) -> Tuple[float, float]:
        """请求规模分位，口径与 PSO 的 RequestRanker 完全一致。

        rank_after_update 会先把请求插入最近 2000 条的滑动窗口，再返回它在该
        窗口内的分位（clamp 0.01~0.99）。同一个 request_id 只更新一次窗口。
        """
        rid = payload["request_id"]
        cached = self._rank_cache.get(rid)
        if cached is not None:
            return cached
        prompt_rank = float(self.prompt_ranker.rank_after_update(int(payload["prompt_tokens"])))
        response_rank = float(self.decode_ranker.rank_after_update(int(payload["response_tokens"])))
        self._rank_cache[rid] = (prompt_rank, response_rank)
        return prompt_rank, response_rank

    def _build_observation(self, arrival_payload: dict, now_ms: float) -> Observation:
        prompt_tokens = arrival_payload["prompt_tokens"]

        prefill_loads = self._observation_prefill_loads(now_ms)
        decode_loads = self._observation_decode_loads()

        # 请求规模：用滑动窗口分位（0.01~0.99），与 PSO 的 RequestRanker 一致。
        # 主系统需补同级 RequestRanker（挂在 /v1/route）才能保持 sim2real 口径一致。
        prompt_norm, response_norm = self._request_ranks(arrival_payload)

        # 聚合负载：容量加权，等价于“全系统利用率”，对应主系统 controller 侧
        # Σ(load_p × cap_p) / Σ cap_p。单项 load clamp 到 3.0 以保留过载信息。
        p_cap_total = sum(
            float(PREFILL_POOLS[n].max_prompt_throughput) for n in prefill_loads
        )
        P_load_aggregate = clamp(
            sum(
                prefill_loads[n] * float(PREFILL_POOLS[n].max_prompt_throughput)
                for n in prefill_loads
            ) / max(1e-9, p_cap_total),
            0.0, 3.0,
        )
        d_cap_total = sum(float(DECODE_POOLS[n].max_decode_req_num) for n in decode_loads)
        D_load_aggregate = clamp(
            sum(
                decode_loads[n] * float(DECODE_POOLS[n].max_decode_req_num)
                for n in decode_loads
            ) / max(1e-9, d_cap_total),
            0.0, 3.0,
        )

        # 平均带宽利用率
        bw_utils = [self.network_loads[(p, d)] for p in PREFILL_POOLS for d in DECODE_POOLS]
        mean_bandwidth_util = float(np.mean(bw_utils)) if bw_utils else 0.0

        # 全局 state 最终定稿：5 维（去掉 total_P_capacity / total_D_capacity）
        state = np.array([
            prompt_norm,
            response_norm,
            P_load_aggregate,
            D_load_aggregate,
            mean_bandwidth_util,
        ], dtype=np.float32)

        # ---- pair 特征 (N, 10) ----
        # 链路项与 PSO 的 network_loss 对齐：t_kv 先对 9 条链路做 min-max 归一化得到
        # net_time_loss，再与本链路带宽利用率（net_load）各取 0.5 合成。
        # PSO: network_loss = clamp(0.5·clamp(net_time_loss) + 0.5·net_load)
        kv_bytes = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
        t_kv_ms = {
            (p_name, d_name): (kv_bytes * 8.0) / max(
                link_bandwidth_mbps(
                    p_name, d_name,
                    self.args.local_bandwidth_mbps, self.args.cross_bandwidth_mbps,
                ) * 1000.0,
                1e-9,
            )
            for p_name, d_name in PAIRS
        }
        min_t_kv = min(t_kv_ms.values())
        t_kv_denom = max(t_kv_ms.values()) - min_t_kv

        pair_feats = np.zeros((len(PAIRS), 10), dtype=np.float32)
        for i, (p_name, d_name) in enumerate(PAIRS):
            # 0: M_p = |prompt_rank - norm_flops(P)|
            M_p = abs(prompt_norm - PREFILL_RANKS[p_name])
            # 1: M_d = |response_rank - norm_membw(D)|
            M_d = abs(response_norm - DECODE_RANKS[d_name])
            # 2: network_loss（PSO 口径）
            net_time_loss = (
                0.0 if t_kv_denom <= 1e-9
                else clamp((t_kv_ms[(p_name, d_name)] - min_t_kv) / t_kv_denom)
            )
            # 3: P_rank
            P_rank = PREFILL_RANKS[p_name]
            # 4: D_rank
            D_rank = DECODE_RANKS[d_name]
            # 5: P_load（clamp 到 3.0）
            P_load = clamp(prefill_loads.get(p_name, 0.0), 0.0, 3.0)
            # 6: D_load（clamp 到 3.0）
            D_load = clamp(decode_loads.get(d_name, 0.0), 0.0, 3.0)
            # 7: P_available = max(0, 1 - min(3, P_load)) * P_equiv / max(P_equiv)
            P_available = max(0.0, 1.0 - min(3.0, P_load)) * P_EQUIV_INSTANCES[p_name] / MAX_P_EQUIV
            # 8: D_available = max(0, 1 - min(3, D_load)) * D_equiv / max(D_equiv)
            D_available = max(0.0, 1.0 - min(3.0, D_load)) * D_EQUIV_INSTANCES[d_name] / MAX_D_EQUIV
            # 9: link_bandwidth_util（= PSO 的 net_load）
            link_bw_util = clamp(self.network_loads.get((p_name, d_name), 0.0), 0.0, 1.0)
            # 2 与 9 合成 network_loss
            net_loss = clamp(0.5 * clamp(net_time_loss) + 0.5 * link_bw_util)
            pair_feats[i] = [M_p, M_d, net_loss, P_rank, D_rank, P_load, D_load,
                             P_available, D_available, link_bw_util]

        mask = np.ones(len(PAIRS), dtype=bool)

        return Observation(
            state=state,
            pair_feats=pair_feats,
            mask=mask,
            current_request=arrival_payload,
            pair_names=list(PAIRS),
        )

    # --------------------------------------------------------- deepcopy 安全

    def _assert_deepcopy_safe(self) -> None:
        try:
            c = copy.deepcopy(self)
            assert c is not self
            assert c.prefill_pools is not self.prefill_pools
            assert c.events is not self.events
        except Exception as e:
            raise RuntimeError(f"BanditEnv 不可 deepcopy: {e}")

    # --------------------------------------------------------- 结果收集

    def get_result(self) -> Dict:
        """收集所有请求的记录并返回与原 simulate() 相同格式的 result dict。"""
        try:
            from .joint_controller_instance_simulation import (
                RequestRecord, instance_policies_for_controller_policy, stats, percentile,
            )
        except ImportError:
            from joint_controller_instance_simulation import (
                RequestRecord, instance_policies_for_controller_policy, stats, percentile,
            )
        from dataclasses import asdict

        records = []
        for request_id, (arrival_ms, prompt_tokens, response_tokens) in self.request_by_id.items():
            p_name, d_name = self.selected_pairs[request_id]
            pc = self.prefill_completions[request_id]
            dc = self.decode_completions[request_id]
            kv_done = dc.start_ms
            e2e = dc.complete_ms - arrival_ms
            records.append(RequestRecord(
                request_id=request_id,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                response_tokens=response_tokens,
                prefill_pool=p_name,
                decode_pool=d_name,
                prefill_instance=pc.instance_id,
                decode_instance=dc.instance_id,
                prefill_done_ms=pc.complete_ms,
                kv_done_ms=kv_done,
                decode_done_ms=dc.complete_ms,
                ttft_ms=pc.ttft_ms,
                tpot_ms=dc.tpot_ms,
                e2e_ms=e2e,
                ttft_met=pc.ttft_ms <= self.args.slo_ttft_ms,
                tpot_met=dc.tpot_ms <= self.args.slo_tpot_ms,
                e2e_met=e2e <= self.args.slo_e2e_ms,
                all_slo_met=(
                    pc.ttft_ms <= self.args.slo_ttft_ms
                    and dc.tpot_ms <= self.args.slo_tpot_ms
                    and e2e <= self.args.slo_e2e_ms
                ),
            ))

        duration_ms = max((r.decode_done_ms for r in records), default=0.0) - min(
            (r.arrival_ms for r in records), default=0.0
        )
        duration_s = max(duration_ms / 1000.0, 1e-9)
        ttft_values = [r.ttft_ms for r in records]
        tpot_values = [r.tpot_ms for r in records]
        e2e_values = [r.e2e_ms for r in records]

        instance_util = {}
        for pool in self.prefill_pools.values():
            for inst in pool.instances:
                instance_util[inst.instance_id] = inst.busy_ms / max(duration_ms, 1e-9)
        for pool in self.decode_pools.values():
            for inst in pool.instances:
                instance_util[inst.instance_id] = inst.busy_ms / max(duration_ms, 1e-9)

        network_stats = {}
        for key, bytes_ in sorted(self.network_bytes.items()):
            p_name, d_name = key.split("->")
            bandwidth = link_bandwidth_mbps(
                p_name, d_name, self.args.local_bandwidth_mbps, self.args.cross_bandwidth_mbps,
            )
            avg_mbps = (bytes_ * 8.0) / (duration_s * 1_000_000.0)
            network_stats[key] = {
                "bytes": bytes_,
                "gib": bytes_ / (1024.0 ** 3),
                "busy_ms": self.network_busy_ms[key],
                "avg_mbps": avg_mbps,
                "utilization_percent": (avg_mbps / bandwidth) * 100.0 if bandwidth > 0 else 0.0,
            }

        result = {
            "requests": len(records),
            "simulation_mode": "online_event_driven",
            "event_counts": dict(self.event_counts),
            "policy": self.args.policy,
            "instance_policy": (
                dict(zip(("prefill", "decode"),
                         instance_policies_for_controller_policy(
                             self.args.policy,
                             getattr(self.args, "instance_prefill_policy", None),
                             getattr(self.args, "instance_decode_policy", None),
                         )))
            ),
            "arrival_mode": "fixed_qps" if self.args.qps else "dataset_timestamp",
            "qps": self.args.qps,
            "slo": {
                "ttft_ms": self.args.slo_ttft_ms,
                "tpot_ms": self.args.slo_tpot_ms,
                "e2e_ms": self.args.slo_e2e_ms,
            },
            "pair_counts": dict(self.pair_counts),
            "prefill_instance_counts": dict(self.prefill_instance_counts),
            "decode_instance_counts": dict(self.decode_instance_counts),
            "instance_utilization": instance_util,
            "network": network_stats,
            "latency": {"ttft": stats(ttft_values), "tpot": stats(tpot_values), "e2e": stats(e2e_values)},
            "slo_attainment": {
                "ttft": sum(r.ttft_met for r in records) / max(1, len(records)),
                "tpot": sum(r.tpot_met for r in records) / max(1, len(records)),
                "e2e": sum(r.e2e_met for r in records) / max(1, len(records)),
                "all": sum(r.all_slo_met for r in records) / max(1, len(records)),
            },
            "goodput_requests_per_second": sum(r.all_slo_met for r in records) / duration_s,
            # 真正的 goodput：输入 prompt token + 输出 response token 都算，
            # 只统计三项 SLO 同时达标的请求
            "goodput_tokens_per_second": (
                sum(r.prompt_tokens + r.response_tokens for r in records if r.all_slo_met)
                / duration_s
            ),
            "total_tokens_per_second": (
                sum(r.prompt_tokens + r.response_tokens for r in records) / duration_s
            ),
            "request_records": [asdict(record) for record in records],
            "distserve": (
                {
                    "mode": "direct_jsq_vllm_batching" if self.args.policy == "distserve" else "gateway_fcfs_batching",
                    "prefill_max_num_batched_tokens": self.args.max_num_batched_tokens,
                    "prefill_batch_tokens": self.args.distserve_prefill_batch_tokens,
                } if self.args.policy in ("distserve", "distserve_batched") else None
            ),
            "decode_steps": sum(
                len(inst.steps) for pool in self.decode_pools.values() for inst in pool.instances
            ),
        }
        return result


# 注意：instance_policies_for_controller_policy 在 get_result 内部延迟导入，避免循环导入。
