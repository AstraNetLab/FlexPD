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
from dataclasses import dataclass, field, replace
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
    from ..dataset.request_workload import read_workload_rows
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
    from dataset.request_workload import read_workload_rows  # type: ignore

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
REQUEST_RANK_WINDOW = 500

# 特征口径 v3：与 controller/scheduler/pairwise/algorithm.py 逐项一致。
# state = [prompt_rank, response_rank, s(p_load_mean), s(d_load_mean), net_load_mean]
# pair  = [alpha_p*p_loss, alpha_n*n_loss, alpha_d*d_loss,
#          p_rank, d_rank, net_bw_rank,
#          s(p_load), s(d_load), link_util]
# 其中 s(x)=x/(1+x)，用于把可 >1 的负载压到 [0,1) 且保持严格单调。
STATE_DIM = 5
PAIR_DIM = 9
# 链路 RTT（主系统 NetworkState.latency / pcie_rtt_ms 的实测口径）
DEFAULT_LOCAL_RTT_MS = 0.05
DEFAULT_CROSS_RTT_MS = 0.2
# 数据集默认打乱种子（先全量打乱再取前 limit 条）
DEFAULT_SHUFFLE_SEED = 42
# 池子扩容时副本 pool 名的后缀
POOL_COPY_SUFFIX = "_copy"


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
    pair_feats: np.ndarray       # shape (N, 9)，N 固定为活跃池槽位数 3×3=9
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


def build_prefill_pools(max_num_batched_tokens: int, instance_policy: str, specs=None):
    specs = PREFILL_POOLS if specs is None else specs
    return {
        name: SLOAwarePrefillPoolSimulator(
            name,
            load_ttft_profile(profile_path(spec.machine, "ttft")),
            instance_count=2,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=instance_policy,
        )
        for name, spec in specs.items()
    }


def build_decode_pools(instance_policy: str, specs=None):
    specs = DECODE_POOLS if specs is None else specs
    return {
        name: SLOAwareDecodePoolSimulator(
            name,
            load_tpot_profile(profile_path(spec.machine, "tpot")),
            max_decode_req_num=int(spec.max_decode_req_num),
            instance_count=2,
            policy=instance_policy,
        )
        for name, spec in specs.items()
    }


def _saturate(value: float) -> float:
    """负载类特征的单调压缩 x/(1+x)。

    负载可 >1（过载），clamp 到 1.0 会抹平过载区差异；该映射严格单调且落在 [0,1)。
    """
    value = max(0.0, float(value))
    return value / (1.0 + value)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    """PSO 的非对称容量损失：容量不足全额罚，容量过剩只罚一半。"""
    diff = float(capacity_rank) - float(request_rank)
    return 0.5 * diff if diff >= 0 else -diff


def _build_rank_map(values: Dict[str, float]) -> Dict[str, float]:
    """值归一化到 0.01~0.99（分母为当前存活池最大值），与主系统一致。"""
    max_v = max((max(float(v), 0.0) for v in values.values()), default=0.0)
    if max_v <= 0:
        return {name: 0.5 for name in values}
    return {name: clamp(v / max_v, 0.01, 0.99) for name, v in values.items()}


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
                local_bandwidth_mbps=20000.0,
                cross_bandwidth_mbps=1000.0,
                compress_factor=1.0,
                local_rtt_ms=DEFAULT_LOCAL_RTT_MS,
                cross_rtt_ms=DEFAULT_CROSS_RTT_MS,
                shuffle_seed=DEFAULT_SHUFFLE_SEED,
                dataset_pool_limit=None,
                pool_dropout_prob=0.0,
                pool_expand_prob=0.0,
                min_pools_per_side=2,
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

        # ---- 拓扑与 profile（池子布局可能被 drop / expand 改写，默认全关） ----
        self._reset_seed = int(seed)
        self._setup_pool_layout(int(seed))
        self.prefill_pools = build_prefill_pools(
            prefill_max_num_batched_tokens, prefill_instance_policy, self.prefill_specs,
        )
        self.decode_pools = build_decode_pools(decode_instance_policy, self.decode_specs)
        self.prefill_profiles = {
            name: load_ttft_profile(profile_path(spec.machine, "ttft"))
            for name, spec in self.prefill_specs.items()
        }
        self.decode_profiles = {
            name: load_tpot_profile(profile_path(spec.machine, "tpot"))
            for name, spec in self.decode_specs.items()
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
            (p, d): 0.0 for p in self.prefill_pools for d in self.decode_pools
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

    # ------------------------------------------------------ 池子布局（drop/expand）

    def _setup_pool_layout(self, seed: int) -> None:
        """决定本 episode 的活跃池集合（pool_dropout_prob / pool_expand_prob，默认关闭）。

        槽位数固定为 PREFILL_POOLS / DECODE_POOLS 的长度（当前各 3 个），因此
        PAIRS 的 3×3=9 槽位、pair_feats 张量形状与动作空间完全不变：
        不活跃槽位只在 mask 里置 False，对应 pair_feats 行填 0。

        expand 的语义是"多一份同参数的池子"：把某个被 drop 掉的槽位改成某个活跃池
        的副本（如 "P1_copy"，参数完全相同，独立仿真、独立负载）。由于槽位数固定，
        没有空槽位时 expand 不生效（等价于池子数已达上限 3）。
        """
        drop_prob = float(getattr(self.args, "pool_dropout_prob", 0.0) or 0.0)
        expand_prob = float(getattr(self.args, "pool_expand_prob", 0.0) or 0.0)
        min_pools = int(getattr(self.args, "min_pools_per_side", 2) or 1)
        rng = random.Random(seed)

        self.prefill_slots: List[Optional[str]] = self._sample_side_slots(
            PREFILL_POOLS, drop_prob, expand_prob, min_pools, rng,
        )
        self.decode_slots: List[Optional[str]] = self._sample_side_slots(
            DECODE_POOLS, drop_prob, expand_prob, min_pools, rng,
        )

        self.prefill_specs = {
            name: replace(PREFILL_POOLS[self._base_pool_name(name)], name=name)
            for name in self.prefill_slots if name
        }
        self.decode_specs = {
            name: replace(DECODE_POOLS[self._base_pool_name(name)], name=name)
            for name in self.decode_slots if name
        }
        # rank 分母只取活跃池的最大值（与主系统一致）
        self.prefill_ranks = _build_rank_map(
            {name: spec.flops for name, spec in self.prefill_specs.items()}
        )
        self.decode_ranks = _build_rank_map(
            {name: spec.mem_bandwidth for name, spec in self.decode_specs.items()}
        )
        # 固定 3×3 槽位（顺序同 PAIRS），None 表示该槽位本 episode 不活跃
        self.pairs: List[Tuple[Optional[str], Optional[str]]] = [
            (p, d) for p in self.prefill_slots for d in self.decode_slots
        ]
        self._p_index = {
            name: i for i, name in enumerate(n for n in self.prefill_slots if n)
        }
        self._d_index = {
            name: i for i, name in enumerate(n for n in self.decode_slots if n)
        }

    @staticmethod
    def _sample_side_slots(base_specs, drop_prob, expand_prob, min_pools, rng) -> List[Optional[str]]:
        slots: List[Optional[str]] = (
            [name if rng.random() >= drop_prob else None for name in base_specs]
            if drop_prob > 0 else list(base_specs)
        )
        # 每侧至少保留 min_pools 个活跃池
        need = min(len(base_specs), max(1, min_pools))
        active = [n for n in slots if n]
        while len(active) < need:
            candidates = [n for n in base_specs if n not in active]
            revived = rng.choice(candidates)
            slots[slots.index(None)] = revived
            active.append(revived)
        # 扩容：占一个被 drop 掉的槽位放副本
        free = [i for i, name in enumerate(slots) if name is None]
        if expand_prob > 0 and free and rng.random() < expand_prob:
            slots[free[0]] = f"{rng.choice(active)}{POOL_COPY_SUFFIX}"
        return slots

    @staticmethod
    def _base_pool_name(name: str) -> str:
        if name.endswith(POOL_COPY_SUFFIX):
            return name[: -len(POOL_COPY_SUFFIX)]
        return name

    def _is_local_link(self, p_name: str, d_name: str) -> bool:
        return self.prefill_specs[p_name].machine == self.decode_specs[d_name].machine

    def _link_bandwidth_mbps(self, p_name: str, d_name: str) -> float:
        """标称链路带宽（不是实时可用带宽）：同机 / 跨机固定常数。"""
        return (
            self.args.local_bandwidth_mbps
            if self._is_local_link(p_name, d_name)
            else self.args.cross_bandwidth_mbps
        )

    def _link_rtt_ms(self, p_name: str, d_name: str) -> float:
        local_rtt = float(getattr(self.args, "local_rtt_ms", DEFAULT_LOCAL_RTT_MS))
        cross_rtt = float(getattr(self.args, "cross_rtt_ms", DEFAULT_CROSS_RTT_MS))
        return local_rtt if self._is_local_link(p_name, d_name) else cross_rtt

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

        候选池 `dataset_pool_limit`：只读数据集**前 N 行**作为候选池（None=全量），
        再按 shuffle_seed（叠加 episode seed）打乱，最后取前 limit 条。
        request_id 仍是原始行号、raw_ts 仍是原始 timestamp，二者对应关系不变；
        qps 模式下到达时刻由请求进入仿真的序号决定，dataset_timestamp 模式仍用原时间戳。

        两种常见用法：
        - dataset_pool_limit=20000, shuffle_seed=42
          → 固定前缀范围内随机抽样，每轮不同；改大该值即可逐步扩大数据量
        - shuffle_seed=None
          → 不洗牌，严格按原始顺序取前 limit 条（完全固定数据集，便于回归复现）
        """
        pool_limit = getattr(self.args, "dataset_pool_limit", None)
        pool_limit = int(pool_limit) if pool_limit else None

        rows = []
        for index, (raw_ts, prompt_tokens, response_tokens) in enumerate(
            read_workload_rows(dataset), start=1
        ):
            rows.append((index, raw_ts, prompt_tokens, response_tokens))
            if pool_limit is not None and len(rows) >= pool_limit:
                break

        shuffle_seed = getattr(self.args, "shuffle_seed", DEFAULT_SHUFFLE_SEED)
        if shuffle_seed is not None:
            # 叠加 reset seed，让每个 episode 抽到不同的随机子集（可用固定 seed 复现）
            random.Random(int(shuffle_seed) + int(getattr(self, "_reset_seed", 0))).shuffle(rows)
        if limit is not None:
            rows = rows[:limit]

        for slot, (index, raw_ts, prompt_tokens, response_tokens) in enumerate(rows):
            arrival_s = slot / qps if qps is not None else raw_ts / time_scale
            yield (f"req-{index}", arrival_s * 1000.0, prompt_tokens, response_tokens)

    def _normalized_prefill_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                req.remaining_tokens
                for inst in pool.instances
                for req in inst.queue
            ) / max(1.0, self.prefill_specs[name].max_prompt_throughput)
            for name, pool in self.prefill_pools.items()
        }

    def _normalized_decode_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
                for inst in pool.instances
            ) / max(1.0, self.decode_specs[name].max_decode_req_num)
            for name, pool in self.decode_pools.items()
        }

    # 以下两个函数仅供 _build_observation 使用，口径与主系统 gateway 上报的
    # compute_load 一致；上面的 _normalized_* 仍保留给 pso_slo 等基线策略，
    # 避免改动它们的行为。

    def _observation_prefill_loads(self, now_ms: float) -> Dict[str, float]:
        """与主系统 prefill compute_load 同口径：

        Σ(实例实时 prompt 吞吐) / 池级 max_prompt_throughput

        主系统 `max_prompt_throughput` 配置是每实例值、分母乘实例数；
        仿真中 PREFILL_POOLS 的常量已是池级值（2 实例），因此这里直接相除。
        不截断到 1.0：保留过载信息，由特征层自行压缩。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.prefill_pools.items():
            cap = max(1.0, float(self.prefill_specs[name].max_prompt_throughput))
            # prompt_throughput 是最近一批的 tokens/s；实例空闲（无批次在执行）时计 0
            tps = sum(
                inst.prompt_throughput
                for inst in pool.instances
                if inst.available_time_ms > now_ms
            )
            loads[name] = max(0.0, tps / cap)
        return loads

    def _observation_decode_loads(self) -> Dict[str, float]:
        """与主系统 decode compute_load 同口径：

        Σ(running + waiting) / 池级 max_decode_req_num

        仿真中 `active` 即主系统的 running，`waiting` 即排队请求。
        不截断到 1.0：保留过载信息，由特征层自行压缩。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.decode_pools.items():
            cap = max(1.0, float(self.decode_specs[name].max_decode_req_num))
            reqs = sum(len(inst.active) + len(inst.waiting) for inst in pool.instances)
            loads[name] = max(0.0, reqs / cap)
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
            p_name, d_name = self.pairs[action_idx]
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
            # 学习型一级调度：模型对 9 个槽位的 pair 特征打分后取 argmax（mask 外的槽位不参与）
            model = _get_loaded_scorer(getattr(self.args, "model_path", None))
            obs = self._build_observation(payload, now_ms)
            action = model.act(obs, deterministic=True)
            p_name, d_name = self.pairs[action]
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
        capacity = self._link_bandwidth_mbps(p_name, d_name)
        self.network_active_mbps[(p_name, d_name)] += active_mbps
        self.network_loads[(p_name, d_name)] = clamp(
            self.network_active_mbps[(p_name, d_name)] / max(capacity, 1e-9), 0.0, 1.0,
        )

    def _on_kv_done(self, now_ms, payload, completed):
        request_id = payload["request_id"]
        p_name = payload["p_name"]
        d_name = payload["d_name"]
        active_mbps = payload["active_mbps"]
        capacity = self._link_bandwidth_mbps(p_name, d_name)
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
        bandwidth = self._link_bandwidth_mbps(p_name, d_name)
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

        rank_after_update 会先把请求插入最近 500 条的滑动窗口，再返回它在该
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
        """构造 5 维 state 与 9×9 的 pair 特征（v3）。

            state = [prompt_rank, response_rank, s(p_load_mean), s(d_load_mean), net_load_mean]
            pair  = [alpha_p*p_loss, alpha_n*n_loss, alpha_d*d_loss,
                     p_rank, d_rank, net_bw_rank,
                     s(p_load), s(d_load), link_util]

        负载直接使用与主系统 compute_load 同口径的实时值（分母已含实例数），
        不截断到 1.0，只保留过载信息给 s(x)=x/(1+x) 压缩。
        只有活跃池 / 活跃链路参与计算。
        """
        prompt_tokens = int(arrival_payload["prompt_tokens"])
        response_tokens = int(arrival_payload["response_tokens"])

        # ---- 池级负载（与主系统 compute_load 同口径，不截断） ----
        prefill_loads = self._observation_prefill_loads(now_ms)
        decode_loads = self._observation_decode_loads()

        p_names = [n for n in self.prefill_slots if n]
        d_names = [n for n in self.decode_slots if n]
        p_loads = [prefill_loads[n] for n in p_names]
        d_loads = [decode_loads[n] for n in d_names]
        p_caps = [max(1.0, float(self.prefill_specs[n].max_prompt_throughput)) for n in p_names]
        d_caps = [max(1.0, float(self.decode_specs[n].max_decode_req_num)) for n in d_names]

        # 容量加权聚合负载 = 全系统利用率（可 >1，交给 s() 压缩）
        p_agg = sum(load * cap for load, cap in zip(p_loads, p_caps)) / max(1e-9, sum(p_caps))
        d_agg = sum(load * cap for load, cap in zip(d_loads, d_caps)) / max(1e-9, sum(d_caps))

        # 请求规模：用滑动窗口分位（0.01~0.99），与 PSO 的 RequestRanker 一致。
        prompt_norm, response_norm = self._request_ranks(arrival_payload)

        # ---- 链路：标称带宽、净传输时间（标称带宽 + RTT）、实时利用率 ----
        kv_bytes = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
        net_times: List[float] = []
        link_utils: List[float] = []
        link_bws: List[float] = []
        for p_name in p_names:
            for d_name in d_names:
                bandwidth = self._link_bandwidth_mbps(p_name, d_name)
                rtt_ms = self._link_rtt_ms(p_name, d_name)
                if bandwidth > 0:
                    net_time_ms = rtt_ms + (kv_bytes * 8.0) / (bandwidth * 1000.0)
                else:
                    net_time_ms = float("inf")
                net_times.append(net_time_ms)
                link_utils.append(clamp(self.network_loads.get((p_name, d_name), 0.0), 0.0, 1.0))
                link_bws.append(bandwidth)

        # 链路耗时分位：耗时越短分位越高（PSO network_capacity_rank 口径）
        finite_times = [t for t in net_times if t != float("inf")]
        min_t = min(finite_times) if finite_times else 0.0
        max_t = max(finite_times) if finite_times else 0.0
        t_denom = max_t - min_t
        net_time_ranks = [
            0.5 if t == float("inf")
            else clamp(1.0 - ((t - min_t) / t_denom if t_denom > 1e-9 else 0.0), 0.01, 0.99)
            for t in net_times
        ]

        # 链路标称带宽分位（同机 PCIe / 跨机 NIC 的供给能力）
        max_bw = max(link_bws) if link_bws else 0.0
        net_bw_ranks = [
            clamp(bw / max_bw, 0.01, 0.99) if max_bw > 0 else 0.5 for bw in link_bws
        ]

        p_ranks = [self.prefill_ranks[n] for n in p_names]
        d_ranks = [self.decode_ranks[n] for n in d_names]

        # ---- state (5,) ----
        net_load_mean = float(np.mean(link_utils)) if link_utils else 0.0
        state = np.array(
            [prompt_norm, response_norm, _saturate(p_agg), _saturate(d_agg), net_load_mean],
            dtype=np.float32,
        )

        # ---- pair_feats (9, 9)：固定 3×3 槽位，不活跃槽位填 0 ----
        n_d = len(d_names)
        pair_feats = np.zeros((len(self.pairs), PAIR_DIM), dtype=np.float32)
        mask = np.zeros(len(self.pairs), dtype=bool)
        for slot, (p_name, d_name) in enumerate(self.pairs):
            if p_name is None or d_name is None:
                continue
            mask[slot] = True
            i, j = self._p_index[p_name], self._d_index[d_name]
            idx = i * n_d + j          # 与上面的活跃链路遍历顺序一致
            p_rank, d_rank = p_ranks[i], d_ranks[j]

            p_loss = _capacity_loss(p_rank, prompt_norm)
            d_loss = _capacity_loss(d_rank, response_norm)
            n_loss = _capacity_loss(net_time_ranks[idx], prompt_norm)

            # 三段耗时占比：PSO fallback 口径（不依赖 TTFT/TPOT profile，主系统可复算）
            p_time_ms = prompt_tokens / p_caps[i] * 1000.0
            d_time_ms = (
                response_tokens / max(1e-9, float(self.decode_specs[d_name].mem_bandwidth)) * 1000.0
            )
            n_time_ms = net_times[idx]
            if n_time_ms == float("inf"):
                # 不可达链路：网络段视为全部耗时
                alpha_p, alpha_n, alpha_d = 0.0, 1.0, 0.0
            else:
                e2e_ms = max(p_time_ms + n_time_ms + d_time_ms, 1e-9)
                alpha_p, alpha_n, alpha_d = p_time_ms / e2e_ms, n_time_ms / e2e_ms, d_time_ms / e2e_ms

            pair_feats[slot] = [
                alpha_p * p_loss,
                alpha_n * n_loss,
                alpha_d * d_loss,
                p_rank,
                d_rank,
                net_bw_ranks[idx],
                _saturate(p_loads[i]),
                _saturate(d_loads[j]),
                link_utils[idx],
            ]

        return Observation(
            state=state,
            pair_feats=pair_feats,
            mask=mask,
            current_request=arrival_payload,
            pair_names=[(p or "", d or "") for p, d in self.pairs],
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
            bandwidth = self._link_bandwidth_mbps(p_name, d_name)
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
