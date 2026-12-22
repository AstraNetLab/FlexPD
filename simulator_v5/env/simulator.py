"""RL 环境：把联合事件驱动仿真剥开为 bandit 视角的 reset/step/clone 接口。

阶段一目标：
- 对外暴露 BanditEnv.reset() / step() / clone()
- 保留原 simulate() 作为薄封装，所有 6 个现有策略结果完全不变
- deepcopy 安全

注意：本文件不修改 slo_instance_scheduler.py，也不修改 vLLM 执行器。
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from .topology import (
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
from ..dataset.readers import read_workload_rows
from ..profile.loader import profile_path
# 这三个是纯数学函数，原先在热点方法内部 import（每次事件都要走一次 import 机制），
# 提到模块级后语义不变，但去掉了每步上千次的导入开销。
from .resources import ps_finish_times, ps_tick, wc_finish

# SLO 统一配置：训练/评估/对比共用同一个 TTFT SLO
from ..controller.slo_config import SLO_TTFT_MS


DIST_SERVE_DIRECT_PREFILL_BATCH_TOKENS = 4096

# 所有合法的 (P, D) 配对，顺序固定，对应 action_idx 0..N-1
PAIRS: List[Tuple[str, str]] = [(p, d) for p in PREFILL_POOLS for d in DECODE_POOLS]


from ..rl.features import (
    CompletedRecord,
    Observation,
    StepResult,
    DEFAULT_CROSS_RTT_MS,
    DEFAULT_LOCAL_RTT_MS,
    DEFAULT_SHUFFLE_SEED,
    D_EQUIV_INSTANCES,
    MAX_D_EQUIV,
    MAX_P_EQUIV,
    PAIR_DIM,
    POOL_COPY_SUFFIX,
    P_EQUIV_INSTANCES,
    REQUEST_RANK_WINDOW,
    STATE_DIM,
    _build_rank_map,
    _capacity_loss,
    _saturate,
    kv_transfer_ms,
)



# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

# 链路健康度的统计窗口：该候选所走链路最近 N 毫秒的占用率
LOCAL_LINK_UTIL_WINDOW_MS = 1000.0    # 本地 PCIe（20000Mbps，单次传输几十 ms）
CROSS_LINK_UTIL_WINDOW_MS = 3000.0    # 跨机网卡（1000Mbps，单次传输常 >1s）


def build_prefill_pools(
    max_num_batched_tokens: int, instance_policy: str, specs=None, instance_count: int = 2,
    straggler_speed: float = 1.0,
):
    """按每池规格建池：实例数优先取 ``spec.instances``，时延按 ``speed_factor`` 缩放。

    ``straggler_speed`` < 1 时，把每个池的**最后一个实例**降速（异构/慢节点场景），
    用于验证实例级调度（least-load / SLO-aware）相对 RR 的价值。
    """
    specs = PREFILL_POOLS if specs is None else specs
    pools = {}
    for name, spec in specs.items():
        n_inst = max(1, int(getattr(spec, "instances", instance_count) or instance_count))
        profile = load_ttft_profile(profile_path(spec.machine, "ttft"))
        speed = float(getattr(spec, "speed_factor", 1.0) or 1.0)
        if abs(speed - 1.0) > 1e-9:
            profile = profile.scaled(speed)
        factors = None
        if n_inst >= 2 and straggler_speed and abs(float(straggler_speed) - 1.0) > 1e-9:
            factors = [1.0] * (n_inst - 1) + [float(straggler_speed)]
        pools[name] = SLOAwarePrefillPoolSimulator(
            name,
            profile,
            instance_count=n_inst,
            max_num_batched_tokens=max_num_batched_tokens,
            policy=instance_policy,
            instance_speed_factors=factors,
        )
    return pools


def build_decode_pools(instance_policy: str, specs=None, instance_count: int = 2,
                       straggler_speed: float = 1.0):
    """按每池规格建池；``max_decode_req_num`` 是每实例上限，池级上限 = 该值 × 实例数。"""
    specs = DECODE_POOLS if specs is None else specs
    pools = {}
    for name, spec in specs.items():
        n_inst = max(1, int(getattr(spec, "instances", instance_count) or instance_count))
        profile = load_tpot_profile(profile_path(spec.machine, "tpot"))
        speed = float(getattr(spec, "speed_factor", 1.0) or 1.0)
        if abs(speed - 1.0) > 1e-9:
            profile = profile.scaled(speed)
        per_instance_limit = max(1, int(round(float(spec.max_decode_req_num))))
        factors = None
        if n_inst >= 2 and straggler_speed and abs(float(straggler_speed) - 1.0) > 1e-9:
            factors = [1.0] * (n_inst - 1) + [float(straggler_speed)]
        pools[name] = SLOAwareDecodePoolSimulator(
            name,
            profile,
            # 池模拟器内部会再除以实例数，这里传池级值以得到正确的每实例上限
            max_decode_req_num=per_instance_limit * n_inst,
            instance_count=n_inst,
            policy=instance_policy,
            instance_speed_factors=factors,
        )
    return pools






# ---------------------------------------------------------------------------
# 数据集片段采样（可选）
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _segment_rows(dataset: str, seg_len: int, n_seg: int, seed: int,
                  read_limit: Optional[int]) -> Tuple[Tuple[int, float, int, int], ...]:
    """从整条 trace 随机采样 n_seg 个**连续片段**（每段 seg_len 条）后拼接。

    ★ 片段内部与片段顺序都不打乱，保留原始突发性（burst 会触发机内池饱和）。
    进程内按参数缓存，避免每个 episode reset 都重新解析整条 CSV（10MB）。
    """
    rows: List[Tuple[int, float, int, int]] = []
    for index, (raw_ts, prompt_tokens, response_tokens) in enumerate(
        read_workload_rows(dataset), start=1
    ):
        rows.append((index, float(raw_ts), int(prompt_tokens), int(response_tokens)))
        if read_limit is not None and index >= int(read_limit):
            break

    total = len(rows)
    seg_len = max(1, int(seg_len))
    n_seg = max(1, int(n_seg))
    if total <= seg_len:
        return tuple(rows)
    max_start = total - seg_len
    rng = random.Random(int(seed))
    starts = sorted(rng.sample(range(0, max_start + 1), min(n_seg, max_start + 1)))
    picked: List[Tuple[int, float, int, int]] = []
    for start in starts:
        picked.extend(rows[start:start + seg_len])
    return tuple(picked)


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
                instances_per_pool=2,
                prefill_instances=None,
                decode_instances=None,
                topology_instance_choices=None,
                topology_cap_scale_range=None,
                max_pools_per_side=3,
                per_request_slo=None,
                qps_burst=1,
                prefill_straggler_speed=1.0,
                decode_straggler_speed=1.0,
                policy=self.policy,
            )
        self.args = args
        self.policy = args.policy

        # 若通过 args 传入，优先使用 args 中的 limit/qps
        limit = getattr(args, "limit", limit)
        qps = getattr(args, "qps", qps)

        time_scale = args.time_scale if args.time_scale else (100.0 if args.scenario == "burst" else 1.0)
        qps_val = qps if qps and qps > 0 else None

        from ..controller.registry import instance_policies_for_controller_policy
        prefill_instance_policy, decode_instance_policy = instance_policies_for_controller_policy(
            args.policy,
            getattr(args, "instance_prefill_policy", None),
            getattr(args, "instance_decode_policy", None),
        )
        prefill_max_num_batched_tokens = (
            DIST_SERVE_DIRECT_PREFILL_BATCH_TOKENS
            if args.policy in ("distserve", "distserve_flat")
            else args.max_num_batched_tokens
        )

        # ---- 拓扑与 profile（池子布局可能被 drop / expand / 调参改写，默认全关） ----
        self._reset_seed = int(seed)
        self._setup_pool_layout(int(seed))
        # 全局缺省实例数（仅用于日志与兼容；实际实例数已写入每个池的 spec）
        instances_per_pool = max(1, int(getattr(args, "instances_per_pool", 2) or 2))
        self.instances_per_pool = instances_per_pool
        self.prefill_pools = build_prefill_pools(
            prefill_max_num_batched_tokens, prefill_instance_policy, self.prefill_specs,
            instance_count=instances_per_pool,
            straggler_speed=float(getattr(args, "prefill_straggler_speed", 1.0) or 1.0),
        )
        self.decode_pools = build_decode_pools(
            decode_instance_policy, self.decode_specs, instance_count=instances_per_pool,
            straggler_speed=float(getattr(args, "decode_straggler_speed", 1.0) or 1.0),
        )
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
        # Bandit 反事实续推专用的 RR 指针：属于 env 状态，clone/deepcopy 会带走。
        # 只用于训练期 π_ref（固定 round-robin），不参与真实执行路径。
        self._bandit_rr_index = 0
        # 全实例配对轮询：把 (P 实例, D 实例) 展开成 6x6=36 个组合后顺序轮询，
        # 不经过池内实例选择，因此所谓“一级/二级”在这里合并成同一层决策。
        self._global_pairs: List[Tuple[str, str, str, str]] = [
            (p_name, p_inst.instance_id, d_name, d_inst.instance_id)
            for p_name, p_pool in self.prefill_pools.items()
            for p_inst in p_pool.instances
            for d_name, d_pool in self.decode_pools.items()
            for d_inst in d_pool.instances
        ]
        self._global_pair_rr_index = 0
        # 请求 -> 到达时预分配的 Decode 实例，KV 传输完成后按该实例入队
        self._global_pair_decode_instance: Dict[str, str] = {}

        # ---- distserve_flat：对齐 distserve.py 的扁平实例列表 ----
        # 主脚本的实例枚举顺序是 P3/P1/P2、D3/D1/D2，这里保持一致，
        # 让并列轮询的起点与实机一致。
        self._flat_prefill_instances: List[Tuple[str, object]] = []
        for name in ("P3", "P1", "P2"):
            pool = self.prefill_pools.get(name)
            if pool is not None:
                self._flat_prefill_instances.extend(
                    (name, inst) for inst in pool.instances
                )
        for name, pool in self.prefill_pools.items():
            if name not in ("P3", "P1", "P2"):
                self._flat_prefill_instances.extend(
                    (name, inst) for inst in pool.instances
                )
        self._flat_decode_instances: List[Tuple[str, object]] = []
        for name in ("D3", "D1", "D2"):
            pool = self.decode_pools.get(name)
            if pool is not None:
                self._flat_decode_instances.extend(
                    (name, inst) for inst in pool.instances
                )
        for name, pool in self.decode_pools.items():
            if name not in ("D3", "D1", "D2"):
                self._flat_decode_instances.extend(
                    (name, inst) for inst in pool.instances
                )
        self._ds_flat_p_rr = 0
        self._ds_flat_d_rr = 0
        # request -> (prefill_pool, prefill_instance)：KV 完成时回退 inflight_kv_tokens
        self._kv_source_instance: Dict[str, Tuple[str, str]] = {}
        # distserve 系列：prefill 时选好的 Decode 实例，等 KV 就绪后再真正入队
        self._ds_pending_decode: Dict[str, Tuple[str, str]] = {}

        from ..controller.joint_controller_instance_simulation import RequestRanker
        self.prompt_ranker = RequestRanker(window_size=REQUEST_RANK_WINDOW)
        self.decode_ranker = RequestRanker(window_size=REQUEST_RANK_WINDOW)
        # 每个请求的 (prompt_rank, response_rank) 只算一次：
        # _build_observation 可能被 peek/step 重复调用，重复 rank_after_update
        # 会污染滑动窗口并让同一个请求拿到不同分位。
        self._rank_cache: Dict[str, Tuple[float, float]] = {}
        # 逐请求 SLO（per_request_slo="tier"/"mixed" 时由请求 id / 规模确定性分档）
        self.request_slo: Dict[str, Tuple[float, float, float]] = {}
        self.request_slo_tier: Dict[str, str] = {}

        # ---- 全局塔的慢变状态（v7） ----
        # 任务难度用 EWMA 平滑，避免单个请求的规模分位抖动；
        # 积压趋势用 fast/slow 双 EWMA 之差，固定 QPS/拓扑下趋于 0，
        # 只在负载爬升或回落时明显，为 DDQN 提供真正的时序信号。
        self._ewma_prompt_norm: Optional[float] = None
        self._ewma_response_norm: Optional[float] = None
        self._ewma_backlog_fast = 0.0
        self._ewma_backlog_slow = 0.0
        self._obs_state_rid: Optional[str] = None
        self._difficulty_alpha = 0.10
        self._backlog_fast_alpha = 0.20
        self._backlog_slow_alpha = 0.02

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
        # 机器级网卡共享：每台机器 tx / rx 各一块网卡，跨机 KV 共用，同机 PCIe 不占
        self.nic_tx_available_ms: defaultdict = defaultdict(float)
        self.nic_rx_available_ms: defaultdict = defaultdict(float)
        self.nic_busy_ms: defaultdict = defaultdict(float)
        # Processor-sharing 网卡模型：按源机器聚合，所有跨机 KV 均分带宽
        self._ps_flows: defaultdict = defaultdict(dict)
        self._ps_gen: Dict[str, int] = {}
        self._ps_finish: Dict[str, float] = {}
        self._ps_instance_finish: Dict[str, float] = {}
        # work-conserving 网卡模型：每台机器上的在途 KV 传输列表
        self._wc_flows: Dict[str, list] = {}
        # 同机 PCIe 链路占用区间（P_i->D_i），用于最近 1s 占用率；不占网卡，单独统计
        self._local_flows: Dict[str, list] = {}
        self._ps_capacity: Dict[str, float] = {}
        self._ps_last_t: Dict[str, float] = {}
        self.selected_pairs: Dict[str, Tuple[str, str]] = {}
        self.event_counts: Counter = Counter()
        self.prefill_completions: Dict = {}
        self.decode_completions: Dict = {}
        self.distserve_pending: deque = deque()
        self.distserve_dispatch_scheduled = False
        # DistServe 并列时的轮询游标（对应主脚本的 _p_rr / _d_rr）
        self._ds_prefill_rr = 0
        self._ds_decode_rr = 0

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
        """决定本 episode 的池布局（默认 3P3D、每池 2 实例）。

        每侧槽位数默认 3（可用 ``max_pools_per_side`` 调整）：槽位数决定候选对
        数量 M×N，DDQN 的 replay buffer 用 ``np.stack`` 组 batch，要求同一轮内
        槽位数一致，因此训练时不要改大；评测/推理可显式放开。

        可配置项（args）：
        - ``pool_dropout_prob`` / ``pool_expand_prob``：随机删池 / 加同参副本；
        - ``instances_per_pool``：所有池的缺省实例数；
        - ``prefill_instances`` / ``decode_instances``：按池名覆盖实例数；
        - ``topology_instance_choices``：每池实例数随机候选（优先于全局缺省）；
        - ``topology_cap_scale_range``：每池算力倍数区间，同时缩放 flops /
          每实例吞吐 / 速度系数；
        - ``max_pools_per_side``：每侧槽位上限。
        """
        drop_prob = float(getattr(self.args, "pool_dropout_prob", 0.0) or 0.0)
        expand_prob = float(getattr(self.args, "pool_expand_prob", 0.0) or 0.0)
        min_pools = int(getattr(self.args, "min_pools_per_side", 2) or 1)
        # 拓扑自由度：每池实例数候选 / 算力倍数区间 / 每侧槽位上限。
        # 槽位数决定候选对数（M×N），DDQN 的 replay buffer 要求 episode 内一致，
        # 所以默认仍固定 3×3；评测或推理可显式放大。
        instance_choices = getattr(self.args, "topology_instance_choices", None)
        cap_range = getattr(self.args, "topology_cap_scale_range", None)
        pool_counts = getattr(self.args, "topology_pool_counts", None)
        max_slots = int(getattr(self.args, "max_pools_per_side", 3) or 3)

        from .topology import Topology

        # 评测/复现实验可直接指定活跃池集合（如 ["P1","P2"] / ["P1_copy",...]），
        # 未指定时才走 drop/expand 随机采样。
        explicit_p = getattr(self.args, "prefill_pools", None)
        explicit_d = getattr(self.args, "decode_pools", None)
        if explicit_p or explicit_d:
            self.topology = Topology(
                list(explicit_p) if explicit_p else list(PREFILL_POOLS),
                list(explicit_d) if explicit_d else list(DECODE_POOLS),
                max_slots_per_side=max_slots,
            )
            # 显式池集合分支不走 Topology.sample，需在此补上实例数随机化，
            # 否则 topology_instance_choices 被静默忽略（全部退化成默认 2 实例）。
            if instance_choices:
                _irng = np.random.default_rng(seed)
                for _side, _names in (
                    ("prefill", self.topology.prefill_pools),
                    ("decode", self.topology.decode_pools),
                ):
                    for _nm in _names:
                        self.topology.set_instances(
                            _side, _nm, int(_irng.choice(instance_choices)))
        else:
            self.topology = Topology.sample(
                seed=seed,
                drop_prob=drop_prob,
                expand_prob=expand_prob,
                min_pools=min_pools,
                instance_choices=instance_choices,
                cap_scale_range=cap_range,
                max_slots_per_side=max_slots,
                pool_counts=pool_counts,
            )
        # 全局缺省实例数（args.instances_per_pool）；拓扑随机优先，其次 per-pool 覆盖
        if instance_choices is None:
            base_instances = getattr(self.args, "instances_per_pool", None)
            if base_instances is not None:
                self.topology.set_all_instances(int(base_instances))
        for side, key in (("prefill", "prefill_instances"), ("decode", "decode_instances")):
            for name, n in (getattr(self.args, key, None) or {}).items():
                if name in (self.topology.prefill_pools if side == "prefill" else self.topology.decode_pools):
                    self.topology.set_instances(side, name, int(n))
        # 规格覆盖（评测不同算力机器时使用）
        for side, key in (("prefill", "prefill_pool_specs"), ("decode", "decode_pool_specs")):
            for name, fields in (getattr(self.args, key, None) or {}).items():
                active = self.topology.prefill_pools if side == "prefill" else self.topology.decode_pools
                if name in active:
                    self.topology.set_spec(side, name, **fields)

        self.prefill_slots = self.topology.prefill_slots
        self.decode_slots = self.topology.decode_slots
        self.prefill_specs = self.topology.prefill_pools
        self.decode_specs = self.topology.decode_pools
        # rank 分母只取活跃池的最大值（与主系统一致）
        self.prefill_ranks = self.topology.prefill_ranks
        self.decode_ranks = self.topology.decode_ranks
        # 固定槽位（顺序同 PAIRS 的子集），None 表示该槽位本 episode 不活跃
        self.pairs: List[Tuple[Optional[str], Optional[str]]] = self.topology.pairs
        self._p_index = self.topology.p_index
        self._d_index = self.topology.d_index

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

        segments = getattr(self.args, "dataset_segments", None)
        if segments:
            # 片段采样：覆盖整条 trace 的多个时段，且不打乱以保留突发性。
            # read_limit 缺省=None（读全盘），以 segments.read_limit 显式限流；
            # 结果按参数缓存，只有首次会真正解析 CSV。
            read_limit = segments.get("read_limit")
            rows = list(_segment_rows(
                str(dataset),
                int(segments.get("seg_len", 50)),
                int(segments.get("n_seg", 20)),
                int(segments.get("seed", 42)),
                read_limit,
            ))
        else:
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

        burst = max(1, int(getattr(self.args, "qps_burst", 1) or 1))
        for slot, (index, raw_ts, prompt_tokens, response_tokens) in enumerate(rows):
            if qps is not None:
                # qps_burst>1 时把请求按 burst 个一组同时注入：平均 QPS 不变，
                # 但会产生瞬时排队，放大"实例级负载均衡"的差异（RR vs least-load）。
                arrival_s = (slot // burst) * (burst / qps)
            else:
                arrival_s = raw_ts / time_scale
            yield (f"req-{index}", arrival_s * 1000.0, prompt_tokens, response_tokens)

    def _normalized_prefill_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                req.remaining_tokens
                for inst in pool.instances
                for req in inst.queue
            ) / max(1.0, self.prefill_specs[name].pool_prompt_throughput)
            for name, pool in self.prefill_pools.items()
        }

    def _normalized_decode_loads(self) -> Dict[str, float]:
        return {
            name: sum(
                len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
                for inst in pool.instances
            ) / max(1.0, self.decode_specs[name].pool_decode_req_num)
            for name, pool in self.decode_pools.items()
        }

    # 以下两个函数仅供 _build_observation 使用，口径与主系统 gateway 上报的
    # compute_load 一致；上面的 _normalized_* 仍保留给 pso_slo 等基线策略，
    # 避免改动它们的行为。

    def _observation_prefill_loads(self, now_ms: float) -> Dict[str, float]:
        """与主系统 prefill compute_load 同口径：

        Σ(实例实时 prompt 吞吐) / (每实例 max_prompt_throughput × 实例数)

        主系统网关的参考值是"每实例基准 × 存活实例数"；这里用池内全部实例数，
        因此实例数变化（扩容/缩容）会正确改变池级容量，而不会把扩容误读成过载。
        不截断到 1.0：保留过载信息，由特征层自行压缩。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.prefill_pools.items():
            n_inst = max(1, len(pool.instances))
            cap = max(1.0, float(self.prefill_specs[name].max_prompt_throughput) * n_inst)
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

        Σ(running + waiting) / (每实例**有效容量** × 实例数)

        分母用 ``calibrated_capacity``（L2 实测运行点），而不是
        ``max_decode_req_num``（L1 理论上限）：后者比实际并发大 16~85 倍，
        会让健康度恒等于 1，bandit 看不到「本地快满了」。
        实例数保留在分母里：池内实例多、二级均衡后确实更空闲。
        仿真中 `active` 即主系统的 running，`waiting` 即排队请求。
        不截断到 1.0：保留过载信息，由特征层自行压缩。
        """
        loads: Dict[str, float] = {}
        for name, pool in self.decode_pools.items():
            n_inst = max(1, len(pool.instances))
            per_inst = float(
                getattr(self.decode_specs[name], "effective_capacity", 0.0)
                or self.decode_specs[name].max_decode_req_num
            )
            cap = max(1.0, per_inst * n_inst)
            reqs = sum(len(inst.active) + len(inst.waiting) for inst in pool.instances)
            loads[name] = max(0.0, reqs / cap)
        return loads

    # --------------------------------------------------------- 事件处理

    def _select_flat_prefill_instance(self) -> Tuple[str, str]:
        """distserve.py 的 Prefill JSQ：在途 prompt token 最少，并列轮询。"""
        candidates = []
        for pool_name, instance in self._flat_prefill_instances:
            inflight_tokens = sum(
                max(0, int(req.prompt_tokens)) for req in instance.queue
            ) + int(getattr(instance, "inflight_kv_tokens", 0))
            candidates.append((inflight_tokens, pool_name, instance.instance_id))
        best = min(item[0] for item in candidates)
        ties = [item for item in candidates if item[0] == best]
        self._ds_flat_p_rr = (self._ds_flat_p_rr + 1) % len(ties)
        return ties[self._ds_flat_p_rr][1], ties[self._ds_flat_p_rr][2]

    def _select_flat_decode_instance(self, now_ms: float) -> Tuple[str, str]:
        """distserve.py 的 Decode 选择：gen_tps 最低，无数据视为 inf，并列比 active 再轮询。"""
        candidates = []
        for pool_name, instance in self._flat_decode_instances:
            tps = instance.gen_tps_at(now_ms)
            score = float("inf") if tps is None else tps
            candidates.append(
                (score, instance.effective_request_load(), pool_name, instance.instance_id)
            )
        candidates.sort(key=lambda item: (item[0], item[1]))
        best_tps, best_active = candidates[0][0], candidates[0][1]
        ties = [item for item in candidates if item[0] == best_tps and item[1] == best_active]
        self._ds_flat_d_rr = (self._ds_flat_d_rr + 1) % len(ties)
        return ties[self._ds_flat_d_rr][2], ties[self._ds_flat_d_rr][3]

    def _handle_arrival(self, now_ms, payload, action_idx, completed):
        from ..controller.registry import (
            DISTSERVE_BATCHED,
            DISTSERVE_FLAT,
            DISTSERVE_JSQ,
            GLOBAL_PAIR,
            PairContext,
            get_controller,
            select_distserve_prefill_instance_token_jsq,
        )

        request_id = payload["request_id"]
        prompt_tokens = payload["prompt_tokens"]
        response_tokens = payload["response_tokens"]
        if request_id not in self.request_slo:
            self.request_slo[request_id] = self._request_slo_for(
                request_id, int(prompt_tokens), int(response_tokens),
            )
            if getattr(self.args, "per_request_slo", None) in ("mixed", "fixed", "e2e_split"):
                self.request_slo_tier[request_id] = self._mixed_tier(request_id)
        spec = get_controller(self.args.policy)

        if spec.kind == DISTSERVE_BATCHED:
            self.distserve_pending.append(payload)
            if not self.distserve_dispatch_scheduled:
                self.distserve_dispatch_scheduled = True
                self._push_event(now_ms, "distserve_dispatch", {})
            return

        if spec.kind == DISTSERVE_JSQ:
            # 对齐 distserve.py：按在途 prompt token 数做 JSQ，并列轮询
            p_name, instance_id, self._ds_prefill_rr = (
                select_distserve_prefill_instance_token_jsq(
                    self.prefill_pools, self._ds_prefill_rr,
                )
            )
            self.selected_pairs[request_id] = (p_name, "")
            self.prefill_pools[p_name].enqueue_to_instance(
                instance_id, request_id, now_ms, prompt_tokens,
            )
            self.prefill_instance_counts[instance_id] += 1
            self._start_prefill_ready(p_name, now_ms)
            return

        if spec.kind == DISTSERVE_FLAT:
            # 与 distserve.py 完全一致：单层调度，直接在全部 P 实例中做 token JSQ
            p_name, instance_id = self._select_flat_prefill_instance()
            self.selected_pairs[request_id] = (p_name, "")
            self.prefill_pools[p_name].enqueue_to_instance(
                instance_id, request_id, now_ms, prompt_tokens,
            )
            self.prefill_instance_counts[instance_id] += 1
            self._start_prefill_ready(p_name, now_ms)
            return

        if spec.kind == GLOBAL_PAIR:
            # 基准策略：全部 P 实例 x 全部 D 实例按固定顺序轮询，不做负载感知
            p_name, p_instance_id, d_name, d_instance_id = self._next_global_pair()
            self.selected_pairs[request_id] = (p_name, d_name)
            self.pair_counts[f"{p_name}->{d_name}"] += 1
            self.prefill_pools[p_name].enqueue_to_instance(
                p_instance_id, request_id, now_ms, prompt_tokens,
            )
            self.prefill_instance_counts[p_instance_id] += 1
            self._global_pair_decode_instance[request_id] = d_instance_id
            self._start_prefill_ready(p_name, now_ms)
            return

        prefill_loads = self._normalized_prefill_loads()
        decode_loads = self._normalized_decode_loads()
        req_rank, decode_req_rank = self._request_ranks(payload)

        if action_idx is not None:
            p_name, d_name = self.pairs[action_idx]
        else:
            ctx = PairContext(
                req_rank=req_rank,
                decode_req_rank=decode_req_rank,
                prompt_tokens=prompt_tokens,
                response_tokens=response_tokens,
                prefill_loads=prefill_loads,
                decode_loads=decode_loads,
                network_loads=self.network_loads,
                prefill_profiles=self.prefill_profiles,
                decode_profiles=self.decode_profiles,
                decode_pools=self.decode_pools,
                args=self.args,
                env=self,
                payload=payload,
                now_ms=now_ms,
                prefill_names=tuple(n for n in self.prefill_slots if n),
                decode_names=tuple(n for n in self.decode_slots if n),
                prefill_ranks=self.prefill_ranks,
                decode_ranks=self.decode_ranks,
                prefill_specs=self.prefill_specs,
                decode_specs=self.decode_specs,
            )
            p_name, d_name = spec.select_pair(ctx)

        self.selected_pairs[request_id] = (p_name, d_name)
        self.pair_counts[f"{p_name}->{d_name}"] += 1
        instance_id = self.prefill_pools[p_name].enqueue(
            request_id, now_ms, prompt_tokens, self._slo_ttft(request_id),
            priority=self._slo_priority(request_id),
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
        from ..controller.registry import (
            select_distserve_decode_instance,
            select_distserve_decode_instance_gen_tps,
        )
        pool_name = payload["pool_name"]
        self.prefill_pools[pool_name].complete_batch(payload["instance_id"], payload["request_ids"])
        batch_transfer_end = 0.0
        for completion in payload["completions"]:
            self.prefill_completions[completion.request_id] = completion
            p_name, d_name = self.selected_pairs[completion.request_id]
            if self.args.policy == "distserve":
                # 对齐 distserve.py：gen_tps 最低优先，无数据视为 inf，并列比 active 再轮询
                d_name, d_instance_id, self._ds_decode_rr = (
                    select_distserve_decode_instance_gen_tps(
                        self.decode_pools, now_ms, self._ds_decode_rr,
                    )
                )
                self.selected_pairs[completion.request_id] = (p_name, d_name)
                self.pair_counts[f"{p_name}->{d_name}"] += 1
            elif self.args.policy == "distserve_flat":
                # 与 distserve.py 一致：prefill 返回后再在全部 D 实例中选 gen_tps 最低
                d_name, d_instance_id = self._select_flat_decode_instance(now_ms)
                self.selected_pairs[completion.request_id] = (p_name, d_name)
                self.pair_counts[f"{p_name}->{d_name}"] += 1
            elif self.args.policy == "distserve_batched":
                d_name, d_instance_id = select_distserve_decode_instance(self.decode_pools)
                self.selected_pairs[completion.request_id] = (p_name, d_name)
                self.pair_counts[f"{p_name}->{d_name}"] += 1
            transfer_end = self._schedule_kv_transfer(
                completion.request_id, completion.prompt_tokens,
                p_name, d_name, completion.complete_ms,
            )
            self._kv_source_instance[completion.request_id] = (
                p_name, payload["instance_id"],
            )
            batch_transfer_end = max(batch_transfer_end, transfer_end)
            if self.args.policy in ("distserve", "distserve_batched", "distserve_flat"):
                # 此刻只记录选中的 Decode 实例；等 KV 真正就绪（kv_done）再入队，
                # 避免使用可能被 PS 重排改写的预估完成时刻。
                self._ds_pending_decode[completion.request_id] = (d_name, d_instance_id)
        if (batch_transfer_end > 0.0
                and getattr(self.args, "enable_nic_sharing", False)
                and self.args.policy in ("distserve", "distserve_flat")):
            # 已完成 prefill、但 KV 还没交接完的请求仍计入该实例的在途 token，
            # 让 token JSQ 能感知到网卡侧积压（真实系统靠响应变慢形成同样的背压），
            # 但不阻塞实例继续做下一批 prefill。
            instance = self.prefill_pools[pool_name].get_instance(payload["instance_id"])
            instance.inflight_kv_tokens += sum(
                max(0, int(item.prompt_tokens)) for item in payload["completions"]
            )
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
        ps_resource = payload.get("ps_resource")
        if ps_resource is not None:
            flows = self._ps_flows.get(ps_resource, {})
            flow = flows.get(request_id)
            if flow is None:
                return  # 已完成或已被取消
            if now_ms + 1e-6 < float(flow.get("finish", now_ms)):
                return  # 旧事件：该传输的完成时刻已被后续重排推后
            self._ps_tick(ps_resource, now_ms)
            flows.pop(request_id, None)
            self._ps_finish.pop(request_id, None)
            self.network_busy_ms[flow["link_key"]] += max(0.0, now_ms - flow["start_ms"])
            self._ps_schedule_finishes(ps_resource, now_ms)
        active_mbps = payload["active_mbps"]
        capacity = self._link_bandwidth_mbps(p_name, d_name)
        self.network_active_mbps[(p_name, d_name)] = max(
            0.0, self.network_active_mbps[(p_name, d_name)] - active_mbps,
        )
        self.network_loads[(p_name, d_name)] = clamp(
            self.network_active_mbps[(p_name, d_name)] / max(capacity, 1e-9), 0.0, 1.0,
        )
        if self.args.policy == "global_pair_round_robin":
            _a, prompt_tokens, response_tokens = self.request_by_id[request_id]
            instance_id = self._global_pair_decode_instance.pop(request_id)
            self.decode_pools[d_name].enqueue_to_instance(
                instance_id, request_id, now_ms, prompt_tokens, response_tokens,
                self._slo_tpot(request_id),
            )
            self.decode_instance_counts[instance_id] += 1
        elif self.args.policy in ("distserve", "distserve_batched", "distserve_flat"):
            pending = self._ds_pending_decode.pop(request_id, None)
            if pending is not None:
                target_pool, instance_id = pending
                _a, prompt_tokens, response_tokens = self.request_by_id[request_id]
                self.decode_pools[target_pool].enqueue_to_instance(
                    instance_id, request_id, now_ms, prompt_tokens, response_tokens,
                )
                self.decode_instance_counts[instance_id] += 1
        else:
            _a, prompt_tokens, response_tokens = self.request_by_id[request_id]
            instance_id = self.decode_pools[d_name].enqueue(
                request_id, now_ms, prompt_tokens, response_tokens, self._slo_tpot(request_id),
                priority=self._slo_priority(request_id),
            )
            self.decode_instance_counts[instance_id] += 1
        self._start_decode_ready(d_name, now_ms)
        # KV 交接完成，释放该请求在 Prefill 实例上的在途 token 计数
        source = self._kv_source_instance.pop(request_id, None)
        if (source is not None
                and getattr(self.args, "enable_nic_sharing", False)
                and self.args.policy in ("distserve", "distserve_flat")):
            pool, inst_id = source
            tokens = int(self.request_by_id[request_id][1])
            instance = self.prefill_pools[pool].get_instance(inst_id)
            instance.inflight_kv_tokens = max(0, instance.inflight_kv_tokens - tokens)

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
        # TTFT 取客户端视角：prefill 完成 + P→D KV 传输 + 首个 decode token。
        # decode 实例要等 kv_done 才入队，所以 first_token_ms 天然覆盖了传输等待；
        # first_token_ms 缺失时（如 run_until_idle 路径）退回 prefill-only。
        ttft_prefill = float(prefill_completion.ttft_ms)
        first_token_ms = float(getattr(decode_completion, "first_token_ms", 0.0) or 0.0)
        if first_token_ms > 0:
            ttft_ms = max(ttft_prefill, first_token_ms - float(arrival_ms))
        else:
            ttft_ms = ttft_prefill
        tpot_ms = float(decode_completion.tpot_ms)
        e2e_ms = float(decode_completion.complete_ms - arrival_ms)
        slo_ttft_ms, slo_tpot_ms, slo_e2e_ms = self.request_slo.get(
            rid, (self.args.slo_ttft_ms, self.args.slo_tpot_ms, self.args.slo_e2e_ms),
        )
        slo_ttft_ms = float(slo_ttft_ms)
        slo_tpot_ms = float(slo_tpot_ms)
        slo_e2e_ms = float(slo_e2e_ms)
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
        from ..controller.registry import (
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

    def _next_global_pair(self) -> Tuple[str, str, str, str]:
        """按固定顺序返回下一个 (P 池, P 实例, D 池, D 实例) 组合。"""
        from ..controller.flat.global_pair_rr import next_global_pair

        item, self._global_pair_rr_index = next_global_pair(
            self._global_pairs, self._global_pair_rr_index,
        )
        return item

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

    def _ps_tick(self, resource: str, now_ms: float) -> None:
        """把网卡资源从上次结算推进到 now，按当前并发数均分带宽扣除已完成字节。"""
        cap = max(1e-9, self._ps_capacity.get(resource, 1e-9))
        self._ps_last_t[resource] = ps_tick(
            self._ps_flows.get(resource), self._ps_last_t.get(resource), now_ms, cap,
        )

    def _ps_schedule_finishes(self, resource: str, now_ms: float) -> None:
        """按 processor sharing 解析式计算各活跃传输的完成时刻并重排事件。"""
        flows = self._ps_flows.get(resource)
        if not flows:
            return
        cap = max(1e-9, self._ps_capacity.get(resource, 1e-9))
        for rid, finish in ps_finish_times(flows, now_ms, cap):
            flow = flows[rid]
            self._ps_finish[rid] = finish
            self._push_event(finish, "kv_done", {
                "request_id": rid,
                "p_name": flow["p_name"],
                "d_name": flow["d_name"],
                "link_key": flow["link_key"],
                "active_mbps": 0.0,
                "ps_resource": resource,
            })

    def _wc_compute_finish(self, machine: str, start_ms: float, bytes_: float) -> float:
        """work-conserving：按当前在途传输数均分机器网卡带宽，逐段推进求新传输完成时刻。"""
        cap = max(1e-9, self._ps_capacity.get(f"NIC:{machine}", 1e-9))
        return wc_finish(self._wc_flows.get(machine, []), cap, start_ms, bytes_)

    def _record_stream_finish(self, request_id: str, inst_id: str, fallback_ms: float) -> float:
        """stream 模式下记录某实例当前传输的完成时刻，用于实例内串行门控。"""
        finish = float(self._ps_finish.get(request_id, fallback_ms))
        self._ps_instance_finish[inst_id] = finish
        return finish

    def _schedule_kv_transfer(self, request_id, prompt_tokens, p_name, d_name, ready_ms) -> float:
        bandwidth = self._link_bandwidth_mbps(p_name, d_name)
        transfer_ms = kv_transfer_ms(prompt_tokens, bandwidth, self.args.compress_factor)
        link_key = f"{p_name}->{d_name}"
        is_local = self._is_local_link(p_name, d_name)
        # KV 传输开始前先经历一次链路 RTT（同机 PCIe / 跨机网络），再按带宽传输
        transfer_start = max(
            ready_ms + self._link_rtt_ms(p_name, d_name),
            self.network_available_ms[link_key],
        )
        if is_local:
            # 同机 P-D 走 PCIe，不占用网卡
            duration_ms = transfer_ms
        elif not getattr(self.args, "enable_nic_sharing", False):
            # 默认保持“每对池子一条独立链路”的旧口径
            duration_ms = transfer_ms
        else:
            # 跨机：同一台机器的出口网卡承载所有跨机 KV，
            # 队列策略可选 ps（公平共享）或 fifo（先到先服务）。
            nic_bandwidth = float(
                getattr(self.args, "nic_bandwidth_mbps", 0.0) or self.args.cross_bandwidth_mbps
            )
            efficiency = max(1e-9, float(getattr(self.args, "nic_efficiency", 1.0)))
            p_machine = str(self.prefill_specs[p_name].machine)
            resource = f"NIC:{p_machine}"
            # Mbps -> bytes/ms
            capacity_bpm = nic_bandwidth * 125.0 * efficiency
            self._ps_capacity[resource] = capacity_bpm
            bytes_ = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
            start_ms = ready_ms + self._link_rtt_ms(p_name, d_name)
            queue_mode = getattr(self.args, "nic_queue", "ps")
            if queue_mode in ("fifo", "stream"):
                if queue_mode == "stream":
                    # 实例内串行（同时最多 1 条 KV），机器网卡在活跃实例间动态均分；
                    # 另一实例空闲时本实例可占满整块带宽（work-conserving）。
                    pc = self.prefill_completions.get(request_id)
                    inst_id = getattr(pc, "instance_id", "") if pc is not None else ""
                    inst_flows = [
                        f for f in self._wc_flows.get(p_machine, [])
                        if f["inst"] == inst_id and f["end"] > start_ms
                    ]
                    if inst_flows:
                        start_ms = max(start_ms, max(f["end"] for f in inst_flows))
                    finish_ms = self._wc_compute_finish(p_machine, start_ms, bytes_)
                    self._wc_flows.setdefault(p_machine, []).append({
                        "id": request_id,
                        "inst": inst_id,
                        "start": start_ms,
                        "end": finish_ms,
                        "bytes": bytes_,
                    })
                    self._wc_flows[p_machine] = [
                        f for f in self._wc_flows[p_machine] if f["end"] > start_ms
                    ]
                    duration_ms = max(1e-9, finish_ms - start_ms)
                    inst = self.prefill_pools[p_name].get_instance(inst_id)
                    if inst is not None:
                        # 让二级调度看到实例级 KV 串行积压（否则无法避开拥塞实例）
                        inst.kv_busy_until_ms = max(inst.kv_busy_until_ms, finish_ms)
                    self.nic_busy_ms[p_machine] += duration_ms
                    self.network_busy_ms[link_key] += duration_ms
                    self.network_bytes[link_key] += bytes_
                    self._push_event(start_ms, "kv_start", {
                        "request_id": request_id,
                        "p_name": p_name,
                        "d_name": d_name,
                        "link_key": link_key,
                        "active_mbps": (bytes_ * 8.0) / duration_ms / 1000.0,
                    })
                    self._push_event(finish_ms, "kv_done", {
                        "request_id": request_id,
                        "p_name": p_name,
                        "d_name": d_name,
                        "link_key": link_key,
                        "active_mbps": 0.0,
                    })
                    return finish_ms
                start_ms = max(start_ms, self.nic_tx_available_ms[p_machine])
                duration_ms = bytes_ / max(capacity_bpm, 1e-9)
                fifo_end = start_ms + duration_ms
                self.nic_tx_available_ms[p_machine] = fifo_end
                self.nic_busy_ms[p_machine] += duration_ms
                self.network_busy_ms[link_key] += duration_ms
                self.network_bytes[link_key] += bytes_
                payload = {
                    "request_id": request_id,
                    "p_name": p_name,
                    "d_name": d_name,
                    "link_key": link_key,
                    "active_mbps": (bytes_ * 8.0) / max(duration_ms, 1e-9) / 1000.0,
                }
                self._push_event(start_ms, "kv_start", payload)
                self._push_event(fifo_end, "kv_done", payload)
                return fifo_end
            self._ps_tick(resource, start_ms)
            gen = int(self._ps_gen.get(request_id, 0)) + 1
            self._ps_gen[request_id] = gen
            self._ps_flows[resource][request_id] = {
                "remaining": float(bytes_),
                "gen": gen,
                "p_name": p_name,
                "d_name": d_name,
                "link_key": link_key,
                "start_ms": start_ms,
            }
            self._ps_schedule_finishes(resource, start_ms)
            self.network_bytes[link_key] += bytes_
            self._push_event(start_ms, "kv_start", {
                "request_id": request_id,
                "p_name": p_name,
                "d_name": d_name,
                "link_key": link_key,
                "active_mbps": 0.0,
            })
            return float(self._ps_finish.get(request_id, start_ms))
        transfer_end = transfer_start + duration_ms
        self.network_available_ms[link_key] = transfer_end
        bytes_ = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
        self.network_busy_ms[link_key] += duration_ms
        self.network_bytes[link_key] += bytes_
        if is_local:
            # 同机 PCIe 占用：按链路记录区间，供 feat7 统计最近 1s 占用率
            self._record_local_flow(link_key, transfer_start, transfer_end)
        active_mbps = (bytes_ * 8.0) / max(duration_ms, 1e-9) / 1000.0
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

    @staticmethod
    def _mixed_tier(request_id: str) -> str:
        """三档混合 SLO 的确定性分档（等概率，按请求 id 稳定哈希）。"""
        bucket = int(hashlib.md5(str(request_id).encode("utf-8")).hexdigest()[:8], 16) % 3
        return ("tight", "medium", "loose")[bucket]

    def _request_slo_for(self, request_id: str, prompt_tokens: int, response_tokens: int):
        """返回该请求的 (ttft, tpot, e2e) SLO。

        ``per_request_slo`` 缺省 None = 全局统一 SLO（与旧实验一致）。
        ``"tier"`` = QoServe 风格的分档：按请求 id 的稳定哈希分成
        tight / medium / loose 三档（40% / 40% / 20%），TTFT 预算分别
        为基准的 0.15x / 0.4x / 1.0x，TPOT 为 0.5x / 0.75x / 1.25x；
        E2E 按 TTFT + 1.5 × 输出 token × TPOT 推导，保证自洽。
        ``"e2e"`` = 只有全局 E2E 目标，按 TTFT(20%) + TPOT(70%) 拆预算，
        让二级调度器仍能逐请求判断；评估口径只看 E2E 是否达标。
        ``"mixed"`` = 三档 SLO 按请求 id 等概率混合（1/3 tight / 1/3 medium /
        1/3 loose），并按请求规模按比例缩放，保证同一档内相对紧度一致：
        conv 用 TTFT = c0 + c1 × prompt_tokens、TPOT = 10/15/20ms；
        code 用 E2E = c0 + c1 × prompt_tokens。档位写入 request_slo_tier。
        """
        mode = getattr(self.args, "per_request_slo", None)
        base_ttft = float(self.args.slo_ttft_ms)
        base_tpot = float(self.args.slo_tpot_ms)
        base_e2e = float(self.args.slo_e2e_ms)
        if mode == "fixed":
            tiers = getattr(self.args, "per_request_tiers", None)
            if tiers:
                bucket = int(hashlib.md5(str(request_id).encode("utf-8")).hexdigest()[:8], 16) % len(tiers)
                return tiers[bucket]
            return base_ttft, base_tpot, base_e2e
        if mode == "e2e_split":
            # E2E 预算按输出长度拆成 TTFT + (N-1)×TPOT_ref：
            # TTFT 预算 = E2E - 解码时间，长输出自动获得更紧的 TTFT 目标。
            tiers = getattr(self.args, "e2e_tiers", None) or []
            if tiers:
                bucket = int(hashlib.md5(str(request_id).encode("utf-8")).hexdigest()[:8], 16) % len(tiers)
                e2e = float(tiers[bucket])
            else:
                e2e = base_e2e
            ref_tpot = float(getattr(self.args, "e2e_ref_tpot_ms", 20.0))
            min_ttft = float(getattr(self.args, "e2e_min_ttft_ms", 50.0))
            decode_ms = max(0, int(response_tokens)) * ref_tpot
            ttft = max(min_ttft, e2e - decode_ms)
            return ttft, ref_tpot, e2e
        if mode == "mixed":
            tier = self._mixed_tier(request_id)
            prompt = max(1, int(prompt_tokens))
            response = max(1, int(response_tokens))
            objective = getattr(self.args, "slo_objective", "ttft_tpot")
            if objective == "e2e":
                e2e = {
                    "tight": 300.0 + 0.15 * prompt,
                    "medium": 600.0 + 0.35 * prompt,
                    "loose": 1500.0 + 0.80 * prompt,
                }[tier]
                return 0.6 * e2e, max(1.0, 0.3 * e2e / response), e2e
            ttft = {
                "tight": 400.0 + 0.25 * prompt,
                "medium": 800.0 + 0.50 * prompt,
                "loose": 2000.0 + 1.20 * prompt,
            }[tier]
            tpot = {"tight": 10.0, "medium": 15.0, "loose": 20.0}[tier]
            return ttft, tpot, ttft + 1.5 * response * tpot
        if mode == "e2e":
            target = base_e2e
            ttft = 0.2 * target
            tpot = max(1.0, 0.7 * target / max(1, int(response_tokens)))
            return ttft, tpot, target
        if mode != "tier":
            return base_ttft, base_tpot, base_e2e

        digest = hashlib.md5(str(request_id).encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        if bucket < 40:          # tight：接近当前负载下的可达边界
            ttft_f, tpot_f = 0.15, 0.5
        elif bucket < 80:        # medium
            ttft_f, tpot_f = 0.4, 0.75
        else:                    # loose
            ttft_f, tpot_f = 1.0, 1.25
        ttft = base_ttft * ttft_f
        tpot = base_tpot * tpot_f
        e2e = ttft + 1.5 * max(1, int(response_tokens)) * tpot
        # 不超过全局 E2E 的 3 倍，避免长输出请求的目标完全失去意义
        e2e = min(e2e, base_e2e * 3.0)
        return ttft, tpot, e2e

    def _slo_ttft(self, request_id: str) -> float:
        return self.request_slo.get(
            request_id, (self.args.slo_ttft_ms, self.args.slo_tpot_ms, self.args.slo_e2e_ms),
        )[0]

    def _slo_tpot(self, request_id: str) -> float:
        return self.request_slo.get(
            request_id, (self.args.slo_ttft_ms, self.args.slo_tpot_ms, self.args.slo_e2e_ms),
        )[1]

    def _slo_priority(self, request_id: str) -> int:
        """SLO 档位 -> 0=tight, 1=medium, 2=loose；供二级调度做按类分流。"""
        return {"tight": 0, "medium": 1, "loose": 2}.get(
            self.request_slo_tier.get(request_id, ""), 1,
        )

    def _machine_network_util(self, now_ms: float) -> Dict[str, float]:
        """机器级网卡占用率：最近 CROSS_LINK_UTIL_WINDOW_MS(3000ms) 窗口内，
        跨机 KV 流的「占用时长 / 窗口」，P 出口与 D 入口都计入。

        网卡是**机器级共享资源**（170=P1+D1、169=P2+D2、167=P3、166=D3），
        同一台机器上的 P 和 D 抢同一份额度，所以必须按机器聚合，而不是按池对。
        机内 PCIe 流量不计入网卡。

        跨机 KV 在同一网卡上排队串行，传输时长 ∝ 字节数 / 带宽，因此
        「时间占用率」与「字节 / 带宽」数值等价；窗口取 3000ms（而不是本地的
        1000ms），是因为单次跨机传输常超过 1s，1000ms 窗口会被单条流长期打满。
        """
        window = CROSS_LINK_UTIL_WINDOW_MS
        t0 = float(now_ms) - window
        now = float(now_ms)
        busy: Dict[str, float] = defaultdict(float)

        def add(p_name: str, d_name: str, start_ms: float, finish_ms: float):
            lo = max(float(start_ms), t0)
            hi = min(float(finish_ms), now)
            if hi <= lo:
                return
            dur = hi - lo
            pm = str(self.prefill_specs[p_name].machine)
            dm = str(self.decode_specs[d_name].machine)
            busy[pm] += dur
            if dm != pm:
                busy[dm] += dur  # D 侧入口同样占用该机器网卡

        # 网卡共享（ps/fifo）模式：按 request_id 查真实完成时间
        for resource in list(getattr(self, "_ps_flows", {}).keys()):
            for rid, flow in list(self._ps_flows[resource].items()):
                finish = self._ps_finish.get(rid)
                if finish is None:
                    continue
                add(flow["p_name"], flow["d_name"], flow["start_ms"], float(finish))

        # stream 模式（每实例串行）的在途流：只记到机器侧
        for machine, flows in list(getattr(self, "_wc_flows", {}).items()):
            for flow in flows:
                lo = max(float(flow["start"]), t0)
                hi = min(float(flow["end"]), now)
                if hi > lo:
                    busy[machine] += hi - lo

        return {m: clamp(v / window, 0.0, 1.0) for m, v in busy.items()}

    def _record_local_flow(self, link_key: str, start_ms: float, end_ms: float) -> None:
        """记录一次同机 PCIe 传输的占用区间（只保留最近窗口内的，避免无限增长）。"""
        flows = self._local_flows.setdefault(link_key, [])
        flows.append((float(start_ms), float(end_ms)))
        cutoff = float(end_ms) - LOCAL_LINK_UTIL_WINDOW_MS
        if len(flows) > 64:
            self._local_flows[link_key] = [f for f in flows if f[1] > cutoff]

    def _local_link_util(self, now_ms: float) -> Dict[str, float]:
        """同机 PCIe 链路最近 1s 占用率 = Σ(传输时长 ∩ 窗口) / 窗口。

        本地链路是单服务器串行（后到者等待 ``network_available_ms``），且传输时长
        按标称带宽 20000Mbps 计算，因此『时间占用』与『字节 / 带宽』数值等价。
        """
        window = LOCAL_LINK_UTIL_WINDOW_MS
        t0 = float(now_ms) - window
        now = float(now_ms)
        out: Dict[str, float] = {}
        for link_key, flows in self._local_flows.items():
            busy = 0.0
            for start, end in flows:
                lo = max(start, t0)
                hi = min(end, now)
                if hi > lo:
                    busy += hi - lo
            out[link_key] = clamp(busy / window, 0.0, 1.0)
        return out

    def _build_observation(self, arrival_payload: dict, now_ms: float) -> Observation:
        """构造 7 维 state 与 (M×N)×6 的 pair 特征（v7，双塔）。

            state = [prompt_norm_ewma, response_norm_ewma,   # 任务难度（慢变）
                     p_health_mean, d_health_mean,           # 全局压力（越大越健康）
                     backlog_trend,                          # 积压趋势（fast-slow EWMA）
                     pair_scale, cap_scale]                  # 规模感知

            pair = [p_match, n_match, d_match,        # 1 - 三段容量损失
                    p_health, d_health, net_health]   # 1 - 三段负载

        pair 的 6 维全部统一为「越大越好」：
        - 匹配度 = 1 - PSO 非对称容量损失（不再乘 alpha 时间占比）
        - 负载健康度 = 1 - 负载（负载先用 s(x)=x/(1+x) 压缩）

        state 的设计目标：QPS / 拓扑固定时基本不变，便于跨场景比较。
        - prompt/response_norm_ewma：请求规模分位的 EWMA（alpha=0.1），
          抑制单个请求的抖动，反映“当前任务难度”；
        - p/d_health_mean：各活跃池健康度的简单平均（越大越空闲）；
        - backlog_trend：积压比例的 fast(0.2)/slow(0.02) EWMA 之差，
          稳态趋 0、爬升为正、回落为负，是 DDQN 唯一的显式时序信号；
        - pair_scale = n_pairs/(n_pairs+8)：候选对数的半饱和归一化；
        - cap_scale = clip(log2(1+N)/6, 0, 1)，N=活跃 P+D 实例总数，
          提供绝对规模感知（rank 只是池间相对值，跨拓扑不可比）。

        网络压力在 pair 的 net_health 里已经逐对体现，state 不再重复。
        负载直接使用与主系统 compute_load 同口径的实时值（分母已含实例数），
        不截断到 1.0，只保留过载信息给 s(x)=x/(1+x) 压缩。
        只有活跃池 / 活跃链路参与计算。
        """
        prompt_tokens = int(arrival_payload["prompt_tokens"])

        # ---- 池级负载（与主系统 compute_load 同口径，不截断） ----
        prefill_loads = self._observation_prefill_loads(now_ms)
        decode_loads = self._observation_decode_loads()

        p_names = [n for n in self.prefill_slots if n]
        d_names = [n for n in self.decode_slots if n]
        p_loads = [prefill_loads[n] for n in p_names]
        d_loads = [decode_loads[n] for n in d_names]

        # 请求规模：用滑动窗口分位（0.01~0.99），与 PSO 的 RequestRanker 一致。
        prompt_norm, response_norm = self._request_ranks(arrival_payload)

        # ---- 链路：标称带宽、净传输时间（标称带宽 + RTT）、实时利用率 ----
        kv_bytes = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * self.args.compress_factor
        net_times: List[float] = []
        link_utils: List[float] = []
        net_util_by_machine = self._machine_network_util(now_ms)
        local_util_by_link = self._local_link_util(now_ms)
        for p_name in p_names:
            for d_name in d_names:
                bandwidth = self._link_bandwidth_mbps(p_name, d_name)
                rtt_ms = self._link_rtt_ms(p_name, d_name)
                if bandwidth > 0:
                    net_time_ms = rtt_ms + (kv_bytes * 8.0) / (bandwidth * 1000.0)
                else:
                    net_time_ms = float("inf")
                net_times.append(net_time_ms)
                pm = str(self.prefill_specs[p_name].machine)
                dm = str(self.decode_specs[d_name].machine)
                if pm == dm:
                    # 本地候选：只走该机 PCIe 专用链路（P_i->D_i），与跨机网卡无关
                    link_util = local_util_by_link.get(f"{p_name}->{d_name}", 0.0)
                else:
                    # 跨机候选：含 P 出向与 D 入向两端，任一端拥塞即视为拥塞，取两端较大值
                    link_util = max(
                        net_util_by_machine.get(pm, 0.0),
                        net_util_by_machine.get(dm, 0.0),
                    )
                link_utils.append(link_util)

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

        p_ranks = [self.prefill_ranks[n] for n in p_names]
        d_ranks = [self.decode_ranks[n] for n in d_names]

        # ---- state (7,)：慢变难度 + 全局压力 + 积压趋势 + 规模感知 ----
        p_health_mean = float(np.mean([1.0 - _saturate(x) for x in p_loads])) if p_loads else 0.0
        d_health_mean = float(np.mean([1.0 - _saturate(x) for x in d_loads])) if d_loads else 0.0

        # 任务难度 EWMA：同一个 request 可能被 peek/step 重复构建观察，按 rid 去重
        rid = arrival_payload.get("request_id")
        if rid != self._obs_state_rid:
            if self._ewma_prompt_norm is None:
                self._ewma_prompt_norm = prompt_norm
                self._ewma_response_norm = response_norm
            else:
                a = self._difficulty_alpha
                self._ewma_prompt_norm += a * (prompt_norm - self._ewma_prompt_norm)
                self._ewma_response_norm += a * (response_norm - self._ewma_response_norm)

            # 积压比例（0~1，越大越忙）：fast - slow 作为趋势
            backlog_ratio = 0.5 * (
                (float(np.mean([_saturate(x) for x in p_loads])) if p_loads else 0.0)
                + (float(np.mean([_saturate(x) for x in d_loads])) if d_loads else 0.0)
            )
            self._ewma_backlog_fast += self._backlog_fast_alpha * (backlog_ratio - self._ewma_backlog_fast)
            self._ewma_backlog_slow += self._backlog_slow_alpha * (backlog_ratio - self._ewma_backlog_slow)
            self._obs_state_rid = rid

        backlog_trend = float(np.clip(self._ewma_backlog_fast - self._ewma_backlog_slow, -1.0, 1.0))

        # 规模感知：候选对数（半饱和）与活跃实例总数（对数归一化）
        n_pairs = sum(1 for p, d in self.pairs if p and d)
        pair_scale = n_pairs / (n_pairs + 8.0) if n_pairs > 0 else 0.0
        total_instances = sum(len(pool.instances) for pool in self.prefill_pools.values()) + sum(
            len(pool.instances) for pool in self.decode_pools.values()
        )
        cap_scale = float(np.clip(np.log2(1.0 + total_instances) / 6.0, 0.0, 1.0))

        state = np.array(
            [
                self._ewma_prompt_norm if self._ewma_prompt_norm is not None else prompt_norm,
                self._ewma_response_norm if self._ewma_response_norm is not None else response_norm,
                p_health_mean,
                d_health_mean,
                backlog_trend,
                pair_scale,
                cap_scale,
            ],
            dtype=np.float32,
        )

        # ---- pair_feats (N, 6)：M×N 槽位，不活跃槽位填 0 ----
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

            # 6 维统一成「越大越好」：匹配度 = 1 - 损失；负载健康度 = 1 - 负载。
            pair_feats[slot] = [
                clamp(1.0 - p_loss, 0.0, 1.0),                       # 输入侧容量匹配度
                clamp(1.0 - n_loss, 0.0, 1.0),                       # 网络侧容量匹配度
                clamp(1.0 - d_loss, 0.0, 1.0),                       # 输出侧容量匹配度
                clamp(1.0 - _saturate(p_loads[i]), 0.0, 1.0),        # prefill 负载健康度
                clamp(1.0 - _saturate(d_loads[j]), 0.0, 1.0),        # decode 负载健康度
                1.0 / (1.0 + link_utils[idx]),                       # 链路健康度 1/(1+占用率)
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
        from .metrics import collect_result

        return collect_result(self)

# 注意：instance_policies_for_controller_policy 在 get_result 内部延迟导入，避免循环导入。
