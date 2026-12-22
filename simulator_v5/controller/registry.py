"""一级调度注册表：策略名 -> 控制器规格，是策略注册的唯一入口。

每种策略只在这里登记一次，仿真环境与实验脚本统一通过
``get_controller(policy)`` 取用，不再散落 if/elif。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

from .flat.distserve import (
    select_distserve_decode_instance,
    select_distserve_decode_instance_gen_tps,
    select_distserve_prefill_instance,
    select_distserve_prefill_instance_token_jsq,
    take_distserve_prefill_batch,
)
from .flat.global_pair_rr import next_global_pair
from .primary.adaptive import select_pair_adaptive_variance
from .primary.least_load import select_pair_least_load
from .primary.learned import select_pair_bandit, select_pair_learned
from .primary.local import select_pair_local
from .primary.max_compute import select_pair_max_compute
from .primary.pso import select_pair_pso
from .primary.rr import select_pair_round_robin

# 控制器形态
PRIMARY = "primary"                  # 一级选池 + 二级选实例
GLOBAL_PAIR = "global_pair"          # 不分层级，全实例配对轮询
DISTSERVE_JSQ = "distserve_jsq"      # DistServe：P 侧 token JSQ，D 侧 gen_tps
DISTSERVE_FLAT = "distserve_flat"    # DistServe 扁平实例对齐版
DISTSERVE_BATCHED = "distserve_batched"  # DistServe + 网关 FCFS 逻辑批


@dataclass(frozen=True)
class PairContext:
    """一次 (P, D) 选池决策所需的全部输入。"""

    req_rank: float
    decode_req_rank: float
    prompt_tokens: int
    response_tokens: int
    prefill_loads: Dict[str, float]
    decode_loads: Dict[str, float]
    network_loads: Dict[Tuple[str, str], float]
    prefill_profiles: Dict
    decode_profiles: Dict
    decode_pools: Dict
    args: object
    env: object = None
    payload: Optional[dict] = None
    now_ms: float = 0.0
    # 当前拓扑的活跃池（含扩容副本）与规格/rank；基线控制器据此限定候选集合，
    # 避免在 drop / 自定义规格后仍去访问不存在的池。
    prefill_names: Sequence[str] = ()
    decode_names: Sequence[str] = ()
    prefill_ranks: Optional[Dict[str, float]] = None
    decode_ranks: Optional[Dict[str, float]] = None
    prefill_specs: Optional[Dict] = None
    decode_specs: Optional[Dict] = None


@dataclass(frozen=True)
class ControllerSpec:
    name: str
    kind: str
    secondary: Tuple[str, str]
    select_pair: Optional[Callable[[PairContext], Tuple[str, str]]] = None


def _ctx_pso(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_pso(
        ctx.req_rank, ctx.prompt_tokens, ctx.prefill_loads, ctx.decode_loads,
        ctx.network_loads, ctx.args,
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
        prefill_ranks=ctx.prefill_ranks,
        decode_ranks=ctx.decode_ranks,
    )


def _ctx_rr(ctx: PairContext) -> Tuple[str, str]:
    p_name, d_name, ctx.env._rr_index = select_pair_round_robin(
        ctx.env._rr_index,
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
    )
    return p_name, d_name


def _ctx_least_load(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_least_load(
        ctx.prefill_loads, ctx.decode_loads,
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
    )


def _ctx_max_compute(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_max_compute(
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
        prefill_specs=ctx.prefill_specs,
        decode_specs=ctx.decode_specs,
    )


def _ctx_adaptive(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_adaptive_variance(
        ctx.req_rank, ctx.decode_req_rank, ctx.prompt_tokens, ctx.response_tokens,
        ctx.prefill_loads, ctx.decode_loads, ctx.network_loads,
        ctx.prefill_profiles, ctx.decode_profiles, ctx.decode_pools, ctx.args,
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
        prefill_ranks=ctx.prefill_ranks,
        decode_ranks=ctx.decode_ranks,
        prefill_specs=ctx.prefill_specs,
        decode_specs=ctx.decode_specs,
    )


def _ctx_learned(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_learned(ctx.env, ctx.payload, ctx.now_ms)


def _ctx_learned_bandit(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_bandit(ctx.env, ctx.payload, ctx.now_ms)


def _ctx_local(ctx: PairContext) -> Tuple[str, str]:
    return select_pair_local(
        ctx.prefill_loads, ctx.decode_loads,
        prefill_names=ctx.prefill_names or None,
        decode_names=ctx.decode_names or None,
        is_local=ctx.env._is_local_link if ctx.env is not None else None,
    )


CONTROLLER_REGISTRY: Dict[str, ControllerSpec] = {
    "pso_slo": ControllerSpec("pso_slo", PRIMARY, ("slo_aware", "slo_aware"), _ctx_pso),
    "round_robin": ControllerSpec("round_robin", PRIMARY, ("round_robin", "round_robin"), _ctx_rr),
    "least_load": ControllerSpec("least_load", PRIMARY, ("least_load", "least_load"), _ctx_least_load),
    "max_compute": ControllerSpec("max_compute", PRIMARY, ("slo_aware", "slo_aware"), _ctx_max_compute),
    "adaptive_variance": ControllerSpec(
        "adaptive_variance", PRIMARY, ("slo_aware", "slo_aware_least_load_safe"), _ctx_adaptive,
    ),
    "learned_scorer": ControllerSpec("learned_scorer", PRIMARY, ("slo_aware", "slo_aware"), _ctx_learned),
    "learned_bandit": ControllerSpec("learned_bandit", PRIMARY, ("slo_aware", "slo_aware"), _ctx_learned_bandit),
    "local_pd": ControllerSpec("local_pd", PRIMARY, ("round_robin", "round_robin"), _ctx_local),
    "global_pair_round_robin": ControllerSpec(
        "global_pair_round_robin", GLOBAL_PAIR, ("round_robin", "round_robin"),
    ),
    "distserve": ControllerSpec("distserve", DISTSERVE_JSQ, ("slo_aware", "slo_aware")),
    "distserve_flat": ControllerSpec("distserve_flat", DISTSERVE_FLAT, ("slo_aware", "slo_aware")),
    "distserve_batched": ControllerSpec("distserve_batched", DISTSERVE_BATCHED, ("slo_aware", "slo_aware")),
}


def get_controller(policy: str) -> ControllerSpec:
    """按策略名取控制器规格；未注册策略直接报错。"""
    try:
        return CONTROLLER_REGISTRY[policy]
    except KeyError:
        raise ValueError(f"unknown policy: {policy}") from None


def instance_policies_for_controller_policy(
    policy: str,
    prefill_override: Optional[str] = None,
    decode_override: Optional[str] = None,
) -> Tuple[str, str]:
    """返回 (prefill 二级策略, decode 二级策略)。

    prefill_override / decode_override 用于组合矩阵测试：一级策略决定 P/D 池的选择，
    二级策略单独指定，从而可以交叉对比不同一级与二级调度组合。
    """
    prefill_policy, decode_policy = get_controller(policy).secondary
    return (
        prefill_override or prefill_policy,
        decode_override or decode_policy,
    )


__all__ = [
    "CONTROLLER_REGISTRY",
    "ControllerSpec",
    "PairContext",
    "PRIMARY",
    "GLOBAL_PAIR",
    "DISTSERVE_JSQ",
    "DISTSERVE_FLAT",
    "DISTSERVE_BATCHED",
    "get_controller",
    "instance_policies_for_controller_policy",
    "select_distserve_decode_instance",
    "select_distserve_decode_instance_gen_tps",
    "select_distserve_prefill_instance",
    "select_distserve_prefill_instance_token_jsq",
    "take_distserve_prefill_batch",
    "next_global_pair",
]
