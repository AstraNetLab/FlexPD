"""系统拓扑：池规格、活跃池布局与增删/扩缩容操作。

池规格（机器算力、显存带宽、实例数、速度系数）来自 ``pools``，链路模型来自
``network``；本模块在此基础上提供可变的 ``Topology``：

- 每个池可以有独立规格（算力 / 带宽 / 每实例容量），不再被模块常量锁死；
- 每个池可以有独立实例数（``instances``），池级容量 = 每实例容量 × 实例数；
- 支持增删池、扩容同参副本、按算力倍数随机采样，供强化学习课程使用。

注意：``pair_feats`` 的槽位是 ``len(prefill_slots) × len(decode_slots)``。训练时
DDQN 的 replay buffer 用 ``np.stack`` 组 batch，要求 episode 内槽位数一致；
因此仿真器默认把每侧槽位上限设为 3（9 个候选对），只为评测/推理放开。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .network import (
    is_local_pair,
    link_bandwidth_mbps,
    link_rtt_ms,
    network_time_ms,
    transfer_time_ms,
)
from .pools import (
    DECODE_POOLS,
    DECODE_RANKS,
    DEFAULT_DATASET,
    POOL_COPY_SUFFIX,
    PREFILL_POOLS,
    PREFILL_RANKS,
    QWEN25_7B_KV_BYTES_PER_TOKEN,
    DecodePoolSpec,
    PrefillPoolSpec,
    base_pool_name,
    build_rank_map,
    clamp,
)

def sample_side_slots(base_specs, drop_prob, expand_prob, min_pools, rng,
                      pool_counts=None) -> List[Optional[str]]:
    """决定一侧的活跃池槽位。

    ``pool_counts`` 给定时候选集为「随机保留恰好 n 个基础池」（n 从候选中抽），
    这是 v3 的随机化口径：拓扑变化 = 变池数量，不再单设掉线概率。
    否则退回旧行为：按 ``drop_prob`` 随机 drop，必要时 expand 同参副本。
    """
    if pool_counts:
        base = list(base_specs)
        n_keep = max(1, min(len(base), int(rng.choice(list(pool_counts)))))
        shuffled = list(base)
        rng.shuffle(shuffled)
        keep = set(shuffled[:n_keep])
        return [name if name in keep else None for name in base]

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


def _derive_spec(table, name: str):
    """按副本后缀还原基础池，返回该池名的规格副本。"""
    base = base_pool_name(name)
    if base not in table:
        raise KeyError(f"未知池 {name!r}：基础池 {base!r} 不在规格表中")
    return replace(table[base], name=name)


def _sample_side_specs(
    table: Dict[str, object],
    slots: Sequence[Optional[str]],
    rng: random.Random,
    instance_choices: Optional[Sequence[int]] = None,
    cap_scale_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    """按基础池采样算力倍数与实例数，副本与本体共享同一组参数。"""
    specs: Dict[str, object] = {}
    scale_by_base: Dict[str, float] = {}
    inst_by_base: Dict[str, int] = {}
    for name in slots:
        if not name:
            continue
        base = base_pool_name(name)
        if base not in table:
            continue
        if base not in scale_by_base:
            scale_by_base[base] = (
                float(rng.uniform(*cap_scale_range)) if cap_scale_range else 1.0
            )
            inst_by_base[base] = (
                int(rng.choice(list(instance_choices)))
                if instance_choices else int(getattr(table[base], "instances", 2))
            )
        spec = table[base].scaled(scale_by_base[base], instances=inst_by_base[base])
        specs[name] = replace(spec, name=name)
    return specs


@dataclass
class Topology:
    """可变的池布局；``None`` 表示该槽位当前不活跃（可被 add / expand 复用）。

    ``prefill_specs`` / ``decode_specs`` 是"池名 -> 规格"的注册表：显式给出则
    使用之（允许自定义算力 / 带宽 / 实例数），缺省时按基础池常量派生。
    """

    prefill_slots: List[Optional[str]]
    decode_slots: List[Optional[str]]
    prefill_specs: Dict[str, PrefillPoolSpec] = field(default_factory=dict)
    decode_specs: Dict[str, DecodePoolSpec] = field(default_factory=dict)
    # None = 不限制（可 append 新槽位）；训练时由 env 固定为 3。
    max_slots_per_side: Optional[int] = None

    prefill_pools: Dict[str, PrefillPoolSpec] = field(init=False, repr=False)
    decode_pools: Dict[str, DecodePoolSpec] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.prefill_slots = list(self.prefill_slots)
        self.decode_slots = list(self.decode_slots)
        self.refresh()

    # ------------------------------------------------------------- 构造
    @classmethod
    def uniform(cls) -> "Topology":
        return cls(list(PREFILL_POOLS), list(DECODE_POOLS))

    @classmethod
    def sample(
        cls,
        seed: int = 0,
        drop_prob: float = 0.0,
        expand_prob: float = 0.0,
        min_pools: int = 2,
        instance_choices: Optional[Sequence[int]] = None,
        cap_scale_range: Optional[Tuple[float, float]] = None,
        max_slots_per_side: Optional[int] = 3,
        pool_counts: Optional[Sequence[int]] = None,
    ) -> "Topology":
        """随机采样一个拓扑。

        - ``pool_counts``：每侧活跃池数量的候选（如 [2, 3]），给定后按「随机保留
          恰好 n 个基础池」采样，``drop_prob`` / ``expand_prob`` 不再生效；
        - ``instance_choices``：每实例数候选（如 [1, 2, 4]），副本与本体一致；
        - ``cap_scale_range``：算力倍数区间；v3 已弃用（算力不能随机变）；
        - ``max_slots_per_side``：每侧槽位上限，默认 3（保证 9 个候选对）。
        """
        rng = random.Random(seed)
        p_slots = sample_side_slots(
            PREFILL_POOLS, drop_prob, expand_prob, min_pools, rng, pool_counts,
        )
        d_slots = sample_side_slots(
            DECODE_POOLS, drop_prob, expand_prob, min_pools, rng, pool_counts,
        )
        return cls(
            p_slots,
            d_slots,
            _sample_side_specs(PREFILL_POOLS, p_slots, rng, instance_choices, cap_scale_range),
            _sample_side_specs(DECODE_POOLS, d_slots, rng, instance_choices, cap_scale_range),
            max_slots_per_side=max_slots_per_side,
        )

    # ------------------------------------------------------------- 刷新
    def refresh(self) -> None:
        # 补齐缺失规格（例如直接构造时只给了槽位名）
        for name in self.prefill_slots:
            if name and name not in self.prefill_specs:
                self.prefill_specs[name] = _derive_spec(PREFILL_POOLS, name)
        for name in self.decode_slots:
            if name and name not in self.decode_specs:
                self.decode_specs[name] = _derive_spec(DECODE_POOLS, name)
        self.prefill_pools = {
            name: replace(self.prefill_specs[name], name=name)
            for name in self.prefill_slots if name
        }
        self.decode_pools = {
            name: replace(self.decode_specs[name], name=name)
            for name in self.decode_slots if name
        }

    # ------------------------------------------------------------- 查询
    @property
    def prefill_ranks(self) -> Dict[str, float]:
        return build_rank_map({name: spec.flops for name, spec in self.prefill_pools.items()})

    @property
    def decode_ranks(self) -> Dict[str, float]:
        return build_rank_map({name: spec.mem_bandwidth for name, spec in self.decode_pools.items()})

    @property
    def pairs(self) -> List[Tuple[Optional[str], Optional[str]]]:
        return [(p, d) for p in self.prefill_slots for d in self.decode_slots]

    @property
    def p_index(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(n for n in self.prefill_slots if n)}

    @property
    def d_index(self) -> Dict[str, int]:
        return {name: i for i, name in enumerate(n for n in self.decode_slots if n)}

    # ------------------------------------------------------------- 规格变更
    def _registry(self, side: str) -> Dict[str, object]:
        return self.prefill_specs if side == "prefill" else self.decode_specs

    def set_spec(self, side: str, name: str, **fields) -> None:
        """覆盖某个池的规格字段（flops / mem_bandwidth / instances / speed_factor 等）。"""
        registry = self._registry(side)
        if name not in registry:
            raise KeyError(f"{side} 池 {name!r} 不在当前拓扑中")
        registry[name] = replace(registry[name], **fields)
        self.refresh()

    def set_instances(self, side: str, name: str, instances: int) -> None:
        self.set_spec(side, name, instances=max(1, int(instances)))

    def set_all_instances(self, instances: int, side: Optional[str] = None) -> None:
        """给全部池（或某一侧）设置相同的实例数。"""
        sides = (side,) if side in ("prefill", "decode") else ("prefill", "decode")
        n = max(1, int(instances))
        for current in sides:
            for name in list(self._registry(current)):
                self._registry(current)[name] = replace(
                    self._registry(current)[name], instances=n
                )
        self.refresh()

    # ------------------------------------------------------------- 增删/扩缩容
    def _slots(self, side: str) -> List[Optional[str]]:
        if side not in ("prefill", "decode"):
            raise ValueError(f"unknown pool side: {side}")
        return self.prefill_slots if side == "prefill" else self.decode_slots

    def _table(self, side: str):
        return PREFILL_POOLS if side == "prefill" else DECODE_POOLS

    def remove(self, name: str) -> bool:
        """停用任意一侧的池（槽位置 None，规格一并移除）。"""
        changed = False
        for slots, registry in (
            (self.prefill_slots, self.prefill_specs),
            (self.decode_slots, self.decode_specs),
        ):
            if name in slots:
                slots[slots.index(name)] = None
                registry.pop(name, None)
                changed = True
        if changed:
            self.refresh()
        return changed

    def add(
        self,
        side: str,
        name: str,
        base_name: Optional[str] = None,
        spec=None,
        instances: Optional[int] = None,
    ) -> bool:
        """把池加入拓扑：优先复用空槽，无空槽且未达上限时追加。

        ``spec`` 可显式传入自定义规格；缺省时按 ``base_name``（或名字后缀）
        从常量表派生。``instances`` 可覆盖该池实例数。
        """
        slots = self._slots(side)
        if name in slots:
            return False
        if spec is None:
            base = base_name or base_pool_name(name)
            table = self._table(side)
            if base not in table:
                return False
            spec = replace(table[base], name=name)
        if instances is not None:
            spec = replace(spec, instances=max(1, int(instances)), name=name)
        else:
            spec = replace(spec, name=name)

        free = next((i for i, existing in enumerate(slots) if existing is None), None)
        if free is None:
            if self.max_slots_per_side is not None and len(slots) >= self.max_slots_per_side:
                return False
            slots.append(name)
        else:
            slots[free] = name

        self._registry(side)[name] = spec
        self.refresh()
        return True

    def scale(
        self,
        side: str,
        delta: int,
        instances: Optional[int] = None,
        cap_scale: float = 1.0,
    ) -> int:
        """扩缩容：delta > 0 加入同参副本，delta < 0 移除副本，返回实际变动数。"""
        slots = self._slots(side)
        changed = 0
        if delta > 0:
            active = [n for n in slots if n]
            for index in range(delta):
                if not active:
                    break
                base = active[index % len(active)]
                copy_name = f"{base}{POOL_COPY_SUFFIX}{changed + 1}"
                copy_spec = self._registry(side)[base].scaled(cap_scale, instances=instances)
                if not self.add(side, copy_name, spec=copy_spec):
                    break
                active.append(copy_name)
                changed += 1
        elif delta < 0:
            for _ in range(-delta):
                copies = [n for n in slots if n and POOL_COPY_SUFFIX in n]
                if not copies:
                    break
                self.remove(copies[-1])
                changed += 1
        return changed

    # ------------------------------------------------------------- 描述
    def describe(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """返回可序列化的拓扑摘要，便于日志与测试断点。"""
        return {
            "prefill": {
                name: {
                    "machine": spec.machine,
                    "flops": spec.flops,
                    "instances": spec.instances,
                    "speed_factor": spec.speed_factor,
                    "pool_prompt_throughput": spec.pool_prompt_throughput,
                }
                for name, spec in self.prefill_pools.items()
            },
            "decode": {
                name: {
                    "machine": spec.machine,
                    "mem_bandwidth": spec.mem_bandwidth,
                    "instances": spec.instances,
                    "speed_factor": spec.speed_factor,
                    "pool_decode_req_num": spec.pool_decode_req_num,
                }
                for name, spec in self.decode_pools.items()
            },
        }


__all__ = [
    "Topology",
    "POOL_COPY_SUFFIX",
    "base_pool_name",
    "sample_side_slots",
    "DEFAULT_DATASET",
    "DECODE_POOLS",
    "DECODE_RANKS",
    "PREFILL_POOLS",
    "PREFILL_RANKS",
    "QWEN25_7B_KV_BYTES_PER_TOKEN",
    "DecodePoolSpec",
    "PrefillPoolSpec",
    "build_rank_map",
    "clamp",
    "is_local_pair",
    "link_bandwidth_mbps",
    "link_rtt_ms",
    "network_time_ms",
    "transfer_time_ms",
]
