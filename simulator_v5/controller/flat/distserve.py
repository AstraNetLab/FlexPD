"""DistServe 扁平调度：直接在全部 P/D 实例上做全局选择。"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Tuple


def take_distserve_prefill_batch(pending: deque, max_batch_tokens: int) -> List[Dict]:
    """Pop one FCFS DistServe logical batch from the gateway queue.

    A head request whose prompt is at least L_m runs alone. Otherwise requests
    are admitted in arrival order until the next one would exceed L_m.
    """
    if not pending:
        return []
    limit = max(1, int(max_batch_tokens))
    first_tokens = int(pending[0]["prompt_tokens"])
    if first_tokens >= limit:
        return [pending.popleft()]
    batch: List[Dict] = []
    total_tokens = 0
    while pending:
        next_tokens = int(pending[0]["prompt_tokens"])
        if batch and total_tokens + next_tokens > limit:
            break
        batch.append(pending.popleft())
        total_tokens += next_tokens
        if total_tokens >= limit:
            break
    return batch


def select_distserve_prefill_instance(prefill_pools) -> Tuple[str, str]:
    candidates = (
        (instance.effective_request_load(), instance.instance_id, pool_name)
        for pool_name, pool in prefill_pools.items()
        for instance in pool.instances
    )
    _load, instance_id, pool_name = min(candidates)
    return pool_name, instance_id


def select_distserve_decode_instance(decode_pools) -> Tuple[str, str]:
    candidates = (
        (instance.effective_request_load(), instance.instance_id, pool_name)
        for pool_name, pool in decode_pools.items()
        for instance in pool.instances
    )
    _load, instance_id, pool_name = min(candidates)
    return pool_name, instance_id


def select_distserve_prefill_instance_token_jsq(
    prefill_pools, cursor: int = 0,
) -> Tuple[str, str, int]:
    """复刻 distserve.py 的 Prefill JSQ：按在途 prompt token 总数最小选实例，并列轮询。

    主脚本用 ``inflight_tokens``（已派发但 prefill 未返回的 prompt token 之和），
    这里用实例队列中未完成请求的 prompt_tokens 之和等价表示。
    """
    candidates = []
    for pool_name, pool in prefill_pools.items():
        for instance in pool.instances:
            inflight_tokens = sum(
                max(0, int(req.prompt_tokens)) for req in instance.queue
            ) + int(getattr(instance, "inflight_kv_tokens", 0))
            candidates.append((inflight_tokens, pool_name, instance.instance_id))
    best = min(item[0] for item in candidates)
    ties = [item for item in candidates if item[0] == best]
    # 与主脚本一致：先自增游标再取，len==1 时恒为 0
    cursor = (cursor + 1) % len(ties)
    return ties[cursor][1], ties[cursor][2], cursor


def select_distserve_decode_instance_gen_tps(
    decode_pools, now_ms: float, cursor: int = 0,
) -> Tuple[str, str, int]:
    """复刻 distserve.py 的 Decode 选择：gen_tps 升序，无数据视为 inf，再用 active 兜底。

    主脚本用 /metrics 的 3s 滑动窗口 gen_tps，并列时先比 active 再轮询；
    这里由 DecodeInstanceState.gen_tps_at 复刻同样的采样与窗口语义。
    """
    candidates = []
    for pool_name, pool in decode_pools.items():
        for instance in pool.instances:
            tps = instance.gen_tps_at(now_ms)
            score = float("inf") if tps is None else tps
            candidates.append(
                (score, instance.effective_request_load(), pool_name, instance.instance_id)
            )
    candidates.sort(key=lambda item: (item[0], item[1]))
    best_tps, best_active = candidates[0][0], candidates[0][1]
    ties = [item for item in candidates if item[0] == best_tps and item[1] == best_active]
    cursor = (cursor + 1) % len(ties)
    _, _, pool_name, instance_id = ties[cursor]
    return pool_name, instance_id, cursor
