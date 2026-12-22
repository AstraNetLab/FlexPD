"""Prefill 池内 SLO 均衡：TTFT 预测 + least-load。

流程：
1. 对每个实例预测新请求的完成时刻（``estimate_completion_ms``）；
2. 按 TTFT deadline 分成「预测达标」和「预测超时」两组；
3. 达标实例占多数时，在达标组内选 ``prompt_throughput`` 最小者（least-load）；
   否则说明池已整体过载，预测筛会误伤最闲实例，直接退回 least-load。

``select`` 只保留一次 TTFT 预测和一次分流，没有加权、没有全队列推演；
``select_v2`` 则用 ``candidate_evaluation`` 做整条队列的违约风险推演。
"""
from __future__ import annotations

from typing import List, Tuple


def select(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
           rr_index: int, priority: int = 1) -> Tuple[object, int]:
    """priority: 0=tight, 1=medium, 2=loose（混合 SLO 时按类分流）。

    - tight：在预测完成的实例里选最早完成的（抢最快路径）；
    - loose：在仍能达标的实例里选预计最慢的，把快路径留给 tight；
    - medium / 无分档：沿用「达标筛 + least-load」。
    """
    deadline_ms = arrival_ms + slo_ttft_ms
    predicted = [
        (inst, inst.estimate_completion_ms(arrival_ms, prompt_tokens))
        for inst in instances
    ]
    safe = [pair for pair in predicted if pair[1] <= deadline_ms]
    if priority == 0:
        target = min(safe or predicted, key=lambda pair: (pair[1], pair[0].instance_id))[0]
        return target, rr_index
    if priority == 2 and safe:
        target = max(safe, key=lambda pair: (pair[1], pair[0].instance_id))[0]
        return target, rr_index
    if len(safe) * 2 >= len(predicted):
        # 多数实例预测达标：用预测筛掉高风险实例，其余保持 least-load 原规则
        target = min(safe, key=lambda pair: (pair[0].prompt_throughput, pair[0].instance_id))[0]
    else:
        # 过半实例预测超时：池已过载，预测筛会误伤最闲实例，直接退回 least-load
        target = min(predicted, key=lambda pair: (pair[0].prompt_throughput, pair[0].instance_id))[0]
    return target, rr_index


def select_v2(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
              rr_index: int, priority: int = 1) -> Tuple[object, int]:
    """SLO 感知增强版：用整条队列的违约风险做决策，而不是只看新请求。

    与 ``select`` 的三个区别：
    1. 用 ``candidate_evaluation`` 同时评估「新请求是否达标」和「会不会把队列里
       已有请求挤超时」，安全集定义为整条队列 0 违约；
    2. 全池过载时按「违约数最少 → 最小余量最大（即迟到最少）」选择，而不是退回
       纯 least-load（least-load 可能把请求丢给预测完成更晚的实例）；
    3. loose 档增加安全缓冲：只有在余量 ≥ 20% TTFT 预算的实例里才去「占慢的」，
       避免为了给 tight 让路而把自己放到刚过线的实例上。
    """
    evaluations = [
        (inst, inst.candidate_evaluation(arrival_ms, prompt_tokens, slo_ttft_ms))
        for inst in instances
    ]
    safe = [(inst, ev) for inst, ev in evaluations if ev["violation_count"] == 0]

    if safe:
        if priority == 0:
            # tight：选整条队列最小余量最大的实例，既抢快路径又保护已有请求
            target = max(
                safe,
                key=lambda pair: (pair[1]["min_margin"], -pair[0].prompt_throughput,
                                  pair[0].instance_id),
            )[0]
            return target, rr_index
        if priority == 2:
            buffer_ms = 0.2 * float(slo_ttft_ms)
            roomy = [pair for pair in safe if pair[1]["min_margin"] >= buffer_ms]
            pool = roomy or safe
            # loose：在仍有余量的实例里选余量最小的（预计最慢），把快路径留给 tight
            target = min(
                pool,
                key=lambda pair: (pair[1]["min_margin"], pair[0].prompt_throughput,
                                  pair[0].instance_id),
            )[0]
            return target, rr_index
        # medium / 无分档：安全集内 least-load，平局取余量更大者
        target = min(
            safe,
            key=lambda pair: (pair[0].prompt_throughput, -pair[1]["min_margin"],
                              pair[0].instance_id),
        )[0]
        return target, rr_index

    # 全池过载：先比违约数，再比最小余量（等价于选迟到最少的实例）
    target = min(
        evaluations,
        key=lambda pair: (pair[1]["violation_count"], -pair[1]["min_margin"],
                          pair[0].prompt_throughput, pair[0].instance_id),
    )[0]
    return target, rr_index


def select_v3(instances: List, arrival_ms: float, prompt_tokens: int, slo_ttft_ms: float,
              rr_index: int, priority: int = 1) -> Tuple[object, int]:
    """历史版口径（simulator_v3 / 主系统）：预测达标 + **落后 token 数**最少。

    与 ``select`` 的唯一差别是安全集内的排序键：
    ``select`` 用 ``prompt_throughput``（最近一批的 tokens/s，是吞吐代理），
    ``select_v3`` 用"塞完本请求后队列里剩余 token 总数"（真正的积压量）。

    二者的差别在低负载时很明显：忙但快的实例吞吐高、积压小，
    吞吐代理会把它判成"最忙"从而绕开；积压量则能正确选中它。
    """
    deadline_ms = arrival_ms + slo_ttft_ms
    evaluated = []
    for inst in instances:
        finish = inst.estimate_completion_ms(arrival_ms, prompt_tokens)
        backlog = sum(int(getattr(r, "remaining_tokens", 0)) for r in inst.queue) + int(prompt_tokens)
        evaluated.append((inst, finish, backlog))
    safe = [x for x in evaluated if x[1] <= deadline_ms]

    if priority == 0:
        target = min(safe or evaluated, key=lambda x: (x[1], x[0].instance_id))[0]
        return target, rr_index
    if priority == 2 and safe:
        target = max(safe, key=lambda x: (x[1], x[0].instance_id))[0]
        return target, rr_index
    # medium / 无分档：多数实例预测达标就在达标集里挑积压最少的，否则全池挑
    pool = safe if len(safe) * 2 >= len(evaluated) else evaluated
    target = min(pool, key=lambda x: (x[2], x[0].instance_id))[0]
    return target, rr_index
