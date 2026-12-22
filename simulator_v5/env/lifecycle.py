"""请求生命周期：请求记录结构与完成时 SLO 判定。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class RequestRecord:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    response_tokens: int
    prefill_pool: str
    decode_pool: str
    prefill_instance: str
    decode_instance: str
    prefill_done_ms: float
    kv_done_ms: float
    decode_done_ms: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    ttft_met: bool
    tpot_met: bool
    e2e_met: bool
    all_slo_met: bool


def build_request_records(env) -> List[RequestRecord]:
    """把仿真结束时的 prefill/decode 完成对象整理成逐请求记录。"""
    records: List[RequestRecord] = []
    for request_id, (arrival_ms, prompt_tokens, response_tokens) in env.request_by_id.items():
        p_name, d_name = env.selected_pairs[request_id]
        pc = env.prefill_completions[request_id]
        dc = env.decode_completions[request_id]
        kv_done = dc.start_ms
        e2e = dc.complete_ms - arrival_ms
        # 客户端视角 TTFT：prefill 计算 + KV 传输 + decode 首个 token
        client_ttft = float(getattr(dc, "first_token_ms", 0.0) or 0.0) - arrival_ms
        if client_ttft <= 0.0:
            client_ttft = float(pc.ttft_ms)
        # 逐请求 SLO（per_request_slo="tier" 时为分档值；缺省回落到全局 SLO）
        slo_ttft, slo_tpot, slo_e2e = env.request_slo.get(
            request_id,
            (env.args.slo_ttft_ms, env.args.slo_tpot_ms, env.args.slo_e2e_ms),
        )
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
            ttft_ms=client_ttft,
            tpot_ms=dc.tpot_ms,
            e2e_ms=e2e,
            ttft_met=client_ttft <= slo_ttft,
            tpot_met=dc.tpot_ms <= slo_tpot,
            e2e_met=e2e <= slo_e2e,
            all_slo_met=(
                client_ttft <= slo_ttft
                and dc.tpot_ms <= slo_tpot
                and e2e <= slo_e2e
            ),
        ))
    return records
