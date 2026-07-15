import sys
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from scheduler.gateway.prefill.async_base import AsyncBaseScheduler
from store.gateway.manager import GatewayStoreManager

from proxy.sync import RequestBatcher
from proxy.forward import forward_request_trace as forward_request

from core.schemas.request import BaseRequest


request_batcher = RequestBatcher()
LOG_SEPARATOR = "+" * 80
LOG_ITEM_SEPARATOR = "-" * 80


def _log_prefill_instance_status(storage: GatewayStoreManager, selected_instance: str) -> None:
    candidates = storage.active_prefill_objs
    instances = storage.instance_table
    if not candidates:
        print(
            "\n" + "\n".join([
                LOG_SEPARATOR,
                "[Prefill调度] 候选实例负载",
                LOG_SEPARATOR,
                "无可用实例",
                LOG_SEPARATOR,
                "[Prefill调度] 已选择实例: ",
                LOG_SEPARATOR,
            ]) + "\n"
        )
        return

    lines = [
        LOG_SEPARATOR,
        "[Prefill调度] 候选实例负载",
        LOG_SEPARATOR,
    ]
    for index, instance_ip in enumerate(candidates, start=1):
        instance = instances.get(instance_ip)
        prompt_throughput = instance.prompt_throughput if instance else 0.0
        gpu_util_percent = instance.gpu_util_percent if instance else 0.0
        gpu_memory_util_percent = instance.gpu_memory_util_percent if instance else 0.0
        lines.extend([
            f"实例 {index}: {instance_ip}",
            f"GPU利用率: {gpu_util_percent:.2f}%",
            f"GPU显存带宽利用率: {gpu_memory_util_percent:.2f}%",
            f"Prompt吞吐量: {prompt_throughput:.2f} tokens/s",
        ])
        if index != len(candidates):
            lines.append(LOG_ITEM_SEPARATOR)
    lines.extend([
        LOG_SEPARATOR,
        f"[Prefill调度] 已选择实例: {selected_instance}",
        LOG_SEPARATOR,
    ])
    print("\n" + "\n".join(lines) + "\n")


async def handle_completion_request(raw_request: Request, request: BaseRequest, endpoint_type: str):
    try:
        # 提取发送者IP（用户/全局调度器 的IP）
        # sender_ip = raw_request.client.host if raw_request.client else "unknown"
        # sender_port = raw_request.client.port if raw_request.client else "unknown"
        # 转请求格式
        # request_json = await raw_request.json()
        # request = BaseRequest.recover_request(request_json, endpoint_type)

        max_tokens = request.Prompt.max_tokens  # 暂存原需求，因为prefill的max token须为1
        if request.Service.Enable_PD_Disaggregation:
            # 如果启用PD分离,prefill应设置max token为1
            request.Prompt.max_tokens = 1

        storage = GatewayStoreManager()
        if storage.USE_SYN:
            # 使用批处理方式
            batch_result = await request_batcher.add_request(request)
            if batch_result.get("error"):
                raise HTTPException(status_code=500, detail=batch_result["error"])
            if not batch_result.get("success", True):
                raise HTTPException(status_code=500, detail="Batch processing failed")
            # 返回流式响应
            prefill_generator = batch_result["generator"]
            request.Task.prefill_instance = batch_result["instance"]
        else:
            scheduler = AsyncBaseScheduler()
            prefill_instance = scheduler.schedule(request, "prefill")
            _log_prefill_instance_status(storage, prefill_instance)
            request_payload = BaseRequest.to_vllm_payload(request)
            request.Task.prefill_instance = prefill_instance
            try:
                prefill_generator = forward_request(
                    f"http://{prefill_instance}/v1/{endpoint_type}", request_payload)
            except HTTPException as http_exc:
                raise http_exc

        if request.Service.Enable_PD_Disaggregation:
            # 如果启用PD分离, 不需要prefill响应，可以空跑消耗
            async for _ in prefill_generator:
                continue
            request.Prompt.max_tokens = max_tokens
            scheduler = AsyncBaseScheduler()
            decode_proxy = scheduler.schedule(request, "decode")
            request_payload = BaseRequest.to_decode_payload(request)
            try:
                decode_generator = forward_request(
                    f"http://{decode_proxy}/v1/{endpoint_type}",
                    request_payload,
                    arrival_time=request.Service.arrival_time,
                    slo_sec=request.Service.SLO_TTFT / 1000.0,
                    request_id=request.Request_ID,
                    stats_callback=request_batcher.monitor_engine.handle_ttft_stats   # 关键：接入调度器
                )
            except HTTPException as http_exc:
                raise http_exc
            # 启用PD分离，返回Decode响应
            response = StreamingResponse(decode_generator)
            return response
        else:
            # 不启用PD分离，返回Prefill响应
            response = StreamingResponse(prefill_generator)
            return response
    except Exception:
        exc_info = sys.exc_info()
        print("Error occurred in handle_completion_request")
        print(exc_info)


async def create_completion(raw_request: Request):
    """处理 /v1/completions 端点"""
    endpoint_type = "completions"
    request_json = await raw_request.json()
    request = BaseRequest.recover_request(request_json, endpoint_type)

    return await handle_completion_request(raw_request, request, endpoint_type)


async def create_chat_completion(raw_request: Request):
    """处理 /v1/chat/completions 端点"""
    endpoint_type = "chat/completions"
    request_json = await raw_request.json()
    request = BaseRequest.recover_request(request_json, endpoint_type)

    return await handle_completion_request(raw_request, request, endpoint_type)
