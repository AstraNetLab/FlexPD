import os
import asyncio
import time
import sys
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from common.utils.forward import forward_request
from common.schemas.identifier import InferenceIdentifier
from common.utils.token_utils import estimate_input_len
from gateway.prefill.StoreService import Store
from gateway.prefill.SchedulerService import Scheduler
from gateway.prefill.CommService import (
    register_with_controller, deregister_with_controller,
    report_status, query_task_destination,
    get_decode_pools_from_controller, measure_latency_to_decode
)
from gateway.prefill.store.task import PrefillTask
from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.network_state import DecodePoolInfo
from gateway.prefill.dashboard import register_dashboard

_log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, _log_level, logging.INFO),
                    format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = app.state.config
    controller_url = f"http://{config.controller.host}:{config.controller.port}"

    # 1. 存储
    store = Store(max_tasks=config.task.get("store_max", 1000000))
    app.state.store = store

    # 2. 调度器
    scheduler = Scheduler(store, config.scheduler.default_algorithm)
    app.state.scheduler = scheduler

    # 3. 实例ID计数器
    app.state.instance_counter = 0
    app.state.instance_counter_lock = asyncio.Lock()

    # 4. 注册到控制器（循环直到成功）
    pool_type = config.pool.pool_type
    pool_info = {
        "ip": config.prefill.host,
        "port": config.prefill.port,
        "instance_count": 0,  # 稍后更新
        "flops": config.pool.flops,
        "mem_bw": config.pool.mem_bw,
        "model_name": config.pool.model_name,
        "region": config.pool.region,
        "pool_type": pool_type,
    }
    registered = False
    while not registered:
        try:
            pool_id = await register_with_controller(controller_url, pool_info)
            app.state.pool_id = pool_id
            registered = True
            logger.info(f"Registered with controller, pool_id={pool_id}")
        except Exception as e:
            logger.error(f"Registration failed: {e}, retrying in 5s...")
            await asyncio.sleep(5)

    # 5. 保活检查任务（检查实例心跳）
    heartbeat_timeout = config.heartbeat.heartbeat_timeout
    check_interval = config.heartbeat.check_interval

    async def instance_health_check():
        while True:
            await asyncio.sleep(check_interval)
            now = time.time()
            # 注意：必须先在锁内收集 to_remove，释放锁后再调用 remove_instance，
            # 否则 remove_instance 内部再次获取 self.lock 会死锁（asyncio.Lock 不可重入）
            async with store.lock:
                to_remove = [iid for iid, inst in store.instances.items() if
                             now - inst.last_heartbeat > heartbeat_timeout]
            for iid in to_remove:
                logger.info(f"Instance {iid} timed out, removing")
                await store.remove_instance(iid)

    app.state.health_task = asyncio.create_task(instance_health_check())

    # 6. 延迟表更新任务
    latency_update_interval = config.latency.update_interval
    latency_timeout = config.latency.request_timeout

    async def update_latency_table():
        while True:
            await asyncio.sleep(latency_update_interval)
            # 获取当前所有 decode 池
            decode_pools = await get_decode_pools_from_controller(controller_url)
            decode_map = {p["pool_id"]: p for p in decode_pools}
            current_ids = set(decode_map.keys())

            # 更新存储中的 decode 池列表
            async with store.lock:
                existing_ids = set(store.decode_pools.keys())
                # 新增
                for pid, info in decode_map.items():
                    if pid not in existing_ids:
                        pool = DecodePoolInfo(
                            decode_pool_id=pid,
                            ip=info["ip"],
                            port=info["port"],
                            latency=-1.0
                        )
                        store.decode_pools[pid] = pool
                # 删除
                for pid in existing_ids - current_ids:
                    del store.decode_pools[pid]

            # 测量延迟
            all_pools = list(store.decode_pools.values())
            tasks = []
            for pool in all_pools:
                tasks.append(measure_latency_to_decode(pool.ip, pool.port, latency_timeout))
            latencies = await asyncio.gather(*tasks)

            for pool, lat in zip(all_pools, latencies):
                pool.latency = lat

            logger.info(f"Latency table updated for {len(all_pools)} decode pools")

    app.state.latency_task = asyncio.create_task(update_latency_table())

    # 7. 状态上报任务（定时向控制器上报状态）
    report_interval = config.heartbeat.report_interval
    deregister_retry = config.heartbeat.deregister_retry
    fail_count = 0

    async def report_status_task():
        nonlocal fail_count
        while True:
            await asyncio.sleep(report_interval)
            # 收集状态
            instances = await store.get_alive_instances(heartbeat_timeout)
            if not instances:
                logger.debug("No alive instances, skipping metric")
                avg_compute = 0
                avg_nic = 0
                total_bw = 0
            else:
                avg_compute = sum(i.compute_load for i in instances) / len(instances)
                avg_nic = sum(i.nic_load for i in instances) / len(instances)
                total_bw = sum(i.nic_bandwidth for i in instances)

            # 构造延迟表: {decode_pool_id: latency}
            latency_map = {}
            for dp in store.decode_pools.values():
                latency_map[str(dp.decode_pool_id)] = dp.latency if dp.latency >= 0 else -1.0

            status_payload = {
                "pool_id": app.state.pool_id,
                "pool_type": pool_type,
                "ip": config.prefill.host,
                "port": config.prefill.port,
                "instance_count": len(instances),
                "compute_load": avg_compute,
                "nic_load": avg_nic,
                "nic_bandwidth": total_bw,
                "latency_map": latency_map,
            }
            ok = await report_status(controller_url, status_payload)
            if ok:
                fail_count = 0
            else:
                fail_count += 1
                logger.warning(f"Status report failed, fail_count={fail_count}")
                if fail_count >= deregister_retry:
                    logger.error("Too many failures, re-registering...")
                    # 重新注册
                    try:
                        new_pool_id = await register_with_controller(controller_url, pool_info)
                        app.state.pool_id = new_pool_id
                        fail_count = 0
                        logger.info(f"Re-registered with new pool_id={new_pool_id}")
                    except Exception as e:
                        logger.error(f"Re-registration failed: {e}")

    app.state.report_task = asyncio.create_task(report_status_task())

    yield

    # 终止时注销
    logger.info("Shutting down, deregistering...")
    await deregister_with_controller(controller_url, app.state.pool_id, config.prefill.host, config.prefill.port,
                                     pool_type)
    app.state.health_task.cancel()
    app.state.latency_task.cancel()
    app.state.report_task.cancel()
    logger.info("Prefill gateway stopped")


app = FastAPI(title="FlexPD Prefill Gateway", lifespan=lifespan)
register_dashboard(app)


# ---------- 辅助函数 ----------
async def generate_instance_id(app) -> int:
    async with app.state.instance_counter_lock:
        counter = app.state.instance_counter
        app.state.instance_counter += 1
        return counter


def modify_payload_for_prefill(payload: Dict[str, Any]) -> Dict[str, Any]:
    """强制设置 max_tokens=1，并确保流式关闭（因为我们需要等待完整响应）"""
    new_payload = payload.copy()
    new_payload["max_tokens"] = 1
    new_payload["stream"] = False  # 确保非流式，方便等待结束
    new_payload["kv_transfer_params"] = {
      "do_remote_decode": True,
      "do_remote_prefill": False,
      "remote_engine_id": None,
      "remote_block_ids": None,
      "remote_host": None,
      "remote_port": None
    }
    return new_payload


# ---------- 实例管理路由 ----------
@app.post("/v1/instance/register")
async def register_instance(request: Request):
    try:
        data = await request.json()
        required = ["ip", "port"]
        if not all(k in data for k in required):
            raise HTTPException(status_code=400, detail="Missing required fields")
        instance_id = await generate_instance_id(request.app)
        instance = InstanceInfo(
            instance_id=instance_id,
            ip=data["ip"],
            port=data["port"],
            last_heartbeat=time.time()
        )
        store: Store = request.app.state.store
        await store.add_instance(instance)
        logger.info(f"Registered instance {instance_id} at {instance.ip}:{instance.port}")
        return {"instance_id": instance_id}
    except Exception as e:
        logger.exception("Instance register error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/instance/deregister")
async def deregister_instance(request: Request):
    try:
        data = await request.json()
        instance_id = data.get("instance_id")
        ip = data.get("ip")
        port = data.get("port")
        if instance_id is None or not ip or not port:
            raise HTTPException(status_code=400, detail="Missing required fields")
        store: Store = request.app.state.store
        inst = await store.get_instance(instance_id)
        if not inst:
            raise HTTPException(status_code=404, detail="Instance not found")
        if inst.ip != ip or inst.port != port:
            raise HTTPException(status_code=403, detail="Instance info mismatch")
        await store.remove_instance(instance_id)
        logger.info(f"Deregistered instance {instance_id}")
        return {"status": "ok"}
    except Exception as e:
        logger.exception("Instance deregister error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/instance/status")
async def report_instance_status(request: Request):
    try:
        data = await request.json()
        instance_id = data.get("instance_id")
        ip = data.get("ip")
        port = data.get("port")
        compute_load = data.get("compute_load")
        nic_load = data.get("nic_load")
        nic_bandwidth = data.get("nic_bandwidth")
        if None in (instance_id, ip, port, compute_load, nic_load, nic_bandwidth):
            raise HTTPException(status_code=400, detail="Missing required fields")
        store: Store = request.app.state.store
        inst = await store.get_instance(instance_id)
        if not inst:
            raise HTTPException(status_code=404, detail="Instance not found")
        if inst.ip != ip or inst.port != port:
            raise HTTPException(status_code=403, detail="Instance info mismatch")
        inst.compute_load = compute_load
        inst.nic_load = nic_load
        inst.nic_bandwidth = nic_bandwidth
        inst.last_heartbeat = time.time()
        await store.update_instance(inst)
        return {"status": "ok"}
    except Exception as e:
        logger.exception("Instance status error")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/instance/status")
async def get_instances_status(request: Request):
    try:
        store: Store = request.app.state.store
        instances = await store.get_all_instances()
        result = [{
            "instance_id": i.instance_id,
            "ip": i.ip,
            "port": i.port,
            "compute_load": i.compute_load,
            "nic_load": i.nic_load,
            "nic_bandwidth": i.nic_bandwidth,
            "last_heartbeat": i.last_heartbeat,
        } for i in instances]
        return {"instances": result}
    except Exception as e:
        logger.exception("Instance status query error")
        raise HTTPException(status_code=500, detail=str(e))


# ---------- 核心转发 ----------
async def handle_request(raw_request: Request, endpoint_type: str):
    prefill_forwarded = False  # 预先初始化，避免早期异常时 except 引用未定义变量
    task = None
    task_id = None
    user_ip = None
    try:
        # 1. 读取请求体和头
        body_bytes = await raw_request.body()
        if not body_bytes:
            raise HTTPException(status_code=400, detail="Empty body")
        headers = dict(raw_request.headers)
        payload = json.loads(body_bytes.decode("utf-8"))

        # 2. 提取标识和用户IP（注意：dict(raw_request.headers) 的 key 为小写）
        identifier_hex = headers.get("x-identifier")
        user_ip = headers.get("x-user-ip")
        if not identifier_hex:
            # 若无标识，尝试从请求体构建（类似网关做法）
            # 这里简化，直接报错或使用默认，但我们按需求随机选decode池
            logger.warning("Missing Identifier header, will randomly select decode pool")
        if not user_ip:
            user_ip = raw_request.client.host if raw_request.client else "unknown"

        # 3. 尝试从请求头获取 decode 目标地址（由用户网关透传控制器调度结果）
        config = raw_request.app.state.config
        controller_url = f"http://{config.controller.host}:{config.controller.port}"
        target_decode = None
        task_id = None
        decode_ip_hdr = headers.get("x-decode-ip")
        decode_port_hdr = headers.get("x-decode-port")
        if decode_ip_hdr and decode_port_hdr:
            try:
                target_decode = (decode_ip_hdr, int(decode_port_hdr))
                task_id_hdr = headers.get("x-task-id")
                if task_id_hdr:
                    task_id = int(task_id_hdr)
                logger.info(f"Got decode target from header: {target_decode[0]}:{target_decode[1]}")
            except (ValueError, TypeError):
                logger.warning("Invalid decode port in header, falling back to controller query")

        # 如果请求头中没有 decode 地址，尝试从控制器查询
        if not target_decode and identifier_hex:
            dest = await query_task_destination(controller_url, identifier_hex, user_ip)
            if dest:
                # 返回 (prefill_ip, prefill_port, decode_ip, decode_port)
                task_id, _, _, decode_ip, decode_port = dest
                target_decode = (decode_ip, decode_port)

        # 如果查询失败或无标识，从延迟表随机选一个
        if not target_decode:
            store: Store = raw_request.app.state.store
            decode_pools = await store.get_all_decode_pools()
            # 过滤掉延迟为 -1 或不可达的
            alive = [dp for dp in decode_pools if dp.latency >= 0]
            if alive:
                import random
                chosen = random.choice(alive)
                target_decode = (chosen.ip, chosen.port)
                logger.info(f"Randomly selected decode pool {chosen.decode_pool_id} due to no task destination")
            else:
                raise HTTPException(status_code=503, detail="No available decode pool")

        # 4. 构建标识类（用于任务）
        if identifier_hex:
            try:
                ident = InferenceIdentifier.from_display_string(identifier_hex)
            except:
                ident = None
        else:
            ident = None

        # 5. 构建任务对象
        if not task_id:
            task_id = int(time.time() * 1000) % 1000000  # 简单生成
        task = PrefillTask(
            task_id=task_id,
            user_ip=user_ip,
            identifier_hex=identifier_hex or "",
            identifier=ident,
            decode_pool_ip=target_decode[0],
            decode_pool_port=target_decode[1],
            original_headers=headers,
            original_payload=payload
        )

        # 6. 调度：选择 prefill 实例
        scheduler: Scheduler = raw_request.app.state.scheduler
        instances = await (raw_request.app.state.store).get_alive_instances(config.heartbeat.heartbeat_timeout)
        if not instances:
            raise HTTPException(status_code=503, detail="No alive prefill instance")
        chosen_instance = await scheduler.schedule(task, instances)
        if not chosen_instance:
            raise HTTPException(status_code=503, detail="No suitable prefill instance")
        task.prefill_instance_ip = chosen_instance.ip
        task.prefill_instance_port = chosen_instance.port

        # 7. 存储任务
        store: Store = raw_request.app.state.store
        await store.add_task(task)

        # 8. 转发第一阶段：向 prefill 实例发送（max_tokens=1，非流式）
        prefill_url = f"http://{chosen_instance.ip}:{chosen_instance.port}/v1/{endpoint_type}"
        prefill_payload = modify_payload_for_prefill(payload)
        # 注意：我们强制非流式，但 forward_request 默认支持流式，我们设置 use_chunked=False
        prefill_headers = headers.copy()
        # 删除 content-length / content-type，避免与 forward_request 用 json= 序列化后的
        # 实际 body 长度不匹配，导致下游按错误长度读取而触发 JSON decode error
        prefill_headers.pop("content-length", None)
        prefill_headers.pop("content-type", None)
        # 剥离用户网关透传的地址头，发给 vLLM 的请求不需要这些
        prefill_headers.pop("x-decode-ip", None)
        prefill_headers.pop("x-decode-port", None)
        prefill_headers.pop("x-prefill-ip", None)
        prefill_headers.pop("x-prefill-port", None)
        prefill_headers.pop("x-task-id", None)
        prefill_headers["x-request-id"] = "nixl-"+str(task_id)
        prefill_headers["x-identifier"] = identifier_hex or ""
        prefill_headers["x-user-ip"] = user_ip

        # 发送 prefill 请求，等待完成
        prefill_response = None
        kv_params = None  # 预先初始化，避免 prefill_response 为空或解析失败时未定义
        prefill_forwarded = False  # 标记 prefill 转发是否成功
        async for chunk in forward_request(
                url=prefill_url,
                data=prefill_payload,
                use_chunked=False,  # 非流式，一次性返回
                extra_headers=prefill_headers
        ):
            prefill_response = chunk
            break  # 只有一块
        prefill_forwarded = True  # prefill 转发未抛异常，视为成功
        if prefill_response:
            try:
                response_data = json.loads(prefill_response.decode('utf-8'))
                kv_params = response_data.get('kv_transfer_params')
            except json.JSONDecodeError as e:
                logger.error(f"解析 prefill 响应 JSON 失败: {e}")
            if kv_params:
                logger.info("Got kv_transfer_params from prefill response")
            else:
                logger.warning("prefill 响应中未包含 kv_transfer_params，decode 阶段将无法接收 KV cache")
                logger.warning(f"prefill 响应内容: {prefill_response[:500]}")
        else:
            logger.warning("prefill 实例未返回响应")

        task.status = "prefill_done"

        # 9. 转发第二阶段：向 decode 池发送原始请求（流式取决于原始请求）
        decode_url = f"http://{target_decode[0]}:{target_decode[1]}/v1/{endpoint_type}"
        # 使用原始 payload 和原始 headers（保留原始 stream 设置）
        # 但需要将 max_tokens 恢复为原始值（如果有）
        # 我们直接使用原始 payload 和 headers
        decode_headers = prefill_headers.copy()
        decode_payload = payload.copy()
        if kv_params:
            decode_payload["kv_transfer_params"] = kv_params

        task.status = "decode_forwarded"
        return StreamingResponse(
            forward_request(
                url=decode_url,
                data=decode_payload,
                use_chunked=payload.get("stream", True),
                extra_headers=decode_headers
            ),
            media_type="application/json"
        )
    except HTTPException:
        # prefill 转发失败导致未向 decode 转发时，标记状态并告警
        if task is not None and not prefill_forwarded:
            task.status = "prefill_failed"
            logger.warning(
                f"Task {task_id}: prefill 转发失败，未向 decode 池转发 (user_ip={user_ip})"
            )
        raise
    except Exception as e:
        logger.exception("Handle request error")
        if task is not None and not prefill_forwarded:
            task.status = "prefill_failed"
            logger.warning(
                f"Task {task_id}: prefill 转发异常，未向 decode 池转发 (user_ip={user_ip}): {e}"
            )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/completions")
async def create_completion(raw_request: Request):
    return await handle_request(raw_request, "completions")


@app.post("/v1/chat/completions")
async def create_chat_completion(raw_request: Request):
    return await handle_request(raw_request, "chat/completions")


@app.get("/health")
async def health():
    return {"status": "ok"}
