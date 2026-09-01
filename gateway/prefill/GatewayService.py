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
from common.utils.nic_sensor import NicSensor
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
    # advertise_host: 注册给控制器的对外可达 IP（yaml 里 pool.advertise_host）
    # - 若未配置，则 fallback 为监听地址 config.prefill.host（0.0.0.0 仅本机测试）
    # - 分布式跨机部署时必须配置 advertise_host 为本机真实 IP（如 172.18.0.166）
    register_ip = getattr(getattr(config, "pool", None), "advertise_host", None) or config.prefill.host

    pool_info = {
        "ip": register_ip,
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

            logger.debug(f"Latency table updated for {len(all_pools)} decode pools")

    app.state.latency_task = asyncio.create_task(update_latency_table())

    # 7. 网关侧 NIC 指标感知（与 RTT 感知同级，替代原实例上报聚合）
    net_cfg = getattr(config, "network", None)
    nic_sample_interval = net_cfg.get("sample_interval", 0.05) if net_cfg else 0.05
    # 用 advertise_host 选择网卡（对外可达 IP 对应本机真实网卡）
    nic_sensor = NicSensor(
        bind_ip=register_ip,
        sample_interval=nic_sample_interval,
    )
    nic_sensor.start()
    app.state.nic_sensor = nic_sensor

    # prefill compute_load 归一化参考值：输入吞吐量参考值 × 实例数
    vllm_cfg = getattr(config, "vllm", None)
    quiescent_throughput = vllm_cfg.get("quiescent_throughput", 10000) if vllm_cfg else 10000

    # 8. 状态上报任务（定时向控制器上报状态）
    report_interval = config.heartbeat.report_interval
    deregister_retry = config.heartbeat.deregister_retry
    fail_count = 0

    async def report_status_task():
        nonlocal fail_count
        while True:
            await asyncio.sleep(report_interval)
            # 收集存活实例
            instances = await store.get_alive_instances(heartbeat_timeout)
            if not instances:
                logger.debug("No alive instances, skipping metric")
                compute_load = 0.0
            else:
                # prefill: 求和所有实例输入吞吐量后除以参考值(参考值 × 实例数)
                total_prompt_tps = sum(i.prompt_tps for i in instances)
                ref = quiescent_throughput * len(instances)
                compute_load = min(total_prompt_tps / ref, 1.0) if ref > 0 else 0.0

            # NIC 指标由网关侧直接感知
            nic_load, nic_bandwidth = nic_sensor.get()

            # 构造延迟表: {decode_pool_id: latency}
            latency_map = {}
            for dp in store.decode_pools.values():
                latency_map[str(dp.decode_pool_id)] = dp.latency if dp.latency >= 0 else -1.0

            status_payload = {
                "pool_id": app.state.pool_id,
                "pool_type": pool_type,
                "ip": register_ip,
                "port": config.prefill.port,
                "instance_count": len(instances),
                "compute_load": compute_load,
                "nic_load": nic_load,
                "nic_bandwidth": nic_bandwidth,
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
    await deregister_with_controller(controller_url, app.state.pool_id, register_ip, config.prefill.port,
                                     pool_type)
    app.state.health_task.cancel()
    app.state.latency_task.cancel()
    app.state.report_task.cancel()
    nic_sensor.stop()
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
        prompt_tps = data.get("prompt_tps")
        gen_tps = data.get("gen_tps")
        kv_cache_usage = data.get("kv_cache_usage")
        running_reqs = data.get("running_reqs")
        waiting_reqs = data.get("waiting_reqs")
        if None in (instance_id, ip, port, prompt_tps, gen_tps, kv_cache_usage, running_reqs, waiting_reqs):
            raise HTTPException(status_code=400, detail="Missing required fields")
        store: Store = request.app.state.store
        inst = await store.get_instance(instance_id)
        if not inst:
            raise HTTPException(status_code=404, detail="Instance not found")
        if inst.ip != ip or inst.port != port:
            raise HTTPException(status_code=403, detail="Instance info mismatch")
        inst.prompt_tps = prompt_tps
        inst.gen_tps = gen_tps
        inst.kv_cache_usage = kv_cache_usage
        inst.running_reqs = running_reqs
        inst.waiting_reqs = waiting_reqs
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
            "prompt_tps": i.prompt_tps,
            "gen_tps": i.gen_tps,
            "kv_cache_usage": i.kv_cache_usage,
            "running_reqs": i.running_reqs,
            "waiting_reqs": i.waiting_reqs,
            "last_heartbeat": i.last_heartbeat,
        } for i in instances]
        return {"instances": result}
    except Exception as e:
        logger.exception("Instance status query error")
        raise HTTPException(status_code=500, detail=str(e))


# ---------- 核心转发 ----------
async def handle_request(raw_request: Request, endpoint_type: str):
    # ===== 阶段计时变量 =====
    t0 = time.perf_counter()
    t_parse_headers = None
    t_get_decode = None
    t_schedule = None
    t_prefill_send = None
    t_prefill_response = None
    t_parse_response = None
    t_return = None
    task_id = None
    user_ip = None
    prefill_forwarded = False
    task = None
    target_decode = None

    try:
        # 1. 读取请求体和头
        body_bytes = await raw_request.body()
        if not body_bytes:
            raise HTTPException(status_code=400, detail="Empty body")
        headers = dict(raw_request.headers)
        payload = json.loads(body_bytes.decode("utf-8"))
        t_parse_headers = time.perf_counter()

        # 2. 提取标识和用户IP
        identifier_hex = headers.get("x-identifier")
        user_ip = headers.get("x-user-ip")
        if not identifier_hex:
            logger.warning("Missing Identifier header, will randomly select decode pool")
        if not user_ip:
            user_ip = raw_request.client.host if raw_request.client else "unknown"

        # 3. 获取 decode 目标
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
                logger.debug(f"Got decode target from header: {target_decode[0]}:{target_decode[1]}")
            except (ValueError, TypeError):
                logger.warning("Invalid decode port in header, falling back to controller query")

        if not target_decode and identifier_hex:
            dest = await query_task_destination(controller_url, identifier_hex, user_ip)
            if dest:
                task_id, _, _, decode_ip, decode_port = dest
                target_decode = (decode_ip, decode_port)

        if not target_decode:
            store: Store = raw_request.app.state.store
            decode_pools = await store.get_all_decode_pools()
            alive = [dp for dp in decode_pools if dp.latency >= 0]
            if alive:
                import random
                chosen = random.choice(alive)
                target_decode = (chosen.ip, chosen.port)
                logger.info(f"Randomly selected decode pool {chosen.decode_pool_id} due to no task destination")
            else:
                raise HTTPException(status_code=503, detail="No available decode pool")
        t_get_decode = time.perf_counter()

        # 4. 构建标识
        if identifier_hex:
            try:
                ident = InferenceIdentifier.from_display_string(identifier_hex)
            except:
                ident = None
        else:
            ident = None

        if not task_id:
            task_id = int(time.time() * 1000) % 1000000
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

        # 5. 调度 prefill 实例
        scheduler: Scheduler = raw_request.app.state.scheduler
        instances = await (raw_request.app.state.store).get_alive_instances(config.heartbeat.heartbeat_timeout)
        if not instances:
            raise HTTPException(status_code=503, detail="No alive prefill instance")
        chosen_instance = await scheduler.schedule(task, instances)
        if not chosen_instance:
            raise HTTPException(status_code=503, detail="No suitable prefill instance")
        task.prefill_instance_ip = chosen_instance.ip
        task.prefill_instance_port = chosen_instance.port
        store: Store = raw_request.app.state.store
        await store.add_task(task)
        t_schedule = time.perf_counter()

        # 6. 转发到 prefill
        prefill_url = f"http://{chosen_instance.ip}:{chosen_instance.port}/v1/{endpoint_type}"
        prefill_payload = modify_payload_for_prefill(payload)
        prefill_headers = headers.copy()
        prefill_headers.pop("content-length", None)
        prefill_headers.pop("content-type", None)
        prefill_headers.pop("x-decode-ip", None)
        prefill_headers.pop("x-decode-port", None)
        prefill_headers.pop("x-prefill-ip", None)
        prefill_headers.pop("x-prefill-port", None)
        prefill_headers.pop("x-task-id", None)
        prefill_headers["x-request-id"] = "nixl-"+str(task_id)
        prefill_headers["x-identifier"] = identifier_hex or ""
        prefill_headers["x-user-ip"] = user_ip

        t_prefill_send = time.perf_counter()
        prefill_response = None
        kv_params = None
        async for chunk in forward_request(
                url=prefill_url,
                data=prefill_payload,
                use_chunked=False,
                extra_headers=prefill_headers
        ):
            prefill_response = chunk
            break
        prefill_forwarded = True
        t_prefill_response = time.perf_counter()

        if prefill_response:
            try:
                response_data = json.loads(prefill_response.decode('utf-8'))
                kv_params = response_data.get('kv_transfer_params')
            except json.JSONDecodeError as e:
                logger.error(f"解析 prefill 响应 JSON 失败: {e}")
            if kv_params:
                logger.debug("Got kv_transfer_params from prefill response")
            else:
                logger.warning("prefill 响应中未包含 kv_transfer_params，decode 阶段将无法接收 KV cache")
                logger.warning(f"prefill 响应内容: {prefill_response[:500]}")
        else:
            logger.warning("prefill 实例未返回响应")

        task.status = "prefill_done"
        t_parse_response = time.perf_counter()

        # 7. 转发到 decode
        decode_url = f"http://{target_decode[0]}:{target_decode[1]}/v1/{endpoint_type}"
        decode_headers = prefill_headers.copy()
        decode_payload = payload.copy()
        if kv_params:
            decode_payload["kv_transfer_params"] = kv_params

        task.status = "decode_forwarded"
        t_return = time.perf_counter()

        # ===== 打印阶段耗时 =====
        total_ms = (t_return - t0) * 1000
        parse_headers_ms = (t_parse_headers - t0) * 1000
        get_decode_ms = (t_get_decode - t_parse_headers) * 1000
        schedule_ms = (t_schedule - t_get_decode) * 1000
        prefill_send_ms = (t_prefill_response - t_prefill_send) * 1000
        parse_response_ms = (t_parse_response - t_prefill_response) * 1000
        # 这里 t_return 在返回前记录，还包括了构造 decode 请求的时间（很小）
        # 但 prefill 响应解析之后到返回前的部分已包含在 parse_response_ms 中，
        # 另外我们可以在最后再加一个总时间。

        logger.info(
            f"Task {task_id} (user={user_ip}) stage timings (ms): "
            f"total={total_ms:.2f} | "
            f"parse_headers={parse_headers_ms:.2f} | "
            f"get_decode={get_decode_ms:.2f} | "
            f"schedule_prefill={schedule_ms:.2f} | "
            f"prefill_request={prefill_send_ms:.2f} | "
            f"parse_prefill_response={parse_response_ms:.2f} | "
            f"decode_url={target_decode[0]}:{target_decode[1]}"
        )

        return StreamingResponse(
            forward_request(
                url=decode_url,
                data=decode_payload,
                use_chunked=payload.get("stream", True),
                extra_headers=decode_headers
            ),
            media_type="application/json"
        )

    except HTTPException as e:
        # 如果 prefill 转发失败，记录状态
        if task is not None and not prefill_forwarded:
            task.status = "prefill_failed"
            logger.warning(f"Task {task_id}: prefill 转发失败，未向 decode 池转发 (user_ip={user_ip})")
        # 也打印一下当前已记录的阶段耗时（如有）
        if t_return is None:  # 还未返回，记录当前时间
            t_return = time.perf_counter()
        if t0 is not None:
            total_ms = (t_return - t0) * 1000
            logger.info(f"Task {task_id} (user={user_ip}) failed at stage, total elapsed: {total_ms:.2f}ms")
        raise
    except Exception as e:
        logger.exception("Handle request error")
        if task is not None and not prefill_forwarded:
            task.status = "prefill_failed"
            logger.warning(f"Task {task_id}: prefill 转发异常，未向 decode 池转发 (user_ip={user_ip}): {e}")
        if t_return is None:
            t_return = time.perf_counter()
        if t0 is not None:
            total_ms = (t_return - t0) * 1000
            logger.info(f"Task {task_id} (user={user_ip}) exception, total elapsed: {total_ms:.2f}ms")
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
