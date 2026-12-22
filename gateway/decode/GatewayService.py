import os
import asyncio
import time
import sys
import json
import logging
import socket
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from common.utils.forward import forward_request
from common.schemas.identifier import InferenceIdentifier
from common.utils.nic_sensor import NicSensor
from common.utils.pcie_sensor import PcieSensor
from common.scheduling import algo_helpers as H
from gateway.decode.StoreService import Store
from gateway.decode.SchedulerService import Scheduler
from gateway.decode.CommService import (
    register_with_controller, deregister_with_controller,
    report_status
)
from gateway.decode.store.task import DecodeTask
from gateway.decode.store.instance_state import InstanceInfo
from gateway.decode.dashboard import register_dashboard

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

    # 2. 调度器（注入 profile / slo 配置，供 slo_aware 等算法消费；未配置则传空 dict）
    algo_cfg = {}
    if hasattr(config, "profile"):
        algo_cfg["profile"] = config.profile
    if hasattr(config, "slo"):
        algo_cfg["slo"] = config.slo
    scheduler = Scheduler(store, config.scheduler.default_algorithm, algo_cfg)
    app.state.scheduler = scheduler

    # 3. 实例ID计数器
    app.state.instance_counter = 0
    app.state.instance_counter_lock = asyncio.Lock()

    # 4. 注册到控制器（循环直到成功）
    pool_type = config.pool.pool_type
    # advertise_host: 注册给控制器的对外可达 IP（yaml 里 pool.advertise_host）
    # - 若未配置，则 fallback 为监听地址 config.decode.host（0.0.0.0 仅本机测试）
    # - 分布式跨机部署时必须配置 advertise_host 为本机真实 IP（如 172.18.0.167）
    register_ip = getattr(getattr(config, "pool", None), "advertise_host", None) or config.decode.host

    # 4.1 网关侧 NIC 指标感知（需在注册前启动，以便上报网卡最大带宽）
    net_cfg = getattr(config, "network", None)
    nic_sample_interval = net_cfg.get("sample_interval", 0.05) if net_cfg else 0.05
    nic_sensor = NicSensor(
        bind_ip=register_ip,
        interface=net_cfg.get("interface") if net_cfg else None,
        sample_interval=nic_sample_interval,
        max_bandwidth_hint=(net_cfg.get("max_bandwidth_mbps") if net_cfg else None),
    )
    nic_sensor.start()
    app.state.nic_sensor = nic_sensor

    # 4.2 静态能力参数（固定值/启动实测一次，只在注册时上报给控制器）
    #   · max_nic_bandwidth  网卡标称速率（Mbps），用于 P-D 池对最大带宽
    #   · max_decode_req_num decode 池并发能力基准（个），保留配置手填
    #   · pcie_*             PCIe 链路能力（由 utils/measure_capability.py 实测后填入）
    max_nic_bandwidth = nic_sensor.max_bandwidth
    if net_cfg and net_cfg.get("max_bandwidth_mbps"):
        max_nic_bandwidth = float(net_cfg.get("max_bandwidth_mbps"))
    cap_cfg = getattr(config, "capability", None)
    max_decode_req_num = int(
        cap_cfg.get("max_decode_req_num", config.vllm.get("max_decode_req_num", 128))
        if cap_cfg else config.vllm.get("max_decode_req_num", 128)
    )
    pcie_tx_mbps = float(cap_cfg.get("pcie_tx_mbps", 0.0)) if cap_cfg else 0.0
    pcie_rx_mbps = float(cap_cfg.get("pcie_rx_mbps", 0.0)) if cap_cfg else 0.0

    # 4.1b 网关侧 PCIe 指标感知（同机 P-D 的 KV 传输带宽，NVML 实时采集）
    pcie_gpu_index = int(getattr(config.pool, "gpu_index", 0) or 0)
    pcie_sensor = PcieSensor(
        gpu_index=pcie_gpu_index,
        sample_interval=nic_sample_interval,
        max_bandwidth_hint=max(pcie_tx_mbps, pcie_rx_mbps) if (pcie_tx_mbps or pcie_rx_mbps) else None,
    )
    pcie_sensor.start()
    app.state.pcie_sensor = pcie_sensor

    pool_info = {
        "ip": register_ip,
        "port": config.decode.port,
        "instance_count": 0,
        "flops": config.pool.flops,
        "mem_bw": config.pool.mem_bw,
        "model_name": config.pool.model_name,
        "region": config.pool.region,
        "pool_type": pool_type,
        # 机器标识：优先用配置 hostname，否则用本机 hostname，用于同机 P-D 判定
        "machine_id": getattr(config.pool, "hostname", None) or socket.gethostname(),
        # ---- 静态能力（不变，仅注册时上报一次） ----
        "max_nic_bandwidth": max_nic_bandwidth,
        "max_decode_req_num": max_decode_req_num,
        "pcie_tx_mbps": pcie_tx_mbps,
        "pcie_rx_mbps": pcie_rx_mbps,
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

    # 5. 保活检查任务
    heartbeat_timeout = config.heartbeat.heartbeat_timeout
    check_interval = config.heartbeat.check_interval

    async def instance_health_check():
        while True:
            await asyncio.sleep(check_interval)
            now = time.time()
            # 注意：必须先在锁内收集 to_remove，释放锁后再调用 remove_instance，
            # 否则 remove_instance 内部再次获取 self.lock 会死锁（asyncio.Lock 不可重入）
            async with store.lock:
                to_remove = [iid for iid, inst in store.instances.items() if now - inst.last_heartbeat > heartbeat_timeout]
            for iid in to_remove:
                logger.info(f"Instance {iid} timed out, removing")
                await store.remove_instance(iid)

    app.state.health_task = asyncio.create_task(instance_health_check())

    # 6. decode compute_load 归一化参考值：池并发能力基准（个）× 实例数
    max_decode_req_num = int(max_decode_req_num)

    # 7. 状态上报任务
    report_interval = config.heartbeat.report_interval
    deregister_retry = config.heartbeat.deregister_retry
    fail_count = 0

    async def report_status_task():
        nonlocal fail_count
        while True:
            await asyncio.sleep(report_interval)
            instances = await store.get_alive_instances(heartbeat_timeout)
            if not instances:
                logger.debug("No alive instances, skipping metric")
                compute_load = 0.0
            else:
                # decode: 求每个实例(running+waiting)之和后除以参考值(参考值 × 实例数)
                total_reqs = sum((i.running_reqs + i.waiting_reqs) for i in instances)
                ref = max_decode_req_num * len(instances)
                # 不截断到 1.0：保留过载信息（可 >1），各调度器按需截断
                raw = total_reqs / ref if ref > 0 else 0.0
                compute_load = min(max(raw, 0.0), 10.0)

            # NIC 指标由网关侧直接感知
            nic_load, nic_bandwidth = nic_sensor.get()

            # PCIe 指标（同机 KV 传输带宽）
            pcie_available_mbps, pcie_rtt_ms, _ = pcie_sensor.get()

            # GPU 实时指标：对存活实例取平均（实例 → 网关聚合 → 控制器）
            gpu_util = sum(i.gpu_util for i in instances) / len(instances) if instances else 0.0
            gpu_mem_usage = sum(i.gpu_mem_usage for i in instances) / len(instances) if instances else 0.0

            status_payload = {
                "pool_id": app.state.pool_id,
                "pool_type": pool_type,
                "ip": register_ip,
                "port": config.decode.port,
                "instance_count": len(instances),
                "compute_load": compute_load,
                "nic_load": nic_load,
                "nic_bandwidth": nic_bandwidth,
                "gpu_util": gpu_util,
                "gpu_mem_usage": gpu_mem_usage,
                "pcie_available_mbps": pcie_available_mbps,
                "pcie_rtt_ms": pcie_rtt_ms,
                # decode 池不需要 latency_map
            }
            ok = await report_status(controller_url, status_payload)
            if ok:
                fail_count = 0
            else:
                fail_count += 1
                logger.warning(f"Status report failed, fail_count={fail_count}")
                if fail_count >= deregister_retry:
                    logger.error("Too many failures, re-registering...")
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
    await deregister_with_controller(controller_url, app.state.pool_id, register_ip, config.decode.port, pool_type)
    app.state.health_task.cancel()
    app.state.report_task.cancel()
    nic_sensor.stop()
    pcie_sensor.stop()
    logger.info("Decode gateway stopped")

app = FastAPI(title="FlexPD Decode Gateway", lifespan=lifespan)
register_dashboard(app)


# ---------- 调度器热切换路由 ----------
@app.get("/scheduler/status")
async def scheduler_status(request: Request):
    """查询当前调度器与可用调度器列表。"""
    return request.app.state.scheduler.status()


@app.post("/scheduler/switch")
async def scheduler_switch(request: Request):
    """热切换实例级调度器，失败时保留原调度器不中断服务。

    请求体: {"algorithm": "slo_aware_decode"}  或  {"name": "lowest_generation_throughput"}
    """
    try:
        data = await request.json()
    except Exception:
        data = {}
    name = data.get("algorithm") or data.get("name")
    if not name:
        raise HTTPException(status_code=400, detail="Missing 'algorithm' field")
    try:
        result = await request.app.state.scheduler.switch(name)
        logger.info("Decode 网关调度器切换: %s", result)
        return result
    except Exception as e:
        logger.exception("Decode 网关调度器切换失败")
        raise HTTPException(status_code=400, detail=f"switch failed: {e}")


# ---------- 辅助函数 ----------
async def generate_instance_id(app) -> int:
    async with app.state.instance_counter_lock:
        counter = app.state.instance_counter
        app.state.instance_counter += 1
        return counter

def strip_extra_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """去掉 Identifier 和 User-IP 头，只保留原始请求头"""
    filtered = {}
    for key, value in headers.items():
        # 过滤掉自定义的额外头
        if key.lower() not in ("identifier", "user-ip"):
            filtered[key] = value
    return filtered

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
        gpu_util = data.get("gpu_util", 0.0)
        gpu_mem_usage = data.get("gpu_mem_usage", 0.0)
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
        inst.gpu_util = gpu_util
        inst.gpu_mem_usage = gpu_mem_usage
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
            "gpu_util": i.gpu_util,
            "gpu_mem_usage": i.gpu_mem_usage,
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
    t_parse = None
    t_schedule = None
    t_forward = None
    task_id = None
    user_ip = None
    task = None
    decode_handle = None
    request_arrival = time.time()

    try:
        # 1. 读取请求体和头
        body_bytes = await raw_request.body()
        if not body_bytes:
            raise HTTPException(status_code=400, detail="Empty body")

        headers = dict(raw_request.headers)
        payload = json.loads(body_bytes.decode("utf-8"))
        t_parse = time.perf_counter()

        # 2. 提取标识和用户IP
        identifier_hex = headers.get("x-identifier", "")
        user_ip = headers.get("x-user-ip", raw_request.client.host if raw_request.client else "unknown")
        request_id = headers.get("x-request-id", "")

        # 3. 构建标识
        ident = None
        if identifier_hex:
            try:
                ident = InferenceIdentifier.from_display_string(identifier_hex)
            except Exception:
                pass

        # 4. 构建任务对象
        task_id = None
        if request_id.startswith("nixl-"):
            try:
                task_id = int(request_id[5:])
            except ValueError:
                task_id = None
        if task_id is None:
            task_id = int(time.time() * 1000) % 1000000

        config = raw_request.app.state.config
        task = DecodeTask(
            task_id=task_id,
            user_ip=user_ip,
            identifier_hex=identifier_hex,
            identifier=ident,
            original_headers=headers,
            original_payload=payload,
            arrival_time=request_arrival,
        )
        task.prompt_tokens = max(1, H.extract_prompt_tokens(task, default=1))
        task.max_tokens = H.extract_max_tokens(task, H.default_output_tokens(config))
        task.slo_tpot_ms = float(
            ident.decode_tpot_ms(H.default_tpot_ms(config))
            if ident is not None else H.default_tpot_ms(config)
        )

        # 5. 调度：算法选择与详细 active 登记在同一临界区完成
        scheduler: Scheduler = raw_request.app.state.scheduler
        instances = await (raw_request.app.state.store).get_alive_instances(config.heartbeat.heartbeat_timeout)
        if not instances:
            raise HTTPException(status_code=503, detail="No alive decode instance")
        chosen_instance, decode_handle = await scheduler.schedule_and_reserve(
            task,
            instances,
            kind="decode_active",
            request_id=str(task_id),
            units=1,
            metadata={
                "request_id": str(task_id),
                "prompt_tokens": task.prompt_tokens,
                "max_tokens": task.max_tokens,
                "slo_tpot_ms": task.slo_tpot_ms,
                "current_context_len": task.prompt_tokens,
                "start_time": request_arrival,
            },
        )
        if not chosen_instance:
            raise HTTPException(status_code=503, detail="No suitable decode instance")
        task.decode_instance_ip = chosen_instance.ip
        task.decode_instance_port = chosen_instance.port
        t_schedule = time.perf_counter()

        # 6. 存储任务
        store: Store = raw_request.app.state.store
        await store.add_task(task)

        # 7. 转发到 decode 实例
        target_url = f"http://{chosen_instance.ip}:{chosen_instance.port}/v1/{endpoint_type}"
        clean_headers = strip_extra_headers(headers)
        if request_id:
            clean_headers["x-request-id"] = request_id

        task.status = "decode_forwarded"
        t_forward = time.perf_counter()

        # ===== 打印阶段耗时 =====
        total_ms = (t_forward - t0) * 1000
        parse_ms = (t_parse - t0) * 1000
        schedule_ms = (t_schedule - t_parse) * 1000
        forward_ms = (t_forward - t_schedule) * 1000

        logger.info(
            f"Task {task_id} (user={user_ip}) decode stage timings (ms): "
            f"total={total_ms:.2f} | "
            f"parse_headers={parse_ms:.2f} | "
            f"schedule_instance={schedule_ms:.2f} | "
            f"prepare_forward={forward_ms:.2f} | "
            f"target={chosen_instance.ip}:{chosen_instance.port}"
        )

        # 包裹生成流：确保流结束或客户端断开时释放 decode 实例的在途预约，
        # 避免长生成请求期间负载虚高 / 泄漏（另有账本 TTL 兜底）。
        async def _stream_with_release(gen):
            nonlocal decode_handle
            try:
                async for chunk in gen:
                    if decode_handle is not None:
                        store.touch_instance_sync(decode_handle)
                    yield chunk
            finally:
                if decode_handle is not None:
                    store.release_instance_sync(decode_handle)
                    decode_handle = None

        return StreamingResponse(
            _stream_with_release(forward_request(
                url=target_url,
                data=payload,
                use_chunked=payload.get("stream", True),
                extra_headers=clean_headers
            )),
            media_type="application/json"
        )

    except asyncio.CancelledError:
        if decode_handle is not None:
            raw_request.app.state.store.release_instance_sync(decode_handle)
            decode_handle = None
        raise
    except HTTPException:
        if decode_handle is not None:
            raw_request.app.state.store.release_instance_sync(decode_handle)
            decode_handle = None
        if task is not None:
            task.status = "decode_failed"
        if t_forward is not None:  # 尽量打印已记录的阶段
            total_ms = (t_forward - t0) * 1000 if t0 is not None else 0
            logger.info(f"Task {task_id} (user={user_ip}) failed at decode stage, total elapsed: {total_ms:.2f}ms")
        raise
    except Exception as e:
        if decode_handle is not None:
            raw_request.app.state.store.release_instance_sync(decode_handle)
            decode_handle = None
        logger.exception("Handle request error")
        if task is not None:
            task.status = "decode_failed"
        if t_forward is not None:
            total_ms = (t_forward - t0) * 1000 if t0 is not None else 0
            logger.info(f"Task {task_id} (user={user_ip}) exception at decode stage, total elapsed: {total_ms:.2f}ms")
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