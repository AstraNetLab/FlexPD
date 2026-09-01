# controller/ControllerService.py
import os
import asyncio
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from common.utils.config_loader import load_config
from common.schemas.identifier import InferenceIdentifier
from controller.StoreService import Store
from controller.SchedulerService import Scheduler
from controller.store.task import SchedulingTask
from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.dashboard import register_dashboard

_log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.INFO),
    format='[%(asctime)s] %(levelname)s - %(message)s'
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. 加载配置（由启动脚本注入到 app.state.config）
    config = app.state.config

    # 2. 创建存储，挂载到 app.state
    store = Store(max_tasks=config.task.store_max)
    app.state.store = store

    # 3. 创建调度器，挂载到 app.state
    scheduler = Scheduler(store, config.scheduler.default_algorithm)
    app.state.scheduler = scheduler

    # 3.5 如果使用 DRL 调度器，注入 Store 与配置
    app.state.drl_enabled = False
    if config.scheduler.default_algorithm == "drl":
        try:
            from controller.scheduler.drl import configure as drl_configure
            from controller.scheduler.drl.config import DRLConfig
            drl_dict = config.scheduler.get('drl', {})
            drl_config = DRLConfig.from_dict(drl_dict)
            drl_configure(store, drl_config)
            app.state.drl_enabled = True
            logging.info("DRL scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure DRL scheduler: {e}")

    # ========== 新增 CB 配置 ==========
    app.state.cb_enabled = False
    if config.scheduler.default_algorithm == "cb":
        try:
            from controller.scheduler.cb import configure as cb_configure
            from controller.scheduler.cb.config import CBConfig
            cb_dict = config.scheduler.get('cb', {})
            cb_config = CBConfig.from_dict(cb_dict)
            cb_configure(store, cb_config)
            app.state.cb_enabled = True
            logging.info("CB scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure CB scheduler: {e}")
    # =================================

    # 4. 任务ID计数器（回绕循环）
    app.state.task_counter = 0
    app.state.task_counter_lock = asyncio.Lock()

    # 5. 池ID计数器（prefill 和 decode 分开，从配置起始值递增）
    app.state.prefill_id_counter = config.pool.id_start_prefill
    app.state.decode_id_counter = config.pool.id_start_decode
    app.state.pool_id_lock = asyncio.Lock()

    # 6. 启动心跳保活检查任务
    heartbeat_timeout = config.pool.heartbeat_timeout
    check_interval = config.pool.check_interval

    async def heartbeat_check():
        while True:
            await asyncio.sleep(check_interval)
            now = time.time()
            # 注意：必须先在锁内收集 to_remove，释放锁后再调用 remove_pool，
            # 否则 remove_pool 内部再次获取 self.lock 会死锁（asyncio.Lock 不可重入）
            async with store.lock:
                to_remove = [pid for pid, p in store.pools.items() if now - p.last_heartbeat > heartbeat_timeout]
            for pid in to_remove:
                logging.info(f"Pool {pid} timed out, removing")
                await store.remove_pool(pid)
    app.state.heartbeat_task = asyncio.create_task(heartbeat_check())

    logging.info("Controller started")
    yield
    # DRL 训练线程关闭
    if app.state.drl_enabled:
        try:
            from controller.scheduler.drl import shutdown as drl_shutdown
            drl_shutdown()
        except Exception as e:
            logging.error(f"DRL shutdown error: {e}")
    app.state.heartbeat_task.cancel()
    logging.info("Controller shutting down")

    # ========== 新增 CB 清理 ==========
    if app.state.cb_enabled:
        try:
            from controller.scheduler.cb import shutdown as cb_shutdown
            cb_shutdown()
        except Exception as e:
            logging.error(f"CB shutdown error: {e}")
    # =================================

app = FastAPI(title="FlexPD Controller", lifespan=lifespan)
register_dashboard(app)


# ---------- 辅助：生成任务ID（循环回绕） ----------
async def generate_task_id(config) -> int:
    async with app.state.task_counter_lock:
        counter = app.state.task_counter
        app.state.task_counter = (counter + 1) % (config.task.id_max + 1)
        return counter

# ---------- 辅助：生成池ID（prefill/decode 分开） ----------
async def generate_pool_id(pool_type: PoolType) -> int:
    async with app.state.pool_id_lock:
        if pool_type == PoolType.PREFILL:
            pid = app.state.prefill_id_counter
            app.state.prefill_id_counter += 1
        else:
            pid = app.state.decode_id_counter
            app.state.decode_id_counter += 1
        return pid


# ============================================================
# 核心路由：用户网关请求调度
# ============================================================
@app.post("/v1/route")
async def route_request(request: Request):
    try:
        data = await request.json()
        identifier_hex = data.get("identifier")
        user_ip = data.get("user_ip")
        if not identifier_hex or not user_ip:
            raise HTTPException(status_code=400, detail="Missing identifier or user_ip")

        try:
            ident = InferenceIdentifier.from_display_string(identifier_hex)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid identifier: {e}")

        config = app.state.config
        task_id = await generate_task_id(config)
        task = SchedulingTask(
            task_id=task_id,
            user_ip=user_ip,
            identifier_hex=identifier_hex,
            identifier=ident,
        )

        scheduler: Scheduler = app.state.scheduler
        prefill_pool, decode_pool = await scheduler.schedule(task)
        if not prefill_pool or not decode_pool:
            raise HTTPException(status_code=503, detail="No available pools")

        task.prefill_ip = prefill_pool.ip
        task.prefill_port = prefill_pool.port
        task.decode_ip = decode_pool.ip
        task.decode_port = decode_pool.port

        store: Store = app.state.store
        await store.add_task(task)

        return JSONResponse({
            "task_id": task_id,
            "target_prefill_ip": prefill_pool.ip,
            "target_prefill_port": prefill_pool.port,
            "target_decode_ip": decode_pool.ip,
            "target_decode_port": decode_pool.port,
        })
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Route error")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# 算力池注册 / 注销 / 状态上报 / 查询
# ============================================================
@app.post("/v1/pool/register")
async def register_pool(request: Request):
    try:
        data = await request.json()
        required = ["ip", "port", "instance_count", "flops", "mem_bw", "model_name", "region", "pool_type"]
        if not all(k in data for k in required):
            raise HTTPException(status_code=400, detail="Missing required fields")
        try:
            pool_type = PoolType(data["pool_type"].lower())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid pool_type, must be prefill or decode")

        pool_id = await generate_pool_id(pool_type)
        pool = PoolInfo(
            pool_id=pool_id,
            pool_type=pool_type,
            ip=data["ip"],
            port=data["port"],
            instance_count=data["instance_count"],
            flops=data["flops"],
            mem_bw=data["mem_bw"],
            compute_load=0.0,
            nic_load=0.0,
            model_name=data["model_name"],
            region=data["region"],
            last_heartbeat=time.time(),
            nic_bandwidth=0.0,
        )
        store: Store = app.state.store
        await store.add_pool(pool)
        logging.info(f"Registered {pool_type} pool {pool_id} at {pool.ip}:{pool.port}")
        return JSONResponse({"pool_id": pool_id})
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Register error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/pool/deregister")
async def deregister_pool(request: Request):
    try:
        data = await request.json()
        pool_id = data.get("pool_id")
        ip = data.get("ip")
        port = data.get("port")
        pool_type_str = data.get("pool_type")
        if pool_id is None or not ip or not port or not pool_type_str:
            raise HTTPException(status_code=400, detail="Missing required fields")
        try:
            pool_type = PoolType(pool_type_str.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid pool_type")

        store: Store = app.state.store
        pool = await store.get_pool(pool_id)
        if not pool:
            raise HTTPException(status_code=404, detail="Pool not found")
        if pool.ip != ip or pool.port != port or pool.pool_type != pool_type:
            raise HTTPException(status_code=403, detail="Pool info mismatch")
        await store.remove_pool(pool_id)
        logging.info(f"Deregistered pool {pool_id}")
        return JSONResponse({"status": "ok"})
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Deregister error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/pool/status")
async def report_pool_status(request: Request):
    try:
        data = await request.json()
        pool_id = data.get("pool_id")
        pool_type_str = data.get("pool_type")
        ip = data.get("ip")
        port = data.get("port")
        instance_count = data.get("instance_count")
        compute_load = data.get("compute_load")
        nic_load = data.get("nic_load")
        nic_bandwidth = data.get("nic_bandwidth")
        latency_map = data.get("latency_map", {})  # key: decode_pool_id, value: latency(ms)

        if None in (pool_id, pool_type_str, ip, port, instance_count, compute_load, nic_load, nic_bandwidth):
            raise HTTPException(status_code=400, detail="Missing required fields")
        try:
            pool_type = PoolType(pool_type_str.lower())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid pool_type")

        store: Store = app.state.store
        pool = await store.get_pool(pool_id)
        if not pool:
            raise HTTPException(status_code=404, detail="Pool not found")
        if pool.ip != ip or pool.port != port or pool.pool_type != pool_type:
            raise HTTPException(status_code=403, detail="Pool info mismatch")

        # 更新池状态
        pool.instance_count = instance_count
        pool.compute_load = compute_load
        pool.nic_load = nic_load
        pool.nic_bandwidth = nic_bandwidth
        pool.last_heartbeat = time.time()
        await store.update_pool(pool)

        # 处理延迟表（仅 prefill 池上报，且可能为空）
        if pool_type == PoolType.PREFILL and latency_map:
            prefill_pool = pool  # 当前 prefill 池
            for decode_id_str, latency in latency_map.items():
                try:
                    decode_id = int(decode_id_str)
                except ValueError:
                    continue
                decode_pool = await store.get_pool(decode_id)
                if not decode_pool or decode_pool.pool_type != PoolType.DECODE:
                    continue
                # 计算带宽：取两者网卡带宽最小值
                bandwidth = min(prefill_pool.nic_bandwidth, decode_pool.nic_bandwidth)
                state = await store.get_network_state(pool_id, decode_id)
                if state:
                    state.latency = latency
                    state.bandwidth = bandwidth
                else:
                    state = PoolNetworkState(
                        prefill_pool_id=pool_id,
                        decode_pool_id=decode_id,
                        bandwidth=bandwidth,
                        latency=latency
                    )
                await store.add_network_state(state)

        logging.debug(f"Updated status for pool {pool_id}")
        return JSONResponse({"status": "ok"})
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Status report error")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/pool/status")
async def get_pool_status():
    try:
        store: Store = app.state.store
        pools = await store.get_all_pools()
        result = []
        for p in pools:
            result.append({
                "pool_id": p.pool_id,
                "ip": p.ip,
                "port": p.port,
                "pool_type": p.pool_type.value,
                "instance_count": p.instance_count,
                "compute_load": p.compute_load,
                "nic_load": p.nic_load,
                "model_name": p.model_name,
                "region": p.region,
                "last_heartbeat": p.last_heartbeat,
                "nic_bandwidth": p.nic_bandwidth,
            })
        return JSONResponse({"pools": result})
    except Exception as e:
        logging.exception("Status query error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/task/query")
async def query_task(request: Request):
    try:
        data = await request.json()
        identifier_hex = data.get("identifier")
        user_ip = data.get("user_ip")
        if not identifier_hex or not user_ip:
            raise HTTPException(status_code=400, detail="Missing identifier or user_ip")
        store: Store = app.state.store
        task = await store.get_task_by_identifier(identifier_hex, user_ip)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")
        return JSONResponse({
            "task_id": task.task_id,
            "prefill_ip": task.prefill_ip,
            "prefill_port": task.prefill_port,
            "decode_ip": task.decode_ip,
            "decode_port": task.decode_port,
        })
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Task query error")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# DRL Reward 端点：接收 client 推送的 TTFT/TPOT 反馈
# ============================================================
@app.post("/v1/drl/reward")
async def drl_reward(request: Request):
    # ========== 改动点：同时检查 DRL 和 CB ==========
    if not (app.state.drl_enabled or app.state.cb_enabled):
        raise HTTPException(status_code=404, detail="No RL/CB scheduler enabled")
    # ================================================
    try:
        data = await request.json()
        user_ip = data.get("user_ip")
        ttft = data.get("ttft")
        tpot = data.get("tpot")
        if not user_ip or ttft is None or tpot is None:
            raise HTTPException(status_code=400, detail="Missing user_ip, ttft or tpot")

        scheduler: Scheduler = app.state.scheduler
        if hasattr(scheduler.algorithm, 'receive_reward'):
            await scheduler.algorithm.receive_reward(user_ip, float(ttft), float(tpot))
            return JSONResponse({"status": "ok"})
        else:
            raise HTTPException(status_code=500, detail="Algorithm does not support receive_reward")
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Reward processing error")
        raise HTTPException(status_code=500, detail=str(e))
