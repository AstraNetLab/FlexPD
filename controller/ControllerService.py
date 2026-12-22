# controller/ControllerService.py
import os
import json
import asyncio
import time
import logging
import inspect
from typing import Optional
from dataclasses import asdict
from contextlib import asynccontextmanager

import aiohttp
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from common.utils.config_loader import load_config
from common.schemas.identifier import InferenceIdentifier
from common.bundles import GATEWAY_ALGORITHM_BUNDLES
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
    app.state.controller_loop = asyncio.get_running_loop()
    # 1. 加载配置（由启动脚本注入到 app.state.config）
    config = app.state.config

    # 2. 创建存储，挂载到 app.state
    store = Store(max_tasks=config.task.store_max)
    app.state.store = store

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
    # AWR 配置
    app.state.awr_enabled = False
    if config.scheduler.default_algorithm == "awr":
        try:
            from controller.scheduler.awr import configure as awr_configure
            from controller.scheduler.awr.config import AWRConfig
            awr_dict = config.scheduler.get("awr", {})
            awr_config = AWRConfig.from_dict(awr_dict)
            awr_configure(store, awr_config)
            app.state.awr_enabled = True
            logging.info("AWR scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure AWR scheduler: {e}")
    # ========== 新增 AWR1 配置 ==========
    app.state.awr1_enabled = False
    if config.scheduler.default_algorithm == "awr1":
        try:
            from controller.scheduler.awr1 import configure as awr1_configure
            from controller.scheduler.awr1.config import AWR1Config
            awr1_dict = config.scheduler.get("awr1", {})
            awr1_config = AWR1Config.from_dict(awr1_dict)
            awr1_configure(store, awr1_config)
            app.state.awr1_enabled = True
            logging.info("AWR1 scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure AWR1 scheduler: {e}")
    # =====================================
    # ========== 新增 CTS 配置 ==========
    app.state.cts_enabled = False
    if config.scheduler.default_algorithm == "cts":
        try:
            from controller.scheduler.cts import configure as cts_configure
            from controller.scheduler.cts.config import CTSConfig
            cts_dict = config.scheduler.get("cts", {})
            cts_config = CTSConfig.from_dict(cts_dict)
            cts_configure(store, cts_config)
            app.state.cts_enabled = True
            logging.info("CTS scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure CTS scheduler: {e}")
    # =====================================
    # ========== 新增 PPO 配置 ==========
    app.state.ppo_enabled = False
    if config.scheduler.default_algorithm == "ppo":
        try:
            from controller.scheduler.ppo import configure as ppo_configure
            from controller.scheduler.ppo.config import PPOConfig
            ppo_dict = config.scheduler.get("ppo", {})
            ppo_config = PPOConfig.from_dict(ppo_dict)
            ppo_configure(store, ppo_config)
            app.state.ppo_enabled = True
            logging.info("PPO scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure PPO scheduler: {e}")
    # ========== Data 采集配置 ==========
    app.state.data_enabled = False
    if config.scheduler.default_algorithm == "data":
        try:
            from controller.scheduler.data import configure as data_configure
            from controller.scheduler.data.config import DataConfig
            data_dict = config.scheduler.get("data", {})
            data_config = DataConfig.from_dict(data_dict)
            data_configure(store, data_config)
            app.state.data_enabled = True
            logging.info("Data scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure Data scheduler: {e}")
    # ==================================
    # ========== DPO 配置 ==========
    app.state.dpo_enabled = False
    if config.scheduler.default_algorithm == "dpo":
        try:
            from controller.scheduler.dpo import configure as dpo_configure, DPOConfig
            dpo_dict = config.scheduler.get("dpo", {})
            dpo_config = DPOConfig.from_dict(dpo_dict)
            dpo_configure(store, dpo_config)
            app.state.dpo_enabled = True
            logging.info("DPO scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure DPO scheduler: {e}")
    # ==============================
    # ========== Pairwise Scorer 配置 ==========
    app.state.pairwise_enabled = False
    app.state.pairwisev3_enabled = False
    if config.scheduler.default_algorithm == "pairwise":
        try:
            from controller.scheduler.pairwise import configure as pairwise_configure
            from controller.scheduler.pairwise.config import PairwiseConfig
            pw_dict = config.scheduler.get("pairwise", {})
            pw_config = PairwiseConfig(**pw_dict)
            pairwise_configure(store, pw_config)
            app.state.pairwise_enabled = True
            logging.info("Pairwise scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure Pairwise scheduler: {e}")
    # ==============================
    # ========== PairwiseV2 Scorer 配置（老版 10 维特征模型） ==========
    if config.scheduler.default_algorithm == "pairwisev2":
        try:
            from controller.scheduler.pairwisev2 import configure as pairwise_v2_configure
            from controller.scheduler.pairwisev2.config import PairwiseConfig as PairwiseV2Config
            pw2_dict = config.scheduler.get("pairwisev2", {})
            pairwise_v2_config = PairwiseV2Config(**pw2_dict)
            pairwise_v2_configure(store, pairwise_v2_config)
            logging.info("PairwiseV2 scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure PairwiseV2 scheduler: {e}")
    # ==============================
    # ========== PairwiseV3 Scorer 配置（simulator_v3 训练产物，v6 特征） ==========
    if config.scheduler.default_algorithm == "pairwisev3":
        try:
            from controller.scheduler.pairwisev3 import configure as pairwise_v3_configure
            from controller.scheduler.pairwisev3.config import PairwiseConfig as PairwiseV3Config
            pw3_dict = config.scheduler.get("pairwisev3", {})
            pairwise_v3_config = PairwiseV3Config(**pw3_dict)
            pairwise_v3_configure(store, pairwise_v3_config)
            app.state.pairwisev3_enabled = True
            logging.info("PairwiseV3 scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure PairwiseV3 scheduler: {e}")
    # ==============================

    # ==============================
    # ========== Pointwise Scorer 配置（simulator_v5 训练产物，v6 11 维特征） ==========
    app.state.pointwise_enabled = False
    if config.scheduler.default_algorithm == "pointwise":
        try:
            from controller.scheduler.pointwise import configure as pointwise_configure
            from controller.scheduler.pointwise.config import PointwiseConfig
            pw_dict = config.scheduler.get("pointwise", {})
            pointwise_config = PointwiseConfig(**pw_dict)
            pointwise_configure(store, pointwise_config)
            app.state.pointwise_enabled = True
            logging.info("Pointwise scheduler configured")
        except Exception as e:
            logging.error(f"Failed to configure Pointwise scheduler: {e}")
    # ==============================

    # 3. 创建调度器，挂载到 app.state，并记录本次实际应用的算法配置
    algorithm_name = config.scheduler.default_algorithm
    # 顶层 profile 配置（机器级 TTFT/TPOT 拟合预测器）单独传入，供 pso_direct 等规则算法消费；
    # 配置文件未写 profile 段时为 None，调度器自动回退到原有静态估算。
    profile_config = config.profile if hasattr(config, "profile") else None
    scheduler = Scheduler(
        store, algorithm_name, config.scheduler.get(algorithm_name, {}),
        profile_config=profile_config,
    )
    app.state.scheduler = scheduler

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
    if hasattr(app.state, "cli_ready_event"):
        app.state.cli_ready_event.set()
    yield
    if hasattr(app.state, "cli_stop_event"):
        app.state.cli_stop_event.set()
    await app.state.scheduler.shutdown()
    # DRL 训练线程关闭
    if app.state.drl_enabled:
        try:
            from controller.scheduler.drl import shutdown as drl_shutdown
            drl_shutdown()
        except Exception as e:
            logging.error(f"DRL shutdown error: {e}")
    # ==============dpo===================
    if app.state.dpo_enabled:
        try:
            from controller.scheduler.dpo import shutdown as dpo_shutdown
            dpo_shutdown()
        except Exception as e:
            logging.error(f"DPO shutdown error: {e}")
    # ========== 新增 CB 清理 ==========
    if app.state.cb_enabled:
        try:
            from controller.scheduler.cb import shutdown as cb_shutdown
            cb_shutdown()
        except Exception as e:
            logging.error(f"CB shutdown error: {e}")
    # =================================
    if app.state.awr_enabled:
        try:
            from controller.scheduler.awr import shutdown as awr_shutdown
            awr_shutdown()
        except Exception as e:
            logging.error(f"AWR shutdown error: {e}")
    # =================================
    if app.state.awr1_enabled:
        try:
            from controller.scheduler.awr1 import shutdown as awr1_shutdown
            awr1_shutdown()
        except Exception as e:
            logging.error(f"AWR1 shutdown error: {e}")
    # =================================
    if app.state.cts_enabled:
        try:
            from controller.scheduler.cts import shutdown as cts_shutdown
            cts_shutdown()
        except Exception as e:
            logging.error(f"CTS shutdown error: {e}")
    # =================================
    if app.state.ppo_enabled:
        try:
            from controller.scheduler.ppo import shutdown as ppo_shutdown
            ppo_shutdown()
        except Exception as e:
            logging.error(f"PPO shutdown error: {e}")
    if app.state.data_enabled:
        try:
            from controller.scheduler.data import shutdown as data_shutdown
            data_shutdown()
        except Exception as e:
            logging.error(f"Data shutdown error: {e}")
    # ========== PairwiseV3 清理 ==========
    if app.state.pairwisev3_enabled:
        try:
            from controller.scheduler.pairwisev3 import shutdown as pw3_shutdown
            pw3_shutdown()
        except Exception as e:
            logging.error(f"PairwiseV3 shutdown error: {e}")

    # ========== Pointwise 清理 ==========
    if getattr(app.state, "pointwise_enabled", False):
        try:
            from controller.scheduler.pointwise import shutdown as pointwise_shutdown
            pointwise_shutdown()
        except Exception as e:
            logging.error(f"Pointwise shutdown error: {e}")

    app.state.heartbeat_task.cancel()
    logging.info("Controller shutting down")

app = FastAPI(title="FlexPD Controller", lifespan=lifespan)
register_dashboard(app)


# ---------- CLI 业务接口：只在 uvicorn 事件循环中执行 ----------
async def cli_switch_scheduler(name: str) -> dict:
    """重读原始 YAML，仅热更新命令指定的调度器配置。"""
    config_path = getattr(app.state, "config_path", None)
    if config_path is None:
        raise RuntimeError("未记录配置文件路径，无法热切换")
    fresh_config = load_config(str(config_path))
    algorithm_config = fresh_config.scheduler.get(name, {})
    return await app.state.scheduler.switch(name, algorithm_config)


async def cli_scheduler_status() -> dict:
    return await app.state.scheduler.status()


async def cli_pool_snapshot() -> dict:
    pools = await app.state.store.get_all_pools()
    snapshots = []
    for pool in pools:
        item = asdict(pool)
        item["pool_type"] = pool.pool_type.value
        snapshots.append(item)
    return {
        "now": time.time(),
        "heartbeat_timeout": app.state.config.pool.heartbeat_timeout,
        "pools": snapshots,
    }


# ---------- CLI：向二级算力池网关下发调度器切换 / 状态查询 ----------
_GATEWAY_HTTP_TIMEOUT = 5.0


def _try_json(text):
    try:
        return json.loads(text)
    except Exception:
        return text


async def _gw_request(url, method="GET", payload=None, timeout=_GATEWAY_HTTP_TIMEOUT):
    """向网关发一次 HTTP 请求，返回 (ok, status, body)。

    单独抽取为模块函数，便于单元测试打桩（不真实发网）。任一网关异常不会抛出，
    而是以 ok=False 记录在结果里，避免单网关失败中断整批切换。
    """
    try:
        timeout_cfg = aiohttp.ClientTimeout(total=timeout)
        async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
            if method.upper() == "POST":
                async with session.post(url, json=payload) as resp:
                    body = _try_json(await resp.text())
                    return 200 <= resp.status < 300, resp.status, body
            async with session.get(url) as resp:
                body = _try_json(await resp.text())
                return 200 <= resp.status < 300, resp.status, body
    except Exception as exc:  # noqa: BLE001 - 汇总异常不抛出
        return False, 0, f"request error: {exc}"


async def _switch_gateway_pools(
    pt: PoolType, algorithm: str, pool_id: Optional[int]
) -> list:
    store = app.state.store
    pools = await store.get_pools_by_type(pt)
    if pool_id is not None:
        pools = [p for p in pools if p.pool_id == pool_id]
    results = []
    for pool in pools:
        url = f"http://{pool.ip}:{pool.port}/scheduler/switch"
        ok, status, body = await _gw_request(url, "POST", payload={"algorithm": algorithm})
        entry = {
            "pool_id": pool.pool_id,
            "pool_type": pt.value,
            "ip": pool.ip,
            "port": pool.port,
            "ok": ok,
            "status": status,
            "algorithm": algorithm,
        }
        if ok and isinstance(body, dict):
            entry["algorithm"] = (
                body.get("current") or body.get("current_algorithm") or algorithm
            )
        entry["detail"] = body
        results.append(entry)
    return results


async def cli_switch_gateway(
    pool_type: str, algorithm: str, pool_id: Optional[int] = None
) -> dict:
    """切换二级调度器。

    ``pool_type`` 为 ``prefill`` / ``decode`` 时只切单侧；为 ``both`` 时
    ``algorithm`` 必须是组合策略（见 ``GATEWAY_ALGORITHM_BUNDLES``），
    例如 ``slo_balance`` 会同时切换 prefill=slo_balance、decode=slo_aware_decode。
    """
    target = str(pool_type).lower()
    if target == "both":
        mapping = GATEWAY_ALGORITHM_BUNDLES.get(algorithm)
        if mapping is None:
            raise ValueError(
                f"both 模式需要组合策略: {', '.join(GATEWAY_ALGORITHM_BUNDLES)}"
            )
        results = []
        for side in ("prefill", "decode"):
            results.extend(
                await _switch_gateway_pools(PoolType(side), mapping[side], pool_id)
            )
        return {
            "pool_type": "both",
            "algorithm": algorithm,
            "mapping": dict(mapping),
            "results": results,
        }
    try:
        pt = PoolType(target)
    except ValueError as exc:
        raise ValueError(f"非法池类型: {pool_type}，应为 prefill、decode 或 both") from exc
    results = await _switch_gateway_pools(pt, algorithm, pool_id)
    return {"pool_type": pt.value, "algorithm": algorithm, "results": results}


async def cli_gateway_status(pool_type: Optional[str] = None) -> dict:
    """查询一个或所有网关的当前调度器状态（GET /scheduler/status）。"""
    store = app.state.store
    target = None if pool_type is None else str(pool_type).lower()
    if target in (None, "both"):
        pt = None
        pools = await store.get_all_pools()
    else:
        try:
            pt = PoolType(target)
        except ValueError as exc:
            raise ValueError(f"非法池类型: {pool_type}，应为 prefill、decode 或 both") from exc
        pools = await store.get_pools_by_type(pt)
    results = []
    for pool in pools:
        url = f"http://{pool.ip}:{pool.port}/scheduler/status"
        ok, status, body = await _gw_request(url, "GET")
        entry = {
            "pool_id": pool.pool_id,
            "pool_type": getattr(pool.pool_type, "value", pool.pool_type),
            "ip": pool.ip,
            "port": pool.port,
            "ok": ok,
            "status": status,
        }
        if ok and isinstance(body, dict):
            entry["algorithm"] = (
                body.get("current_algorithm") or body.get("current") or body.get("name") or "-"
            )
            entry["generation"] = body.get("generation")
        entry["detail"] = body
        results.append(entry)
    return {"pool_type": pt.value if pt else None, "results": results}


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
            machine_id=str(data.get("machine_id", "") or ""),
            # 静态能力（网关注册时一次性上报；未上报则保持 0）
            max_nic_bandwidth=float(data.get("max_nic_bandwidth", 0.0) or 0.0),
            max_prompt_throughput=float(data.get("max_prompt_throughput", 0.0) or 0.0),
            max_decode_req_num=int(data.get("max_decode_req_num", 0) or 0),
            pcie_tx_mbps=float(data.get("pcie_tx_mbps", 0.0) or 0.0),
            pcie_rx_mbps=float(data.get("pcie_rx_mbps", 0.0) or 0.0),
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
        gpu_util = data.get("gpu_util", 0.0)
        gpu_mem_usage = data.get("gpu_mem_usage", 0.0)
        pcie_available_mbps = data.get("pcie_available_mbps", 0.0)
        pcie_rtt_ms = data.get("pcie_rtt_ms", 0.05)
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
        pool.gpu_util = float(gpu_util or 0.0)
        pool.gpu_mem_usage = float(gpu_mem_usage or 0.0)
        pool.pcie_available_mbps = float(pcie_available_mbps or 0.0)
        pool.pcie_rtt_ms = float(pcie_rtt_ms or 0.05)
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
                # 同机判定：machine_id 相同且非空则视为同机（走 PCIe/NVLink），否则跨机（走网卡）
                same_machine = bool(
                    prefill_pool.machine_id
                    and decode_pool.machine_id
                    and prefill_pool.machine_id == decode_pool.machine_id
                )
                if same_machine:
                    # 同机：用 PCIe 实时剩余带宽（PcieSensor 上报）。
                    # KV 传输方向 P→D，取 P 与 D 的 PCIe 剩余带宽较小值。
                    pcie_bw = min(
                        prefill_pool.pcie_available_mbps,
                        decode_pool.pcie_available_mbps,
                    )
                    if pcie_bw <= 0:
                        # PCIe 实时值未就绪（NVML 不可用 / 网关未上报），
                        # 回退到静态 pcie_tx/rx 标称值，再退到网卡带宽
                        pcie_bw = min(
                            max(prefill_pool.pcie_tx_mbps, prefill_pool.pcie_rx_mbps),
                            max(decode_pool.pcie_tx_mbps, decode_pool.pcie_rx_mbps),
                        )
                        if pcie_bw <= 0:
                            pcie_bw = min(prefill_pool.nic_bandwidth, decode_pool.nic_bandwidth)
                    bandwidth = pcie_bw
                    # 同机最大带宽：用 PCIe 标称（取两侧 pcie_tx/rx 最大值中的较小者）
                    pcie_max = min(
                        max(prefill_pool.pcie_tx_mbps, prefill_pool.pcie_rx_mbps),
                        max(decode_pool.pcie_tx_mbps, decode_pool.pcie_rx_mbps),
                    )
                    max_bandwidth = pcie_max if pcie_max > 0 else min(
                        prefill_pool.max_nic_bandwidth, decode_pool.max_nic_bandwidth
                    )
                    pcie_bandwidth = bandwidth
                    # RTT 取两侧上报值的平均，缺省 0.05ms
                    pcie_rtt_ms = (prefill_pool.pcie_rtt_ms + decode_pool.pcie_rtt_ms) / 2.0
                else:
                    # 跨机：用网卡带宽
                    bandwidth = min(prefill_pool.nic_bandwidth, decode_pool.nic_bandwidth)
                    if prefill_pool.max_nic_bandwidth > 0 and decode_pool.max_nic_bandwidth > 0:
                        max_bandwidth = min(prefill_pool.max_nic_bandwidth,
                                            decode_pool.max_nic_bandwidth)
                    else:
                        max_bandwidth = 0.0
                    pcie_bandwidth = 0.0
                    pcie_rtt_ms = 0.0
                state = await store.get_network_state(pool_id, decode_id)
                if state:
                    state.latency = latency
                    state.bandwidth = bandwidth
                    state.max_bandwidth = max_bandwidth
                    state.same_machine = same_machine
                    state.pcie_bandwidth = pcie_bandwidth
                    state.pcie_rtt_ms = pcie_rtt_ms
                else:
                    state = PoolNetworkState(
                        prefill_pool_id=pool_id,
                        decode_pool_id=decode_id,
                        bandwidth=bandwidth,
                        latency=latency,
                        max_bandwidth=max_bandwidth,
                        same_machine=same_machine,
                        pcie_bandwidth=pcie_bandwidth,
                        pcie_rtt_ms=pcie_rtt_ms,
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
                "max_nic_bandwidth": p.max_nic_bandwidth,
                "max_prompt_throughput": p.max_prompt_throughput,
                "max_decode_req_num": p.max_decode_req_num,
                "gpu_util": p.gpu_util,
                "gpu_mem_usage": p.gpu_mem_usage,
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
    """接收客户端反馈的 TTFT/TPOT。

    兼容新旧两种调用方式：
      - 旧版客户端只传 user_ip / ttft / tpot
      - 新版客户端额外传 trace_input_tokens / trace_output_tokens /
        current_qps / extra_meta / client_result /
        query_id / round_id / prompt_num
      - 算法层的 receive_reward 如果不支持 extra 参数，则自动降级调用
    """
    if not (app.state.drl_enabled or app.state.cb_enabled
            or app.state.ppo_enabled or app.state.awr_enabled
            or app.state.cts_enabled or app.state.data_enabled
            or app.state.dpo_enabled):  # ← 加这一行
        raise HTTPException(status_code=404, detail="No scheduler enabled")

    try:
        data = await request.json()
        user_ip = data.get("user_ip")
        ttft = data.get("ttft")
        tpot = data.get("tpot")
        if not user_ip or ttft is None or tpot is None:
            raise HTTPException(status_code=400, detail="Missing user_ip, ttft or tpot")

        # 组装 extra（含完整客户端反馈 + 请求/批次编号）
        extra = {
            "trace_input_tokens": data.get("trace_input_tokens"),
            "trace_output_tokens": data.get("trace_output_tokens"),
            "current_qps": data.get("current_qps"),
            "extra_meta": data.get("extra_meta"),
            # ★ 新增：请求编号 / 批次编号 / 批次总数
            "query_id": data.get("query_id"),
            "round_id": data.get("round_id"),
            "prompt_num": data.get("prompt_num"),
            # 客户端完整结果的字段
            "status": None,
            "e2e_s": None,
            "stage_build_s": None,
            "stage_controller_s": None,
            "stage_prefill_s": None,
            "stage_other_s": None,
            "num_output_tokens": None,
            "error": None,
        }
        client_result = data.get("client_result")
        if isinstance(client_result, dict):
            for k in ["status", "e2e_s", "stage_build_s", "stage_controller_s",
                      "stage_prefill_s", "stage_other_s", "num_output_tokens", "error"]:
                extra[k] = client_result.get(k)
            # 如果 client_result 里也有 query_id/round_id，优先使用
            if client_result.get("query_id") is not None:
                extra["query_id"] = client_result.get("query_id")
            if client_result.get("round_id") is not None:
                extra["round_id"] = client_result.get("round_id")

        scheduler: Scheduler = app.state.scheduler
        if not hasattr(scheduler.algorithm, 'receive_reward'):
            raise HTTPException(status_code=500,
                                detail="Algorithm does not support receive_reward")

        # inspect 兼容旧版
        try:
            sig = inspect.signature(scheduler.algorithm.receive_reward)
            supports_extra = "extra" in sig.parameters
        except (ValueError, TypeError):
            supports_extra = False

        if supports_extra:
            await scheduler.algorithm.receive_reward(
                user_ip, float(ttft), float(tpot), extra=extra
            )
        else:
            await scheduler.algorithm.receive_reward(
                user_ip, float(ttft), float(tpot)
            )
        return JSONResponse({"status": "ok"})
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Reward processing error")
        raise HTTPException(status_code=500, detail=str(e))
