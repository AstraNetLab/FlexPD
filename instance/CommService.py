# gateway/instance/CommService.py
import aiohttp
import logging
from typing import Optional

logger = logging.getLogger(__name__)

async def register_with_pool(pool_url: str, ip: str, port: int) -> Optional[int]:
    """向池代理注册实例，返回 instance_id，失败返回 None"""
    payload = {"ip": ip, "port": port}
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(f"{pool_url}/v1/instance/register", json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("instance_id")
                else:
                    logger.error(f"Register failed: {resp.status}")
                    return None
        except Exception as e:
            logger.error(f"Register error: {e}")
            return None

async def deregister_with_pool(pool_url: str, instance_id: int, ip: str, port: int):
    payload = {"instance_id": instance_id, "ip": ip, "port": port}
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            await session.post(f"{pool_url}/v1/instance/deregister", json=payload)
        except Exception as e:
            logger.warning(f"Deregister error: {e}")

async def report_status_to_pool(pool_url: str, instance_id: int, ip: str, port: int,
                                prompt_tps: float, gen_tps: float,
                                kv_cache_usage: float, running_reqs: int,
                                waiting_reqs: int,
                                gpu_util: float = 0.0,
                                gpu_mem_usage: float = 0.0) -> bool:
    """上报实例感知的原始指标给池网关（compute_load 由网关聚合计算）"""
    payload = {
        "instance_id": instance_id,
        "ip": ip,
        "port": port,
        "prompt_tps": prompt_tps,
        "gen_tps": gen_tps,
        "kv_cache_usage": kv_cache_usage,
        "running_reqs": running_reqs,
        "waiting_reqs": waiting_reqs,
        "gpu_util": gpu_util,
        "gpu_mem_usage": gpu_mem_usage,
    }
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(f"{pool_url}/v1/instance/status", json=payload) as resp:
                return resp.status == 200
        except Exception:
            return False
