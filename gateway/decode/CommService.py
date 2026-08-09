import aiohttp
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

async def register_with_controller(controller_url: str, pool_info: Dict[str, Any]) -> int:
    """向控制器注册，返回分配的 pool_id，失败则抛出异常"""
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(f"{controller_url}/v1/pool/register", json=pool_info) as resp:
            if resp.status != 200:
                error = await resp.text()
                raise Exception(f"Register failed: {resp.status} - {error}")
            data = await resp.json()
            return data["pool_id"]

async def deregister_with_controller(controller_url: str, pool_id: int, ip: str, port: int, pool_type: str):
    """向控制器注销"""
    payload = {"pool_id": pool_id, "ip": ip, "port": port, "pool_type": pool_type}
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(f"{controller_url}/v1/pool/deregister", json=payload) as resp:
            if resp.status != 200:
                logger.warning(f"Deregister failed: {resp.status}")

async def report_status(controller_url: str, status_payload: Dict[str, Any]) -> bool:
    """上报状态，返回成功与否"""
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(f"{controller_url}/v1/pool/status", json=status_payload) as resp:
                return resp.status == 200
        except Exception:
            return False