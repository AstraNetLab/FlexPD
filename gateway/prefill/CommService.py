import aiohttp
import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple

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


async def query_task_destination(controller_url: str, identifier_hex: str, user_ip: str) -> Optional[
    Tuple[str, int, str, int]]:
    """
    向控制器查询任务目标 decode 池
    返回 (prefill_ip, prefill_port, decode_ip, decode_port) 或 None
    """
    payload = {"identifier": identifier_hex, "user_ip": user_ip}
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(f"{controller_url}/v1/task/query", json=payload) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                return (
                    data.get("task_id"),
                    data.get("prefill_ip"),
                    data.get("prefill_port"),
                    data.get("decode_ip"),
                    data.get("decode_port")
                )
        except Exception:
            return None


async def get_decode_pools_from_controller(controller_url: str) -> List[Dict]:
    """从控制器获取所有 decode 池列表"""
    timeout = aiohttp.ClientTimeout(total=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.get(f"{controller_url}/v1/pool/status") as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
                pools = data.get("pools", [])
                return [p for p in pools if p.get("pool_type") == "decode"]
        except Exception:
            return []


async def measure_latency_to_decode(decode_ip: str, decode_port: int, timeout_sec: float) -> float:
    """
    向 decode 池发送一个简单的 /health 请求测量延迟（毫秒）
    失败返回 -1.0
    """
    url = f"http://{decode_ip}:{decode_port}/health"
    start = asyncio.get_event_loop().time()
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url) as resp:
                await resp.read()
                end = asyncio.get_event_loop().time()
                return (end - start) * 1000  # ms
    except Exception:
        return -1.0
