# gateway/user/CommService.py
import logging
from typing import Tuple
import aiohttp
from fastapi import HTTPException

async def query_next_hop(
    identifier_hex: str,
    user_ip: str,
    scheduler_url: str,
    timeout: int = 10,
) -> Tuple[str, int, str, int, int]:
    """
    向调度器服务查询目标地址。
    返回 (prefill_ip, prefill_port, decode_ip, decode_port, task_id)
    """
    payload = {
        "identifier": identifier_hex,
        "user_ip": user_ip,
    }
    timeout_obj = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=timeout_obj) as session:
        try:
            async with session.post(scheduler_url, json=payload) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    logging.error(f"Scheduler query failed: {resp.status} - {error_text}")
                    raise HTTPException(
                        status_code=resp.status,
                        detail=f"Scheduler error: {error_text}"
                    )
                result = await resp.json()
                target_ip = result.get("target_prefill_ip")
                target_port = result.get("target_prefill_port")
                decode_ip = result.get("target_decode_ip")
                decode_port = result.get("target_decode_port")
                task_id = result.get("task_id")
                if not target_ip or not target_port:
                    raise HTTPException(
                        status_code=500,
                        detail="Scheduler response missing target_ip or target_port"
                    )
                return target_ip, target_port, decode_ip, decode_port, task_id
        except aiohttp.ClientError as e:
            logging.error(f"Scheduler connection error: {e}")
            raise HTTPException(status_code=502, detail="Scheduler unreachable")
        except Exception as e:
            logging.error(f"Scheduler unexpected error: {e}")
            raise HTTPException(status_code=500, detail=str(e))