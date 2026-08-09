from dataclasses import dataclass
from typing import Optional, Dict, Any
from common.schemas.identifier import InferenceIdentifier

@dataclass
class PrefillTask:
    task_id: int
    user_ip: str
    identifier_hex: str
    identifier: InferenceIdentifier
    prefill_instance_ip: Optional[str] = None
    prefill_instance_port: Optional[int] = None
    decode_pool_ip: Optional[str] = None
    decode_pool_port: Optional[int] = None
    original_headers: Optional[Dict[str, str]] = None
    original_payload: Optional[Dict[str, Any]] = None
    status: str = "prefill_pending"  # prefill_pending / prefill_done / decode_forwarded / prefill_failed
