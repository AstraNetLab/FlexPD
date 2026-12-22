import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from common.schemas.identifier import InferenceIdentifier

@dataclass
class DecodeTask:
    task_id: int
    user_ip: str
    identifier_hex: str
    identifier: Optional[InferenceIdentifier]
    decode_instance_ip: Optional[str] = None
    decode_instance_port: Optional[int] = None
    original_headers: Optional[Dict[str, str]] = None
    original_payload: Optional[Dict[str, Any]] = None
    status: str = "decode_received"  # decode_received / decode_forwarded / decode_failed
    arrival_time: float = field(default_factory=time.time)
    prompt_tokens: int = 0
    max_tokens: int = 0
    slo_tpot_ms: float = 20.0