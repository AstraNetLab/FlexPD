from dataclasses import dataclass
from typing import Optional
from common.schemas.identifier import InferenceIdentifier

@dataclass
class SchedulingTask:
    task_id: int
    user_ip: str
    identifier_hex: str
    identifier: InferenceIdentifier
    prefill_ip: Optional[str] = None
    prefill_port: Optional[int] = None
    decode_ip: Optional[str] = None
    decode_port: Optional[int] = None
    status: str = "routed"  # routed / failed
