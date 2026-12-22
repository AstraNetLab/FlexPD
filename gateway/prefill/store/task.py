import time
from dataclasses import dataclass, field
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
    arrival_time: float = field(default_factory=time.time)
    prompt_tokens: int = 0
    max_tokens: int = 0
    slo_ttft_ms: float = 6000.0
    prefill_instance_id: Optional[int] = None
    batch_order: int = 0
    schedule_id: Optional[str] = None
    planned_batch_order: int = 0
    planned_step_order: int = 0
    planned_start: Optional[float] = None
    planned_finish: Optional[float] = None
    planned_batch_finish: Optional[float] = None
    planned_duration: Optional[float] = None
    batch_tokens: int = 0
    batch_is_full: bool = False
    ready_to_dispatch: bool = False
    plan_position: int = 0
    dispatch_status: str = "pending"  # pending / dispatched / completed / cancelled / failed
