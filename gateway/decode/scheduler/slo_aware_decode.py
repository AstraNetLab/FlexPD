"""
gateway/decode/scheduler/slo_aware_decode.py
============================================
完整复现 PDSchedule 的 Decode SLO-aware 候选批评估。

对每个实例都把 ``active + new`` 放在同一候选批中：
  * B = 候选批请求数；
  * 每个新旧请求都按 prompt_tokens + max_tokens 预测 TPOT；
  * safe 候选按 (active_count, gen_tps, ip) 选择，再以更大 min_margin 打破并列；
  * unsafe 候选依次比较违规数更少、min_margin 更大、负载更低；
  * 所有实例均无法预测时，回退最低生成吞吐算法。
"""

import logging
import math
from typing import Any, Dict, List, Optional

from common.scheduling import algo_helpers as H
from gateway.decode.scheduler.lowest_generation_throughput import Algorithm as LowestGenAlgorithm
from gateway.decode.store.instance_state import InstanceInfo
from gateway.decode.store.task import DecodeTask

logger = logging.getLogger(__name__)


class Algorithm:
    def __init__(self):
        self._store = None
        self._profiles = None
        self._default_tpot_ms = 20
        self._default_output_tokens = 256

    def configure(self, cfg) -> None:
        self._store = H.get_store(cfg)
        self._profiles = H.build_profiles(cfg)
        self._default_tpot_ms = H.default_tpot_ms(cfg)
        self._default_output_tokens = H.default_output_tokens(cfg)

    def _slo_tpot(self, task: DecodeTask) -> float:
        explicit = float(getattr(task, "slo_tpot_ms", 0.0) or 0.0)
        if explicit > 0:
            return explicit
        identifier = getattr(task, "identifier", None)
        decode = getattr(identifier, "decode_tpot_ms", None) if identifier is not None else None
        if decode is not None:
            try:
                return float(decode(self._default_tpot_ms))
            except Exception:  # noqa: BLE001
                pass
        return float(self._default_tpot_ms)

    def _request_to_active_item(self, task: DecodeTask) -> Dict[str, Any]:
        prompt_tokens = max(0, H.extract_prompt_tokens(task, default=0))
        return {
            "request_id": str(task.task_id),
            "prompt_tokens": prompt_tokens,
            "max_tokens": max(0, H.extract_max_tokens(task, self._default_output_tokens)),
            "slo_tpot_ms": self._slo_tpot(task),
            "current_context_len": prompt_tokens,
        }

    @staticmethod
    def _record_to_active_item(record: Dict[str, Any]) -> Dict[str, Any]:
        item = dict(record.get("metadata") or {})
        item["request_id"] = str(item.get("request_id") or record.get("request_id") or "")
        return item

    @staticmethod
    def _load_score(instance: InstanceInfo, active_batch: List[Dict[str, Any]]):
        return (
            len(active_batch),
            # 参考算法直接比较原始生成吞吐；不能用 max(value, 1) 把 0 和 1 合并。
            float(getattr(instance, "gen_tps", 0.0) or 0.0),
            H.instance_ip(instance),
        )

    def _evaluate_candidate_batch(
        self,
        instance: InstanceInfo,
        candidate: List[Dict[str, Any]],
        profile,
    ) -> Optional[Dict[str, Any]]:
        """任一请求无法预测则整个实例不可用，与参考实现一致。"""
        batch_size = len(candidate)
        if batch_size <= 0 or profile is None:
            return None

        request_results = []
        violation_count = 0
        min_margin = math.inf
        worst_request_id = ""
        worst_predicted_tpot_ms = math.inf
        worst_slo_tpot_ms = 0.0

        for item in candidate:
            context_len = max(
                0,
                int(item.get("prompt_tokens") or 0) + int(item.get("max_tokens") or 0),
            )
            try:
                predicted = float(profile.predict_step_ms(batch_size, context_len))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Decode TPOT 预测失败 instance=%s: %s", instance.instance_id, exc)
                return None
            if not math.isfinite(predicted):
                return None
            predicted = max(0.0, predicted)
            slo = float(item.get("slo_tpot_ms") or 0.0)
            margin = slo - predicted
            if margin < 0:
                violation_count += 1
            if margin < min_margin:
                min_margin = margin
                worst_request_id = str(item.get("request_id") or "")
                worst_predicted_tpot_ms = predicted
                worst_slo_tpot_ms = slo
            request_results.append({
                "request_id": str(item.get("request_id") or ""),
                "context_len": context_len,
                "slo_tpot_ms": slo,
                "predicted_tpot_ms": predicted,
                "margin": margin,
            })

        return {
            "instance_id": instance.instance_id,
            "instance_ip": H.instance_ip(instance),
            "batch_size": batch_size,
            "violation_count": violation_count,
            "min_margin": min_margin,
            "worst_request_id": worst_request_id,
            "worst_predicted_tpot_ms": worst_predicted_tpot_ms,
            "worst_slo_tpot_ms": worst_slo_tpot_ms,
            "request_results": request_results,
        }

    def select(self, instances: List[InstanceInfo], task: DecodeTask) -> Optional[InstanceInfo]:
        if not instances:
            return None

        by_id = {inst.instance_id: inst for inst in instances}
        new_item = self._request_to_active_item(task)
        best_safe = None
        best_unsafe = None

        for instance in instances:
            records = H.reservation_details_sync(
                self._store, "decode_active", instance.instance_id,
            )
            active_batch = [self._record_to_active_item(record) for record in records]
            profile = self._profiles.get_tpot_by_ip(H.instance_ip(instance)) if self._profiles else None
            evaluation = self._evaluate_candidate_batch(
                instance, [*active_batch, new_item], profile,
            )
            if evaluation is None:
                continue
            evaluation["active_count"] = len(active_batch)
            evaluation["generate_throughput"] = H.gen_tps(instance)
            evaluation["load_score"] = self._load_score(instance, active_batch)

            if evaluation["violation_count"] == 0:
                if (
                    best_safe is None
                    or evaluation["load_score"] < best_safe["load_score"]
                    or (
                        evaluation["load_score"] == best_safe["load_score"]
                        and evaluation["min_margin"] > best_safe["min_margin"]
                    )
                ):
                    best_safe = evaluation
                continue

            if (
                best_unsafe is None
                or evaluation["violation_count"] < best_unsafe["violation_count"]
                or (
                    evaluation["violation_count"] == best_unsafe["violation_count"]
                    and evaluation["min_margin"] > best_unsafe["min_margin"]
                )
                or (
                    evaluation["violation_count"] == best_unsafe["violation_count"]
                    and evaluation["min_margin"] == best_unsafe["min_margin"]
                    and evaluation["load_score"] < best_unsafe["load_score"]
                )
            ):
                best_unsafe = evaluation

        selected = best_safe or best_unsafe
        if selected is not None:
            logger.info(
                "Decode SLO 选择 instance=%s safe=%s B=%s violations=%s min_margin=%.3fms load=%s",
                selected["instance_id"],
                best_safe is not None,
                selected["batch_size"],
                selected["violation_count"],
                selected["min_margin"],
                selected["load_score"],
            )
            return by_id[selected["instance_id"]]

        logger.info("Decode TPOT 全部不可预测，回退最低生成吞吐算法")
        return LowestGenAlgorithm().select(instances, task)
