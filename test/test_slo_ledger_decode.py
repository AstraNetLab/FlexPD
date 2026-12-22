import unittest
from unittest.mock import patch

from common.scheduling.ledger import ReservationLedger
from gateway.decode.SchedulerService import Scheduler
from gateway.decode.StoreService import Store
from gateway.decode.scheduler.slo_aware_decode import Algorithm
from gateway.decode.store.instance_state import InstanceInfo
from gateway.decode.store.task import DecodeTask


class RecordingProfile:
    def __init__(self, value=1.0):
        self.value = value
        self.calls = []

    def predict_step_ms(self, batch_size, context_len):
        self.calls.append((batch_size, context_len))
        return float(self.value)


class FakeProfiles:
    def __init__(self, mapping):
        self.mapping = mapping

    def get_tpot_by_ip(self, ip):
        return self.mapping.get(ip)


def make_instance(instance_id, gen_tps=10):
    return InstanceInfo(
        instance_id=instance_id,
        ip=f"10.0.0.{instance_id}",
        port=9000 + instance_id,
        gen_tps=gen_tps,
        last_heartbeat=1e12,
    )


def make_task(task_id=99, prompt=200, max_tokens=100, slo=20):
    return DecodeTask(
        task_id=task_id,
        user_ip="127.0.0.1",
        identifier_hex="",
        identifier=None,
        prompt_tokens=prompt,
        max_tokens=max_tokens,
        slo_tpot_ms=slo,
    )


class ReservationLedgerTest(unittest.TestCase):
    def test_detailed_snapshot_filter_copy_and_idempotent_release(self):
        ledger = ReservationLedger()
        handle = ledger.reserve(
            1, 128, kind="prefill_inflight", request_id="r1",
            metadata={"prompt_tokens": 128, "nested": {"value": 1}},
        )
        ledger.reserve(1, 1, kind="decode_active", request_id="r2")
        ledger.reserve(2, 64, kind="prefill_inflight", request_id="r3")

        details = ledger.detailed_snapshot("prefill_inflight", 1)
        self.assertEqual(len(details), 1)
        self.assertEqual(details[0]["handle_id"], handle)
        details[0]["metadata"]["nested"]["value"] = 99
        self.assertEqual(
            ledger.detailed_snapshot("prefill_inflight", 1)[0]["metadata"]["nested"]["value"],
            1,
        )
        self.assertEqual(ledger.reserved_units(1, "prefill_inflight"), 128)
        self.assertEqual(ledger.reserved_units(1), 129)

        ledger.release(handle)
        ledger.release(handle)
        self.assertEqual(ledger.reserved_units(1, "prefill_inflight"), 0)
        ledger.release_for_instance(1)
        self.assertEqual(ledger.snapshot(), {2: 64.0})
        ledger.release_for_instance(2)
        self.assertEqual(ledger.snapshot(), {})

    def test_touch_extends_idle_ttl_not_fixed_total_lifetime(self):
        ledger = ReservationLedger()
        ledger.TTL_SECONDS = 10
        with patch("common.scheduling.ledger.time.time", return_value=100):
            handle = ledger.reserve(1, kind="decode_active")
        with patch("common.scheduling.ledger.time.time", return_value=105):
            ledger.touch(handle)
        with patch("common.scheduling.ledger.time.time", return_value=114):
            self.assertEqual(len(ledger.detailed_snapshot("decode_active")), 1)
        with patch("common.scheduling.ledger.time.time", return_value=116):
            self.assertEqual(ledger.detailed_snapshot("decode_active"), [])


class DecodeSLOAwareTest(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.instances = [make_instance(1, 20), make_instance(2, 10)]

    def make_algorithm(self, mapping):
        algorithm = Algorithm()
        algorithm._store = self.store
        algorithm._profiles = FakeProfiles(mapping)
        return algorithm

    def test_candidate_uses_active_plus_new_shared_batch_and_full_context(self):
        p1, p2 = RecordingProfile(5), RecordingProfile(5)
        algorithm = self.make_algorithm({self.instances[0].ip: p1, self.instances[1].ip: p2})
        self.store.reserve_instance_sync(
            1, 1, kind="decode_active", request_id="old",
            metadata={"prompt_tokens": 100, "max_tokens": 100, "slo_tpot_ms": 20},
        )

        chosen = algorithm.select(self.instances, make_task())
        self.assertEqual(chosen.instance_id, 2)  # safe 时先选 active_count 更小者
        self.assertEqual(p1.calls, [(2, 200), (2, 300)])
        self.assertEqual(p2.calls, [(1, 300)])

    def test_safe_load_then_unsafe_violation_margin_rules(self):
        # 两个 safe 实例 active 数相同，gen_tps 更低者胜出，而非 margin 最大者。
        p1, p2 = RecordingProfile(1), RecordingProfile(15)
        algorithm = self.make_algorithm({self.instances[0].ip: p1, self.instances[1].ip: p2})
        self.assertEqual(algorithm.select(self.instances, make_task()).instance_id, 2)

        # 全部 unsafe 时，违规数相同则 min_margin 更大（预测 TPOT 更小）者胜出。
        p1.value, p2.value = 30, 25
        self.assertEqual(algorithm.select(self.instances, make_task()).instance_id, 2)

    def test_safe_load_uses_raw_zero_generation_throughput(self):
        p1, p2 = RecordingProfile(1), RecordingProfile(1)
        algorithm = self.make_algorithm({self.instances[0].ip: p1, self.instances[1].ip: p2})
        self.instances[0].gen_tps = 1
        self.instances[1].gen_tps = 0
        self.assertEqual(algorithm.select(self.instances, make_task()).instance_id, 2)

    def test_prediction_unavailable_falls_back_to_lowest_gen_tps(self):
        algorithm = self.make_algorithm({})
        chosen = algorithm.select(self.instances, make_task())
        self.assertEqual(chosen.instance_id, 2)


class DecodeSchedulerLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_non_slo_reservation_is_visible_after_switch(self):
        store = Store()
        instance = make_instance(1)
        await store.add_instance(instance)
        scheduler = Scheduler(store, "round_robin", {"profile": None})
        task = make_task()
        chosen, handle = await scheduler.schedule_and_reserve(
            task,
            [instance],
            kind="decode_active",
            request_id=str(task.task_id),
            metadata={
                "prompt_tokens": task.prompt_tokens,
                "max_tokens": task.max_tokens,
                "slo_tpot_ms": task.slo_tpot_ms,
            },
        )
        self.assertIsNotNone(handle)
        self.assertEqual(chosen.instance_id, 1)
        await scheduler.switch("slo_aware_decode")
        profile = RecordingProfile(5)
        scheduler.algorithm._profiles = FakeProfiles({instance.ip: profile})
        scheduler.algorithm.select([instance], make_task(task_id=100))
        self.assertEqual([call[0] for call in profile.calls], [2, 2])

        store.release_instance_sync(handle)
        store.release_instance_sync(handle)
        self.assertEqual(store.reservation_details_sync("decode_active"), [])

    async def test_failed_switch_preserves_generation(self):
        store = Store()
        scheduler = Scheduler(store, "round_robin", {})
        before = scheduler.status()["generation"]
        with self.assertRaises(RuntimeError):
            await scheduler.switch("not_a_real_algorithm")
        self.assertEqual(scheduler.status()["generation"], before)
        self.assertEqual(scheduler.current_algorithm, "round_robin")


if __name__ == "__main__":
    unittest.main()
