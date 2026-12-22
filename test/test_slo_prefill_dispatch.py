import asyncio
import time
import unittest
from unittest.mock import patch

from gateway.prefill.SchedulerService import Scheduler
from gateway.prefill.StoreService import Store
from gateway.prefill.dispatch import DispatchError, DispatchLease, PrefillDispatcher, _PendingEntry
from gateway.prefill.scheduler.slo_aware_prefill import (
    Algorithm,
    PlanningRequest,
    _SchedulableRequest,
    calculate_batch_lateness_penalty,
    calculate_batch_token_goodput,
)
from gateway.prefill.store.instance_state import InstanceInfo
from gateway.prefill.store.task import PrefillTask


def make_instance(instance_id):
    return InstanceInfo(
        instance_id=instance_id,
        ip=f"10.0.0.{instance_id}",
        port=9000 + instance_id,
        last_heartbeat=time.time(),
    )


def make_request(task_id, tokens, arrival=100.0, slo_ms=100000):
    return PlanningRequest(task_id, arrival, tokens, slo_ms)


def make_task(task_id, tokens):
    return PrefillTask(
        task_id=task_id,
        user_ip="127.0.0.1",
        identifier_hex="",
        identifier=None,
        prompt_tokens=tokens,
        slo_ttft_ms=100000,
        arrival_time=time.time(),
    )


def make_planner():
    algorithm = Algorithm()
    algorithm.configure({
        "profile": None,
        "slo": {
            "pso_particles": 3,
            "pso_iterations": 2,
            "pso_random_seed": 7,
        },
    })
    return algorithm


class PrefillPSOPlannerTest(unittest.TestCase):
    def test_reference_defaults_and_objective(self):
        algorithm = Algorithm()
        self.assertEqual(algorithm.pso_particles, 30)
        self.assertEqual(algorithm.pso_iterations, 20)
        self.assertEqual((algorithm.w, algorithm.c1, algorithm.c2), (0.7, 1.4, 1.4))

        req = _SchedulableRequest(make_request(1, 100, arrival=90, slo_ms=20000))
        req.deadline = 110.0
        self.assertEqual(calculate_batch_token_goodput([req], 110.0), 100)
        self.assertEqual(calculate_batch_token_goodput([req], 110.1), 0)
        self.assertAlmostEqual(calculate_batch_lateness_penalty([req], 110.5), 0.025)

    def test_plan_fields_inflight_finish_and_seed_reproducibility(self):
        planner = make_planner()
        instance = make_instance(1)
        inflight = [{
            "handle_id": 1,
            "instance_id": 1,
            "metadata": {
                "prompt_tokens": 100,
                "dispatch_group_id": 8,
                "sent_time": 99,
                "dispatch_batch_predicted_finish": 105,
            },
        }]
        kwargs = dict(
            pending=[make_request(1, 200)],
            last_plan={},
            inflight_prefill=inflight,
            instances=[instance],
            now=100.0,
            seed=11,
        )
        first = planner.plan(**kwargs)
        second = planner.plan(**kwargs)
        self.assertEqual(first, second)
        plan = first[1]
        self.assertEqual(plan["instance_id"], 1)
        self.assertEqual(plan["batch_order"], 1)
        self.assertEqual(plan["planned_start"], 105.0)
        self.assertGreater(plan["planned_finish"], 105.0)
        self.assertTrue(plan["ready_to_dispatch"])
        self.assertEqual(plan["planned_batch_order"], 1)

    def test_zero_first_budget_and_sticky_assignment(self):
        planner = make_planner()
        instance = make_instance(1)
        inflight = [{
            "handle_id": 1,
            "instance_id": 1,
            "metadata": {
                "prompt_tokens": 4096,
                "dispatch_group_id": 1,
                "dispatch_batch_predicted_finish": 105,
            },
        }]
        plans = planner.plan([make_request(1, 100)], {}, inflight, [instance], now=100)
        self.assertEqual(plans[1]["batch_order"], 2)
        self.assertEqual(len(plans), 1)

        two_instances = [make_instance(1), make_instance(2)]
        requests = [make_request(10, 100), make_request(11, 100)]
        sticky = planner.plan(
            requests,
            {10: {"instance_id": 2, "batch_order": 1}},
            [],
            two_instances,
            now=100,
            seed=3,
        )
        self.assertEqual(sticky[10]["instance_id"], 2)
        self.assertEqual(sticky[11]["instance_id"], 1)

    def test_4096_exact_zero_and_oversize_boundaries_do_not_drop_requests(self):
        planner = make_planner()

        def sched(tokens, task_id):
            return _SchedulableRequest(make_request(task_id, tokens))

        exact = planner._split_ordered_requests([sched(3000, 1), sched(1096, 2), sched(1, 3)])
        self.assertEqual([[req.prompt_length for req in batch] for batch in exact], [[3000, 1096], [1]])
        zero_budget = planner._split_ordered_requests([sched(100, 1)], first_batch_budget=0)
        self.assertEqual(len(zero_budget), 1)
        oversize = planner._split_ordered_requests([sched(5000, 1), sched(100, 2)])
        self.assertEqual([[req.prompt_length for req in batch] for batch in oversize], [[5000], [100]])


class PrefillDispatcherTest(unittest.IsolatedAsyncioTestCase):
    async def make_dispatcher(self, algorithm="slo_aware_prefill", instance_count=1):
        store = Store()
        instances = [make_instance(index + 1) for index in range(instance_count)]
        for instance in instances:
            await store.add_instance(instance)
        scheduler = Scheduler(store, algorithm, {
            "profile": None,
            "slo": {
                "pso_particles": 3,
                "pso_iterations": 2,
                "pso_random_seed": 7,
            },
        })
        dispatcher = PrefillDispatcher(store, scheduler, 120)
        await dispatcher.start()
        self.addAsyncCleanup(dispatcher.stop)
        return dispatcher, store, instances

    async def wait_planned(self, dispatcher, task_id):
        async def check():
            while True:
                async with dispatcher._lock:
                    entry = dispatcher._pending.get(task_id)
                    if entry is not None and entry.task.batch_order > 0:
                        return
                await asyncio.sleep(0.01)
        await asyncio.wait_for(check(), timeout=2)

    async def test_non_slo_immediate_lease_and_complete(self):
        dispatcher, store, instances = await self.make_dispatcher("round_robin")
        lease = await asyncio.wait_for(dispatcher.submit(make_task(1, 100)), timeout=2)
        self.assertEqual(lease.instance.instance_id, instances[0].instance_id)
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 100)
        self.assertEqual(lease.metadata["dispatch_policy"], "IMMEDIATE")
        await dispatcher.complete(lease)
        await dispatcher.complete(lease)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_slo_idle_then_watermark_dispatch(self):
        dispatcher, store, _ = await self.make_dispatcher()
        first = await asyncio.wait_for(dispatcher.submit(make_task(1, 100)), timeout=2)
        second = await asyncio.wait_for(dispatcher.submit(make_task(2, 100)), timeout=2)
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 200)
        self.assertEqual(second.metadata["dispatch_policy"], "FULL_OR_IDLE_WAIT")
        await dispatcher.complete(first)
        await dispatcher.complete(second)
        self.assertEqual(store.reserved_units_sync(1), 0)

    async def test_busy_non_full_waits_and_completion_wakes_it(self):
        dispatcher, store, _ = await self.make_dispatcher()
        blocker = await asyncio.wait_for(dispatcher.submit(make_task(1, 4096)), timeout=2)
        waiting = asyncio.create_task(dispatcher.submit(make_task(2, 100)))
        await self.wait_planned(dispatcher, 2)
        self.assertFalse(waiting.done())
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 4096)

        await dispatcher.complete(blocker)
        lease = await asyncio.wait_for(waiting, timeout=2)
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 100)
        await dispatcher.complete(lease)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_full_batch_dispatches_even_when_busy(self):
        dispatcher, store, _ = await self.make_dispatcher()
        first = await asyncio.wait_for(dispatcher.submit(make_task(1, 4096)), timeout=2)
        second = await asyncio.wait_for(dispatcher.submit(make_task(2, 4096)), timeout=2)
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 8192)
        await dispatcher.complete(first)
        await dispatcher.complete(second)

    async def test_switch_and_failed_switch_lifecycle(self):
        dispatcher, store, _ = await self.make_dispatcher()
        blocker = await asyncio.wait_for(dispatcher.submit(make_task(1, 4096)), timeout=2)
        waiting = asyncio.create_task(dispatcher.submit(make_task(2, 100)))
        await self.wait_planned(dispatcher, 2)
        with self.assertRaises(RuntimeError):
            await dispatcher.switch("not_a_real_algorithm")
        self.assertFalse(waiting.done())

        result = await dispatcher.switch("round_robin")
        self.assertEqual(result["current"], "round_robin")
        lease = await asyncio.wait_for(waiting, timeout=2)
        self.assertEqual(lease.metadata["dispatch_policy"], "IMMEDIATE")
        await dispatcher.complete(blocker)
        await dispatcher.complete(lease)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_pending_cancel_and_stop_never_leave_reservation(self):
        dispatcher, store, _ = await self.make_dispatcher()
        blocker = await asyncio.wait_for(dispatcher.submit(make_task(1, 4096)), timeout=2)
        waiting = asyncio.create_task(dispatcher.submit(make_task(2, 100)))
        await self.wait_planned(dispatcher, 2)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(store.reserved_units_sync(1, "prefill_inflight"), 4096)

        waiting_after_cancel = asyncio.create_task(dispatcher.submit(make_task(3, 100)))
        await self.wait_planned(dispatcher, 3)
        await dispatcher.stop()
        with self.assertRaises(DispatchError):
            await waiting_after_cancel
        await dispatcher.complete(blocker)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_cancel_at_lease_resolution_releases_inflight(self):
        dispatcher, store, _ = await self.make_dispatcher("round_robin")
        submission = None

        def cancel_before_waiter_result(**kwargs):
            # 模拟账本已登记、lease 已生成，但调用方尚未恢复时发生断流取消。
            lease = DispatchLease(**kwargs)
            submission.cancel()
            return lease

        with patch("gateway.prefill.dispatch.DispatchLease", side_effect=cancel_before_waiter_result):
            submission = asyncio.create_task(dispatcher.submit(make_task(1, 100)))
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(submission, timeout=2)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_all_instances_removed_fails_pending_waiter(self):
        dispatcher, store, _ = await self.make_dispatcher()
        blocker = await asyncio.wait_for(dispatcher.submit(make_task(1, 4096)), timeout=2)
        waiting = asyncio.create_task(dispatcher.submit(make_task(2, 100)))
        await self.wait_planned(dispatcher, 2)

        await store.remove_instance(1)
        dispatcher.notify_instances_changed()
        with self.assertRaises(DispatchError):
            await asyncio.wait_for(waiting, timeout=2)
        await dispatcher.complete(blocker)
        self.assertEqual(store.reservation_details_sync("prefill_inflight"), [])

    async def test_partial_instance_dispatch_decision(self):
        dispatcher, store, instances = await self.make_dispatcher(instance_count=2)
        await dispatcher.stop()
        loop = asyncio.get_running_loop()
        entries = []
        for task_id, instance_id, position in ((1, 1, 0), (2, 2, 1)):
            task = make_task(task_id, 100)
            task.prefill_instance_id = instance_id
            task.batch_order = 1
            task.ready_to_dispatch = True
            task.plan_position = position
            entry = _PendingEntry(task, loop.create_future())
            entries.append(entry)
            dispatcher._pending[task_id] = entry
        store.reserve_instance_sync(1, 4096, kind="prefill_inflight")

        groups = dispatcher._front_dispatch_groups_locked({inst.instance_id: inst for inst in instances})
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0][0].task.task_id, 2)
        for entry in entries:
            entry.waiter.cancel()


if __name__ == "__main__":
    unittest.main()
