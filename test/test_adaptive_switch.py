import unittest

from common.scheduling.adaptive import (
    AdaptiveSwitchController,
    build_adaptive_controller,
)


class FakeDispatcher:
    """模拟网关 dispatcher：提供 async switch 与 current_algorithm。"""

    def __init__(self, current="round_robin", fail=False):
        self.current_algorithm = current
        self.fail = fail
        self.calls = []

    async def switch(self, name):
        self.calls.append(name)
        if self.fail:
            raise RuntimeError("switch boom")
        self.current_algorithm = name
        return {"current_algorithm": name}


def build(switcher, **overrides):
    params = {
        "base_algorithm": "round_robin",
        "optimized_algorithm": "slo_aware_prefill",
        "enabled": True,
        "window_size": 20,
        "min_samples": 10,
        "violation_threshold": 0.1,
        "recovery_threshold": 0.05,
        "min_interval_s": 5.0,
    }
    params.update(overrides)
    return AdaptiveSwitchController(switcher, **params)


def feed_samples(controller, count, violated, slo=500.0):
    """连续喂入 count 个样本，返回最后一次 feed 的判定结果。"""
    result = None
    for _ in range(count):
        ttft = slo + 100.0 if violated else slo - 100.0
        result = controller.feed(ttft, slo)
    return result


class AdaptiveSwitchDecisionTest(unittest.TestCase):
    def test_disabled_by_default_never_switches(self):
        controller = build(FakeDispatcher(), enabled=False)
        self.assertIsNone(feed_samples(controller, 30, True))
        self.assertFalse(controller.enabled)

    def test_insufficient_samples_do_not_switch(self):
        controller = build(FakeDispatcher())
        self.assertIsNone(feed_samples(controller, 9, True))
        self.assertEqual(feed_samples(controller, 1, True), "slo_aware_prefill")

    def test_high_violation_selects_optimized(self):
        controller = build(FakeDispatcher())
        self.assertEqual(feed_samples(controller, 20, True), "slo_aware_prefill")

    def test_low_violation_selects_base(self):
        controller = build(FakeDispatcher(current="slo_aware_prefill"))
        self.assertEqual(feed_samples(controller, 20, False), "round_robin")

    def test_dead_zone_does_not_switch_either_way(self):
        # 违规率恰好 0.1：既不高于 violation_threshold，也不低于 recovery_threshold
        controller = build(FakeDispatcher())
        feed_samples(controller, 9, False)
        self.assertIsNone(feed_samples(controller, 1, True))

        controller = build(FakeDispatcher(current="slo_aware_prefill"))
        feed_samples(controller, 9, False)
        self.assertIsNone(feed_samples(controller, 1, True))

    def test_manual_third_party_algorithm_is_not_touched(self):
        controller = build(FakeDispatcher(current="jsq"))
        self.assertIsNone(feed_samples(controller, 30, True))
        self.assertIsNone(feed_samples(controller, 30, False))

    def test_invalid_samples_are_ignored(self):
        controller = build(FakeDispatcher())
        self.assertIsNone(controller.feed(float("nan"), 500))
        self.assertIsNone(controller.feed(100, 0))
        self.assertIsNone(controller.feed("bad", 500))
        self.assertEqual(controller.status()["window"]["size"], 0)

    def test_same_base_and_optimized_disables_controller(self):
        controller = build(
            FakeDispatcher(),
            base_algorithm="slo_aware_prefill",
            optimized_algorithm="slo_aware_prefill",
        )
        self.assertFalse(controller.enabled)
        self.assertIsNone(feed_samples(controller, 30, True))

    def test_invalid_recovery_threshold_is_normalized(self):
        controller = build(
            FakeDispatcher(),
            violation_threshold=0.1,
            recovery_threshold=0.2,
        )
        self.assertEqual(controller.recovery_threshold, 0.05)

    def test_status_exposes_window_thresholds_and_history(self):
        controller = build(FakeDispatcher())
        feed_samples(controller, 12, True)
        status = controller.status()
        self.assertTrue(status["enabled"])
        self.assertEqual(status["current_algorithm"], "round_robin")
        self.assertEqual(status["window"]["size"], 12)
        self.assertEqual(status["window"]["violations"], 12)
        self.assertAlmostEqual(status["window"]["violation_rate"], 1.0)
        self.assertEqual(status["thresholds"]["violation"], 0.1)
        self.assertEqual(status["thresholds"]["recovery"], 0.05)
        self.assertEqual(status["total_samples"], 12)


class AdaptiveSwitchApplyTest(unittest.IsolatedAsyncioTestCase):
    async def test_apply_switches_and_clears_window(self):
        dispatcher = FakeDispatcher()
        controller = build(dispatcher)
        target = feed_samples(controller, 20, True)
        self.assertEqual(target, "slo_aware_prefill")

        self.assertTrue(await controller.apply(target))
        self.assertEqual(dispatcher.calls, ["slo_aware_prefill"])
        self.assertEqual(dispatcher.current_algorithm, "slo_aware_prefill")
        # 成功后清空窗口，需重新累计样本
        self.assertEqual(controller.status()["window"]["size"], 0)
        self.assertTrue(controller.status()["history"][-1]["success"])

    async def test_failed_switch_keeps_algorithm_and_records_error(self):
        dispatcher = FakeDispatcher(fail=True)
        controller = build(dispatcher)
        target = feed_samples(controller, 20, True)

        self.assertFalse(await controller.apply(target))
        self.assertEqual(dispatcher.current_algorithm, "round_robin")
        history = controller.status()["history"]
        self.assertEqual(len(history), 1)
        self.assertFalse(history[0]["success"])
        self.assertIn("boom", history[0]["error"])

    async def test_cooldown_blocks_immediate_second_switch(self):
        dispatcher = FakeDispatcher()
        controller = build(dispatcher, min_interval_s=100.0)
        self.assertTrue(await controller.apply(feed_samples(controller, 20, True)))

        # 已切到 optimized，违规率 1.0 本应回切，但冷却期内不触发
        self.assertIsNone(feed_samples(controller, 20, True))
        self.assertEqual(dispatcher.calls, ["slo_aware_prefill"])

    async def test_apply_without_enable_is_noop(self):
        dispatcher = FakeDispatcher()
        controller = build(dispatcher, enabled=False)
        self.assertFalse(await controller.apply("slo_aware_prefill"))
        self.assertEqual(dispatcher.calls, [])

    async def test_set_enabled_clears_window(self):
        controller = build(FakeDispatcher())
        feed_samples(controller, 5, True)
        controller.set_enabled(False)
        self.assertEqual(controller.status()["window"]["size"], 0)
        self.assertIsNone(feed_samples(controller, 20, True))


class BuildFromConfigTest(unittest.TestCase):
    def test_build_from_dict_config_with_defaults(self):
        config = {
            "scheduler": {"default_algorithm": "slo_aware_prefill"},
            "slo": {
                "adaptive_enabled": True,
                "adaptive_base_algorithm": "round_robin",
                "adaptive_optimized_algorithm": "slo_aware_prefill",
                "adaptive_window": 8,
                "adaptive_min_samples": 4,
            },
        }
        controller = build_adaptive_controller(FakeDispatcher(), config)
        self.assertTrue(controller.enabled)
        self.assertEqual(controller.window_size, 8)
        self.assertEqual(controller.min_samples, 4)
        self.assertEqual(controller.violation_threshold, 0.1)
        self.assertEqual(controller.min_interval_s, 5.0)

    def test_build_without_slo_section_is_disabled(self):
        controller = build_adaptive_controller(
            FakeDispatcher(), {"scheduler": {"default_algorithm": "slo_aware_prefill"}}
        )
        self.assertFalse(controller.enabled)


if __name__ == "__main__":
    unittest.main()
