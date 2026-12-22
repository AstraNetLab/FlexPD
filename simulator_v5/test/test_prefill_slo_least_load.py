"""Prefill SLO 准入 + least-load 选择器测试。"""
import unittest
from types import SimpleNamespace

from simulator_v5.gateway.prefill import slo_least_load


def _inst(name, throughput, margin, violations, queue_len=0):
    return SimpleNamespace(
        instance_id=name,
        prompt_throughput=throughput,
        queue=[None] * queue_len,
        candidate_evaluation=lambda *args, **kwargs: {
            "violation_count": violations, "min_margin": margin,
        },
    )


class TestSloLeastLoad(unittest.TestCase):
    def test_safe_set_prefers_idle_instance(self):
        busy = _inst("a", throughput=50.0, margin=100.0, violations=0)
        idle = _inst("b", throughput=10.0, margin=200.0, violations=0)
        unsafe = _inst("c", throughput=0.0, margin=-5.0, violations=2)
        target, _ = slo_least_load.select([busy, idle, unsafe], 0.0, 10, 1000.0, 0)
        self.assertIs(target, idle)

    def test_avoids_unsafe_even_if_idlest(self):
        busy = _inst("a", throughput=80.0, margin=10.0, violations=0)
        unsafe = _inst("b", throughput=0.0, margin=-1.0, violations=1)
        target, _ = slo_least_load.select([busy, unsafe], 0.0, 10, 1000.0, 0)
        self.assertIs(target, busy)

    def test_all_unsafe_minimizes_violations(self):
        worse = _inst("a", throughput=0.0, margin=-100.0, violations=3)
        better = _inst("b", throughput=99.0, margin=-10.0, violations=1)
        target, _ = slo_least_load.select([worse, better], 0.0, 10, 1000.0, 0)
        self.assertIs(target, better)

    def test_safe_tie_on_throughput_prefers_larger_margin(self):
        small = _inst("a", throughput=10.0, margin=100.0, violations=0)
        large = _inst("b", throughput=10.0, margin=300.0, violations=0)
        target, _ = slo_least_load.select([small, large], 0.0, 10, 1000.0, 0)
        self.assertIs(target, large)


if __name__ == "__main__":
    unittest.main()
