"""Prefill SLO balance（TTFT 预测 + least-load）选择器测试。"""
import unittest
from types import SimpleNamespace

from simulator_v5.gateway.prefill import slo_balance


def _inst(name, throughput, finish_ms):
    return SimpleNamespace(
        instance_id=name,
        prompt_throughput=throughput,
        estimate_completion_ms=lambda arrival_ms, prompt_tokens: finish_ms,
    )


class TestPrefillSloBalance(unittest.TestCase):
    def test_safe_set_prefers_least_load(self):
        busy = _inst("a", throughput=50.0, finish_ms=500.0)
        idle = _inst("b", throughput=10.0, finish_ms=1500.0)
        target, _ = slo_balance.select([busy, idle], 0.0, 10, 2000.0, 0)
        self.assertIs(target, idle)

    def test_predicted_miss_is_deprioritized(self):
        idle_but_miss = _inst("a", throughput=0.0, finish_ms=2500.0)
        safe = _inst("b", throughput=80.0, finish_ms=1000.0)
        target, _ = slo_balance.select([idle_but_miss, safe], 0.0, 10, 2000.0, 0)
        self.assertIs(target, safe)

    def test_all_miss_falls_back_to_least_load(self):
        idler = _inst("a", throughput=0.0, finish_ms=3000.0)
        busier = _inst("b", throughput=200.0, finish_ms=2500.0)
        target, _ = slo_balance.select([idler, busier], 0.0, 10, 2000.0, 0)
        self.assertIs(target, idler)

    def test_safe_tie_falls_back_to_instance_id(self):
        late = _inst("a", throughput=10.0, finish_ms=1500.0)
        early = _inst("b", throughput=10.0, finish_ms=800.0)
        target, _ = slo_balance.select([late, early], 0.0, 10, 2000.0, 0)
        self.assertIs(target, late)

    def test_minority_safe_falls_back_to_least_load(self):
        idle_but_miss = _inst("a", throughput=0.0, finish_ms=2500.0)
        busy_but_miss = _inst("b", throughput=30.0, finish_ms=2200.0)
        safe_but_busy = _inst("c", throughput=80.0, finish_ms=1000.0)
        target, _ = slo_balance.select(
            [idle_but_miss, busy_but_miss, safe_but_busy], 0.0, 10, 2000.0, 0,
        )
        self.assertIs(target, idle_but_miss)


if __name__ == "__main__":
    unittest.main()
