"""Prefill SLO-margin 方案测试：队列余量推演 + 选择器行为。"""
import unittest
from types import SimpleNamespace

from simulator_v5.gateway.prefill import slo_margin
from simulator_v5.instance.execution.prefill_engine import PrefillInstanceState


class FakeProfile:
    """每 token 0.1ms 的线性 prefill 时延。"""

    def predict_ms(self, tokens: int) -> float:
        return float(tokens) * 0.1


class TestCandidateEvaluation(unittest.TestCase):
    def _instance(self) -> PrefillInstanceState:
        return PrefillInstanceState("P1-P1", FakeProfile(), max_num_batched_tokens=100)

    def test_empty_queue(self):
        inst = self._instance()
        ev = inst.candidate_evaluation(arrival_ms=0.0, prompt_tokens=50, slo_ttft_ms=1000.0)
        self.assertEqual(ev["violation_count"], 0)
        self.assertAlmostEqual(ev["min_margin"], 995.0)

    def test_queue_batching_and_margin(self):
        inst = self._instance()
        inst.enqueue("a", 0.0, 60)
        inst.enqueue("b", 0.0, 60)
        # 第 1 批 100 token（a 60 + b 40）→ 10ms，a 完成；
        # 第 2 批 70 token（b 20 + new 50）→ 7ms，b 与 new 在 17ms 完成。
        ev = inst.candidate_evaluation(arrival_ms=0.0, prompt_tokens=50, slo_ttft_ms=1000.0)
        self.assertEqual(ev["violation_count"], 0)
        self.assertAlmostEqual(ev["min_margin"], 983.0)

    def test_violations_when_deadline_tight(self):
        inst = self._instance()
        inst.enqueue("a", 0.0, 60)
        inst.enqueue("b", 0.0, 60)
        ev = inst.candidate_evaluation(arrival_ms=0.0, prompt_tokens=50, slo_ttft_ms=15.0)
        # a 在 10ms 完成（余量 5）；b 与 new 在 17ms 完成（余量 -2）
        self.assertEqual(ev["violation_count"], 2)
        self.assertAlmostEqual(ev["min_margin"], -2.0)


class TestSelector(unittest.TestCase):
    @staticmethod
    def _fake(name, margin, violations, queue_len):
        inst = SimpleNamespace(
            instance_id=name,
            queue=[None] * queue_len,
            candidate_evaluation=lambda *args, **kwargs: {
                "violation_count": violations, "min_margin": margin,
            },
        )
        return inst

    def test_prefers_safe_and_largest_margin(self):
        a = self._fake("a", 100.0, 0, 3)
        b = self._fake("b", 300.0, 0, 5)
        c = self._fake("c", -10.0, 2, 1)
        target, _ = slo_margin.select([a, b, c], 0.0, 10, 1000.0, 0)
        self.assertIs(target, b)

    def test_break_tie_by_shortest_queue(self):
        a = self._fake("a", 100.0, 0, 5)
        b = self._fake("b", 100.0, 0, 2)
        target, _ = slo_margin.select([a, b], 0.0, 10, 1000.0, 0)
        self.assertIs(target, b)

    def test_fallback_minimizes_violations(self):
        a = self._fake("a", -50.0, 3, 1)
        b = self._fake("b", -10.0, 1, 4)
        target, _ = slo_margin.select([a, b], 0.0, 10, 1000.0, 0)
        self.assertIs(target, b)


if __name__ == "__main__":
    unittest.main()
