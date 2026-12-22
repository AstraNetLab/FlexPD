"""验证独立 distserve.py 的调度状态机与转发辅助函数（不真实发网）。"""
import asyncio
import unittest
from unittest.mock import patch

import distserve
from distserve import (
    ClusterState,
    InstanceState,
    _sum_metric,
    estimate_prompt_tokens,
    modify_for_prefill,
)


def _small_cluster():
    """用 2 个 prefill + 2 个 decode 的小集群构造 ClusterState（不启动指标轮询）。"""
    with patch.object(distserve, "PREFILL_INSTANCES",
                      [("10.0.0.1", 9001, "P1"), ("10.0.0.2", 9002, "P2")]), \
         patch.object(distserve, "DECODE_INSTANCES",
                      [("10.0.0.3", 9003, "D1"), ("10.0.0.4", 9004, "D2")]):
        return ClusterState()


def _mark_all_alive(state):
    for s in list(state.prefill.values()) + list(state.decode.values()):
        s.alive = True


class MetricParseTest(unittest.TestCase):
    def test_plain_and_labeled_lines(self):
        text = (
            "# HELP vllm:generation_tokens Total generation tokens\n"
            "vllm:generation_tokens 100\n"
            'vllm:generation_tokens{model="a"} 50.5\n'
            "vllm:prompt_tokens 999\n"
        )
        self.assertEqual(_sum_metric(text, ("vllm:generation_tokens",)), 150.5)
        self.assertIsNone(_sum_metric(text, ("vllm:nonexistent",)))


class PayloadHelperTest(unittest.TestCase):
    def test_estimate_prompt_tokens_messages(self):
        payload = {"messages": [{"role": "user", "content": "hello world" * 10}]}
        n = estimate_prompt_tokens(payload)
        self.assertGreater(n, 0)
        payload2 = {"messages": [{"role": "user", "content": "a"}]}
        self.assertEqual(estimate_prompt_tokens(payload2), 1)  # 至少 1

    def test_estimate_prompt_tokens_prompt_field(self):
        self.assertEqual(estimate_prompt_tokens({"prompt": "abcdef"}), 2)
        self.assertEqual(estimate_prompt_tokens({}), 1)

    def test_modify_for_prefill(self):
        body = modify_for_prefill({"messages": [{"content": "hi"}], "max_tokens": 512, "stream": True})
        self.assertEqual(body["max_tokens"], 1)
        self.assertFalse(body["stream"])
        self.assertIn("kv_transfer_params", body)
        self.assertTrue(body["kv_transfer_params"]["do_remote_decode"])


class PrefillJSQTest(unittest.IsolatedAsyncioTestCase):
    async def test_picks_min_token_queue(self):
        state = _small_cluster()
        _mark_all_alive(state)
        keys = list(state.prefill.keys())
        state.prefill[keys[0]].inflight_tokens = 100
        state.prefill[keys[1]].inflight_tokens = 50
        chosen = await state.pick_prefill()
        self.assertEqual(chosen.key, keys[1])

    async def test_tie_round_robin_rotates(self):
        state = _small_cluster()
        _mark_all_alive(state)
        keys = list(state.prefill.keys())
        chosen = {await state.pick_prefill() for _ in range(4)}
        # 并列时应轮转覆盖全部候选
        self.assertEqual({s.key for s in chosen}, set(keys))

    async def test_no_alive_returns_none(self):
        state = _small_cluster()
        self.assertIsNone(await state.pick_prefill())

    async def test_token_ledger_balances_under_concurrency(self):
        state = _small_cluster()
        _mark_all_alive(state)

        async def worker():
            inst = await state.pick_prefill()
            self.assertIsNotNone(inst)
            await state.add_prefill_tokens(inst.key, 10)
            await asyncio.sleep(0)
            await state.sub_prefill_tokens(inst.key, 10)

        await asyncio.gather(*[worker() for _ in range(40)])
        total = sum(s.inflight_tokens for s in state.prefill.values())
        self.assertEqual(total, 0)


class DecodeMinThroughputTest(unittest.IsolatedAsyncioTestCase):
    async def test_picks_lowest_gen_tps(self):
        state = _small_cluster()
        _mark_all_alive(state)
        keys = list(state.decode.keys())
        state.decode[keys[0]].gen_tps = 9.0
        state.decode[keys[1]].gen_tps = 2.0
        chosen = await state.pick_decode()
        self.assertEqual(chosen.key, keys[1])

    async def test_tie_breaks_by_active_then_rr(self):
        state = _small_cluster()
        _mark_all_alive(state)
        keys = list(state.decode.keys())
        # gen_tps 相同，active 不同 → 选 active 更小者
        state.decode[keys[0]].gen_tps = 5.0
        state.decode[keys[1]].gen_tps = 5.0
        state.decode[keys[0]].active = 3
        state.decode[keys[1]].active = 1
        self.assertEqual((await state.pick_decode()).key, keys[1])

    async def test_no_gen_tps_falls_back_to_active(self):
        state = _small_cluster()
        _mark_all_alive(state)
        keys = list(state.decode.keys())
        # 两者 gen_tps 均为 None → 退化为按 active 升序
        state.decode[keys[0]].active = 2
        state.decode[keys[1]].active = 0
        self.assertEqual((await state.pick_decode()).key, keys[1])

    async def test_no_alive_returns_none(self):
        state = _small_cluster()
        self.assertIsNone(await state.pick_decode())

    async def test_active_counter_balances(self):
        state = _small_cluster()
        keys = list(state.decode.keys())
        await state.incr_decode_active(keys[0])
        await state.incr_decode_active(keys[0])
        await state.decr_decode_active(keys[0])
        self.assertEqual(state.decode[keys[0]].active, 1)
        # 不会减成负数
        await state.decr_decode_active(keys[0])
        await state.decr_decode_active(keys[0])
        self.assertEqual(state.decode[keys[0]].active, 0)


class SnapshotTest(unittest.IsolatedAsyncioTestCase):
    async def test_snapshot_shape(self):
        state = _small_cluster()
        snap = await state.snapshot()
        self.assertEqual(len(snap["prefill"]), 2)
        self.assertEqual(len(snap["decode"]), 2)
        self.assertIn("inflight_tokens", snap["prefill"][0])
        self.assertIn("gen_tps", snap["decode"][0])


if __name__ == "__main__":
    unittest.main()
