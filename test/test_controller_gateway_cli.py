"""验证控制器 CLI 可解析并下发“切换二级网关调度策略”指令。

两部分：
  1. common.cmd.parse_command 对 show/switch gateway 的纯解析（不发网）。
  2. controller.ControllerService 的 cli_switch_gateway / cli_gateway_status
     在 mock 掉 _gw_request 后的聚合逻辑（不真实发网）。
"""
import unittest
from unittest.mock import patch

from common.cmd import CommandError, parse_command
from controller import ControllerService
from controller.store.pool_info import PoolType


class FakePool:
    def __init__(self, pool_id, ip, port, pool_type):
        self.pool_id = pool_id
        self.ip = ip
        self.port = port
        self.pool_type = pool_type


class FakeStore:
    def __init__(self, pools):
        self._pools = pools

    async def get_pools_by_type(self, pt):
        return [p for p in self._pools if p.pool_type == pt]

    async def get_all_pools(self):
        return list(self._pools)


def _make_pools():
    return [
        FakePool(1, "10.0.0.1", 8001, PoolType.PREFILL),
        FakePool(2, "10.0.0.2", 8002, PoolType.PREFILL),
        FakePool(3, "10.0.0.3", 8003, PoolType.DECODE),
    ]


class GatewayCliParseTest(unittest.TestCase):
    def test_show_gateway_forms(self):
        cmd = parse_command("show gateway")
        self.assertEqual(cmd.action, "show_gateway")
        self.assertIsNone(cmd.target)

        cmd = parse_command("show gateway -t prefill")
        self.assertEqual(cmd.action, "show_gateway")
        self.assertEqual(cmd.target, "prefill")

        cmd = parse_command("show gateway decode")
        self.assertEqual(cmd.action, "show_gateway")
        self.assertEqual(cmd.target, "decode")

        cmd = parse_command("show gateway -t both")
        self.assertEqual(cmd.action, "show_gateway")
        self.assertIsNone(cmd.target)

    def test_switch_gateway_both_forms(self):
        cmd = parse_command("switch gateway -t both -a slo_balance")
        self.assertEqual(cmd.action, "switch_gateway")
        self.assertEqual(cmd.target, "both")
        self.assertEqual(cmd.name, "slo_balance")

        cmd = parse_command("switch gateway -b slo_balance -p 3")
        self.assertEqual(cmd.action, "switch_gateway")
        self.assertEqual(cmd.target, "both")
        self.assertEqual(cmd.name, "slo_balance")
        self.assertEqual(cmd.pool_id, 3)

    def test_switch_gateway_flag_form(self):
        cmd = parse_command("switch gateway -t prefill -a jsq")
        self.assertEqual(cmd.action, "switch_gateway")
        self.assertEqual(cmd.target, "prefill")
        self.assertEqual(cmd.name, "jsq")
        self.assertIsNone(cmd.pool_id)

    def test_switch_gateway_positional_form_with_pool_id(self):
        cmd = parse_command("switch gateway decode slo_aware_decode -p 3")
        self.assertEqual(cmd.action, "switch_gateway")
        self.assertEqual(cmd.target, "decode")
        self.assertEqual(cmd.name, "slo_aware_decode")
        self.assertEqual(cmd.pool_id, 3)

    def test_switch_gateway_invalid(self):
        with self.assertRaises(CommandError):
            parse_command("switch gateway -t prefill")          # 缺算法
        with self.assertRaises(CommandError):
            parse_command("switch gateway bad jsq")             # 非法类型
        with self.assertRaises(CommandError):
            parse_command("switch gateway -t prefill -a jsq -p x")  # pool_id 非整数
        with self.assertRaises(CommandError):
            parse_command("switch gateway -b slo_balance -a jsq")   # -b 与 -a 冲突
        with self.assertRaises(CommandError):
            parse_command("show gateway -t gpu")                # 非法类型

    def test_help_history_clear_aliases(self):
        self.assertEqual(parse_command("help").action, "help")
        self.assertEqual(parse_command("?").action, "help")
        self.assertEqual(parse_command("history").action, "history")
        self.assertEqual(parse_command("cls").action, "clear")


class GatewaySwitchLogicTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        ControllerService.app.state.store = FakeStore(_make_pools())
        self.calls = []

        async def fake_request(url, method="GET", payload=None, timeout=None):
            self.calls.append((url, method, payload))
            if "8003" in url:
                # decode 网关模拟失败
                return False, 500, "boom"
            return True, 200, {"current": "jsq", "generation": 7}

        self._patch = patch.object(ControllerService, "_gw_request", side_effect=fake_request)
        self._patch.start()

    async def asyncTearDown(self):
        self._patch.stop()

    async def test_switch_only_target_type_pools(self):
        snap = await ControllerService.cli_switch_gateway("prefill", "jsq")
        self.assertEqual(snap["pool_type"], "prefill")
        self.assertEqual(snap["algorithm"], "jsq")
        self.assertEqual(len(snap["results"]), 2)
        urls = {c[0] for c in self.calls}
        self.assertIn("http://10.0.0.1:8001/scheduler/switch", urls)
        self.assertIn("http://10.0.0.2:8002/scheduler/switch", urls)
        self.assertNotIn("http://10.0.0.3:8003/scheduler/switch", urls)
        for c in self.calls:
            self.assertEqual(c[1], "POST")
            self.assertEqual(c[2], {"algorithm": "jsq"})

    async def test_switch_specific_pool_id(self):
        snap = await ControllerService.cli_switch_gateway("prefill", "jsq", pool_id=2)
        self.assertEqual(len(snap["results"]), 1)
        self.assertEqual(snap["results"][0]["pool_id"], 2)
        self.assertEqual(self.calls[0][0], "http://10.0.0.2:8002/scheduler/switch")

    async def test_switch_both_bundle_maps_each_side(self):
        snap = await ControllerService.cli_switch_gateway("both", "slo_balance")
        self.assertEqual(snap["pool_type"], "both")
        self.assertEqual(snap["mapping"], {
            "prefill": "slo_balance", "decode": "slo_aware_decode",
        })
        payload_by_url = {c[0]: c[2] for c in self.calls}
        self.assertEqual(
            payload_by_url["http://10.0.0.1:8001/scheduler/switch"],
            {"algorithm": "slo_balance"},
        )
        self.assertEqual(
            payload_by_url["http://10.0.0.3:8003/scheduler/switch"],
            {"algorithm": "slo_aware_decode"},
        )
        types = {r["pool_id"]: r["pool_type"] for r in snap["results"]}
        self.assertEqual(types, {1: "prefill", 2: "prefill", 3: "decode"})

    async def test_switch_both_requires_bundle(self):
        with self.assertRaises(ValueError):
            await ControllerService.cli_switch_gateway("both", "jsq")

    async def test_status_covers_all_pools_and_tolerates_failure(self):
        # 失败的网关不应抛异常，而是以 ok=False 出现在结果里
        snap = await ControllerService.cli_gateway_status()
        self.assertIsNone(snap["pool_type"])
        self.assertEqual(len(snap["results"]), 3)
        by_id = {r["pool_id"]: r for r in snap["results"]}
        self.assertTrue(by_id[1]["ok"])
        self.assertFalse(by_id[3]["ok"])

    async def test_invalid_pool_type_raises(self):
        with self.assertRaises(ValueError):
            await ControllerService.cli_switch_gateway("gpu", "jsq")


if __name__ == "__main__":
    unittest.main()
