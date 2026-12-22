import copy
import unittest

from common.cmd import (
    CommandError,
    format_pool_table,
    format_scheduler_status,
    parse_command,
)


class CommandParseTest(unittest.TestCase):
    def test_switch_forms(self):
        self.assertEqual(parse_command("switch scheduler -m pairwise").name, "pairwise")
        self.assertEqual(parse_command("switch scheduler least_load").name, "least_load")

    def test_show_pools_precision(self):
        self.assertEqual(parse_command("show pools").precision, 2)
        self.assertEqual(parse_command("show pools --precision 4").precision, 4)
        self.assertEqual(parse_command("show pools --precision 0").precision, 0)
        self.assertEqual(parse_command("show pools --precision 6").precision, 6)

    def test_invalid_commands(self):
        invalid = [
            "switch scheduler -m",
            "show pools --precision -1",
            "show pools --precision 7",
            "show pools --precision abc",
            "show pools --unknown 2",
            "unknown",
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(CommandError):
                parse_command(text)

    def test_empty_command(self):
        self.assertEqual(parse_command("  ").action, "noop")


class CommandFormatTest(unittest.TestCase):
    def setUp(self):
        self.snapshot = {
            "now": 100.0,
            "heartbeat_timeout": 10.0,
            "pools": [{
                "pool_id": 1,
                "pool_type": "prefill",
                "ip": "127.0.0.1",
                "port": 8000,
                "instance_count": 2,
                "compute_load": 0.12345,
                "nic_load": 0.5,
                "nic_bandwidth": 9876.54321,
                "gpu_util": 75.25,
                "gpu_mem_usage": 60.0,
                "model_name": "Qwen2.5-7B-Instruct",
                "last_heartbeat": 95.0,
            }],
        }

    def test_precision_and_original_snapshot(self):
        original = copy.deepcopy(self.snapshot)
        default_table = format_pool_table(self.snapshot)
        precise_table = format_pool_table(self.snapshot, precision=4)
        self.assertIn("0.12", default_table)
        self.assertIn("0.1235", precise_table)
        self.assertIn("9876.5432", precise_table)
        self.assertIn("alive", precise_table)
        self.assertEqual(self.snapshot, original)

    def test_empty_pools(self):
        self.assertEqual(
            format_pool_table({"pools": [], "now": 0, "heartbeat_timeout": 1}),
            "No pools registered.",
        )

    def test_scheduler_status_shows_applied_checkpoint(self):
        text = format_scheduler_status({
            "name": "pairwise",
            "hot_switch_enabled": True,
            "hot_switch_algorithms": ["pairwise"],
            "applied_config": {"checkpoint_path": "models/best.pt", "device": "cpu"},
        })
        self.assertIn("pairwise", text)
        self.assertIn("models/best.pt", text)


if __name__ == "__main__":
    unittest.main()
