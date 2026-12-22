"""系统回归测试：所有策略可运行，且关键指标与已验证快照一致。

快照来源：v4 与 v5 全策略逐字段对齐后锁定的数值（limit=40, qps=4,
网卡共享 750Mbps + processor-sharing）。
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from simulator_v5.controller.joint_controller_instance_simulation import simulate
from simulator_v5.env.metrics import comparison_metrics
from simulator_v5.env.simulator import BanditEnv

MODEL_ROOT = Path(__file__).resolve().parents[1]
DATASET = MODEL_ROOT / "dataset" / "data" / "AzureLLMInferenceTrace_conv_1000_real.csv"
MODEL = MODEL_ROOT / "checkpoints" / "latest.pt"

ALL_POLICIES = (
    "pso_slo", "round_robin", "global_pair_round_robin", "least_load", "max_compute",
    "adaptive_variance", "learned_scorer", "local_pd", "distserve", "distserve_batched",
    "distserve_flat",
)

# limit=40, qps=4, nic 共享 750Mbps/ps，冻结自 v4↔v5 对齐结果
SNAPSHOT = {
    "pso_slo": dict(all_slo=1.0, goodput_tokens_per_second=3528.1209831806723,
                    ttft_p99_ms=3426.440756656257, decode_util_cv=0.4982377083760679),
    "round_robin": dict(all_slo=0.825, goodput_tokens_per_second=1619.893672338021,
                        ttft_p99_ms=6863.676627932498, decode_util_cv=0.5924459474944789),
    "adaptive_variance": dict(all_slo=1.0, goodput_tokens_per_second=3508.4814302427862,
                              ttft_p99_ms=1552.5187479707026, decode_util_cv=0.9232694306977386),
    "learned_scorer": dict(all_slo=1.0, goodput_tokens_per_second=3275.5959514743518,
                           ttft_p99_ms=3913.579311571215, decode_util_cv=0.7644113821427959),
    "distserve": dict(all_slo=0.95, goodput_tokens_per_second=2549.4689211764044,
                      ttft_p99_ms=6374.569887903288, decode_util_cv=0.23836684826199853),
    "distserve_flat": dict(all_slo=0.9, goodput_tokens_per_second=1654.8321528267038,
                           ttft_p99_ms=6375.195270556684, decode_util_cv=0.5185148803132018),
}


def make_args(policy, limit=40):
    return SimpleNamespace(
        dataset=DATASET, limit=limit, qps=4.0, scenario="dynamic", time_scale=None,
        slo_ttft_ms=6000.0, slo_tpot_ms=20.0, slo_e2e_ms=25000.0,
        max_num_batched_tokens=4096, distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=20000.0, cross_bandwidth_mbps=1000.0, compress_factor=1.0,
        local_rtt_ms=0.05, cross_rtt_ms=2.0, enable_nic_sharing=True,
        nic_bandwidth_mbps=750.0, nic_efficiency=1.0, nic_queue="ps",
        policy=policy, model_path=str(MODEL),
        instance_prefill_policy=None, instance_decode_policy=None,
        dataset_pool_limit=None, shuffle_seed=None,
        pool_dropout_prob=0.0, pool_expand_prob=0.0, min_pools_per_side=2,
    )


def _norm(obj):
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


class TestSimulationRegression(unittest.TestCase):

    def _learned_available(self) -> bool:
        """learned_scorer 依赖权重与 torch；缺权重 / 特征版本不匹配时返回 False。"""
        if not MODEL.exists():
            return False
        try:
            simulate(make_args("learned_scorer", limit=1))
            return True
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if "特征版本不匹配" in message or "torch" in message:
                return False
            raise

    def test_all_policies_produce_requests(self):
        for policy in ALL_POLICIES:
            if policy == "learned_scorer" and not self._learned_available():
                continue
            with self.subTest(policy=policy):
                result = simulate(make_args(policy, limit=12))
                self.assertEqual(result["requests"], 12)
                self.assertIn("request_records", result)
                self.assertEqual(len(result["request_records"]), 12)

    def test_bandit_env_matches_simulate(self):
        for policy in ("pso_slo", "distserve"):
            with self.subTest(policy=policy):
                expected = _norm(simulate(make_args(policy, limit=20)))
                env = BanditEnv()
                env.reset(args=make_args(policy, limit=20))
                while not env.done:
                    env.step()
                self.assertEqual(_norm(env.get_result()), expected)

    def test_configurable_instances_per_pool(self):
        args = make_args("pso_slo", limit=5)
        args.instances_per_pool = 4
        env = BanditEnv()
        env.reset(args=args)
        self.assertEqual(len(env.prefill_pools["P1"].instances), 4)
        self.assertEqual(len(env.decode_pools["D1"].instances), 4)
        while not env.done:
            env.step()
        self.assertEqual(env.get_result()["requests"], 5)

    def test_local_policy_stays_intra_machine(self):
        metrics = comparison_metrics(simulate(make_args("local_pd", limit=12)))
        self.assertEqual(metrics["cross_pair_ratio"], 0.0)

    def test_snapshot_metrics(self):
        for policy, expected in SNAPSHOT.items():
            if policy == "learned_scorer" and not self._learned_available():
                continue
            with self.subTest(policy=policy):
                metrics = comparison_metrics(simulate(make_args(policy)))
                self.assertAlmostEqual(metrics["all_slo"], expected["all_slo"], places=9)
                self.assertAlmostEqual(
                    metrics["goodput_tokens_per_second"],
                    expected["goodput_tokens_per_second"], places=6,
                )
                self.assertAlmostEqual(metrics["ttft_p99_ms"], expected["ttft_p99_ms"], places=6)
                self.assertAlmostEqual(
                    metrics["decode_instance_util_cv"], expected["decode_util_cv"], places=6,
                )


if __name__ == "__main__":
    unittest.main()
