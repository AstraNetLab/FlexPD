"""BanditEnv 单元测试：reset / step / clone / deepcopy 安全。"""
import sys
import types
import unittest
from types import SimpleNamespace

# ---- sklearn stub（兼容无 sklearn 环境） ----
class _Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__.update(s)

for _m in [
    "sklearn", "sklearn.linear_model", "sklearn.linear_model._base",
    "sklearn.linear_model._stochastic_gradient", "sklearn.preprocessing",
    "sklearn.preprocessing._data", "sklearn.utils", "sklearn.utils._joblib",
]:
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["sklearn.linear_model._base"].LinearRegression = _Stub
sys.modules["sklearn.preprocessing._data"].StandardScaler = _Stub
sys.modules["sklearn.linear_model._stochastic_gradient"].SGDRegressor = _Stub
# ----

from simulator_v5.env.simulator import PAIRS
from simulator_v5.env.topology import DEFAULT_DATASET
from simulator_v5.rl.env_adapter import BanditEnv


def make_args(policy="round_robin", limit=50, qps=50):
    return SimpleNamespace(
        dataset=DEFAULT_DATASET, limit=limit, qps=qps, scenario="dynamic",
        time_scale=None, slo_ttft_ms=3000.0, slo_tpot_ms=40.0, slo_e2e_ms=21500.0,
        max_num_batched_tokens=4096, distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=20000.0, cross_bandwidth_mbps=1000.0, compress_factor=1.0,
        policy=policy,
    )


class TestBanditEnv(unittest.TestCase):

    def test_reset_shapes(self):
        env = BanditEnv()
        obs = env.reset(args=make_args())
        self.assertEqual(obs.state.shape, (7,))
        self.assertEqual(obs.pair_feats.shape, (len(PAIRS), 6))
        self.assertEqual(obs.mask.shape, (len(PAIRS),))
        self.assertTrue(obs.mask.all())
        self.assertEqual(len(obs.pair_names), len(PAIRS))

    def test_step_runs_to_completion(self):
        env = BanditEnv()
        env.reset(args=make_args(limit=20))
        steps = 0
        while not env.done:
            result = env.step()
            steps += 1
            self.assertIsInstance(result.completed, list)
        result = env.get_result()
        self.assertEqual(result["requests"], 20)
        self.assertGreater(steps, 0)

    def test_deepcopy_safe(self):
        env = BanditEnv()
        env.reset(args=make_args(limit=10))
        clone = env.clone()
        self.assertIsNot(clone, env)
        self.assertIsNot(clone.prefill_pools, env.prefill_pools)
        self.assertIsNot(clone.events, env.events)
        # 修改 clone 不影响原 env
        clone._rr_index = 999
        self.assertEqual(env._rr_index, 0)

    def test_clone_independence(self):
        """clone 后在 clone 上 step 不影响原 env。"""
        env = BanditEnv()
        env.reset(args=make_args(limit=30))
        clone = env.clone()
        before_events = len(env.events)
        for _ in range(5):
            if clone.done:
                break
            clone.step()
        # 原 env 的事件堆与完成状态都不应被 clone 的推进改变
        self.assertEqual(len(env.events), before_events)
        self.assertFalse(env.done)

    def test_all_policies_run(self):
        for policy in ("pso_slo", "round_robin", "least_load", "max_compute",
                       "adaptive_variance", "global_pair_round_robin",
                       "distserve_batched", "distserve", "distserve_flat"):
            with self.subTest(policy=policy):
                env = BanditEnv()
                env.reset(args=make_args(policy=policy, limit=20))
                while not env.done:
                    env.step()
                result = env.get_result()
                self.assertEqual(result["requests"], 20)

    def test_pair_feats_in_range(self):
        env = BanditEnv()
        obs = env.reset(args=make_args())
        # v7 的 7 维 state 与 6 维 pair 特征全部落在 [0, 1] 附近
        self.assertTrue((obs.state >= -1.0).all() and (obs.state <= 1.0).all())
        feats = obs.pair_feats
        self.assertTrue((feats >= 0.0).all() and (feats <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
