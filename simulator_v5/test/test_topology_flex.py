"""拓扑自由度测试：每池规格、实例数、算力缩放与容量归一化。

覆盖：
1. 默认 3P3D×2，且容量常量是"每实例"口径（与主系统 gateway 配置一致）；
2. per-pool / 全局实例数覆盖；
3. 负载 = Σ实例负载 / (每实例容量 × 实例数)，与实例数无关——扩容真正增加容量；
4. 自定义规格（flops / 吞吐）改变 rank 与池级容量；
5. speed_factor 等比缩小时延；
6. 拓扑随机化（drop / expand / 实例数候选 / 算力区间）可运行。
"""
import unittest
from dataclasses import replace
from types import SimpleNamespace

from simulator_v5.env.pools import DECODE_POOLS, PREFILL_POOLS
from simulator_v5.env.simulator import BanditEnv, build_prefill_pools
from simulator_v5.env.topology import DEFAULT_DATASET, Topology
from simulator_v5.profile.loader import profile_path
from simulator_v5.profile.prefill_ttft import load_ttft_profile

NOW_MS = 1e9


def make_args(**overrides):
    base = dict(
        dataset=DEFAULT_DATASET, limit=6, qps=4.0, scenario="dynamic", time_scale=None,
        slo_ttft_ms=6000.0, slo_tpot_ms=20.0, slo_e2e_ms=25000.0,
        max_num_batched_tokens=4096, distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=20000.0, cross_bandwidth_mbps=1000.0, compress_factor=1.0,
        local_rtt_ms=0.05, cross_rtt_ms=2.0, enable_nic_sharing=True,
        nic_bandwidth_mbps=750.0, nic_efficiency=1.0, nic_queue="ps",
        policy="pso_slo", instance_prefill_policy=None, instance_decode_policy=None,
        dataset_pool_limit=None, shuffle_seed=None,
        pool_dropout_prob=0.0, pool_expand_prob=0.0, min_pools_per_side=2,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _load_pool_instances(env, p_name="P1", d_name="D1", p_tps=1000.0, d_reqs=10):
    """给实例灌入确定性的瞬时负载，返回 (p_load, d_load)。"""
    for inst in env.prefill_pools[p_name].instances:
        inst.prompt_throughput = p_tps
        inst.available_time_ms = NOW_MS + 1e6
    for inst in env.decode_pools[d_name].instances:
        inst.active = [object()] * d_reqs
        inst.waiting = []
    return (
        env._observation_prefill_loads(NOW_MS)[p_name],
        env._observation_decode_loads()[d_name],
    )


class TestTopologyFreedom(unittest.TestCase):

    def test_default_spec_is_per_instance(self):
        topo = Topology.uniform()
        self.assertEqual(len(topo.prefill_pools), 3)
        self.assertEqual(len(topo.decode_pools), 3)
        # 主系统 gateway 配置是每实例值，池级 = 每实例 × 2
        self.assertAlmostEqual(PREFILL_POOLS["P1"].max_prompt_throughput, 12749.885)
        self.assertAlmostEqual(PREFILL_POOLS["P1"].pool_prompt_throughput, 25499.77)
        self.assertEqual(PREFILL_POOLS["P1"].instances, 2)
        self.assertAlmostEqual(DECODE_POOLS["D1"].max_decode_req_num, 128.0)
        self.assertAlmostEqual(DECODE_POOLS["D1"].pool_decode_req_num, 256.0)

    def test_per_pool_instances(self):
        env = BanditEnv()
        env.reset(args=make_args(
            prefill_instances={"P1": 4}, decode_instances={"D3": 1},
        ))
        self.assertEqual(len(env.prefill_pools["P1"].instances), 4)
        self.assertEqual(len(env.prefill_pools["P2"].instances), 2)
        self.assertEqual(len(env.decode_pools["D3"].instances), 1)
        # 每实例并发上限不随实例数摊薄（容量随实例数增长）
        self.assertEqual(env.decode_pools["D3"].instances[0].max_active, 16)

    def test_global_instances(self):
        env = BanditEnv()
        env.reset(args=make_args(instances_per_pool=3))
        for pool in env.prefill_pools.values():
            self.assertEqual(len(pool.instances), 3)
        for pool in env.decode_pools.values():
            self.assertEqual(len(pool.instances), 3)

    def test_capacity_normalization_scales_with_instances(self):
        """同样每实例负载下，池负载与实例数无关 = 容量真的按实例数扩展。"""
        expected_p = 1000.0 / PREFILL_POOLS["P1"].max_prompt_throughput
        # d_health 的分母是标定有效容量（L2），不是名义理论上限（L1）
        expected_d = 10.0 / DECODE_POOLS["D1"].effective_capacity
        configs = (
            {},
            {"prefill_instances": {"P1": 4}},
            {"decode_instances": {"D1": 4}},
            {"instances_per_pool": 4},
        )
        for cfg in configs:
            with self.subTest(cfg=cfg):
                env = BanditEnv()
                env.reset(args=make_args(**cfg))
                p_load, d_load = _load_pool_instances(env)
                self.assertAlmostEqual(p_load, expected_p, places=9)
                self.assertAlmostEqual(d_load, expected_d, places=9)

    def test_spec_override_changes_rank_and_capacity(self):
        topo = Topology.uniform()
        rank_before = topo.prefill_ranks["P2"]
        topo.set_spec("prefill", "P2", flops=PREFILL_POOLS["P1"].flops)
        self.assertGreater(topo.prefill_ranks["P2"], rank_before)

        cap_before = topo.prefill_pools["P2"].pool_prompt_throughput
        topo.set_instances("prefill", "P2", 4)
        self.assertAlmostEqual(topo.prefill_pools["P2"].pool_prompt_throughput, cap_before * 2)

        topo.set_spec("decode", "D2", mem_bandwidth=DECODE_POOLS["D1"].mem_bandwidth)
        self.assertAlmostEqual(topo.decode_ranks["D2"], topo.decode_ranks["D1"])

    def test_add_remove_scale(self):
        topo = Topology.uniform()
        self.assertTrue(topo.remove("P3"))
        self.assertEqual(len(topo.prefill_pools), 2)

        self.assertTrue(topo.add("prefill", "P3", base_name="P1", instances=3))
        self.assertAlmostEqual(topo.prefill_pools["P3"].flops, PREFILL_POOLS["P1"].flops)
        self.assertEqual(topo.prefill_pools["P3"].instances, 3)

        # 无空槽时追加新槽位（Topology 默认不设上限）
        self.assertTrue(topo.add("prefill", "P5", base_name="P2"))
        self.assertIn("P5", topo.prefill_slots)

        n_before = len(topo.prefill_pools)
        self.assertEqual(topo.scale("prefill", 2), 2)
        self.assertEqual(len(topo.prefill_pools), n_before + 2)
        self.assertEqual(topo.scale("prefill", -1), 1)
        self.assertEqual(len(topo.prefill_pools), n_before + 1)

    def test_slot_cap_enforced(self):
        topo = Topology.uniform()
        topo.max_slots_per_side = 3
        self.assertFalse(topo.add("prefill", "P4", base_name="P1"))
        self.assertEqual(topo.scale("prefill", 1), 0)

    def test_speed_factor_scales_latency(self):
        base = load_ttft_profile(profile_path(PREFILL_POOLS["P1"].machine, "ttft"))
        faster = base.scaled(2.0)
        self.assertAlmostEqual(faster.predict_ms(4096), base.predict_ms(4096) / 2.0, places=6)

        spec = replace(PREFILL_POOLS["P1"], speed_factor=2.0)
        pool = build_prefill_pools(4096, "slo_aware", {"P1": spec})["P1"]
        self.assertAlmostEqual(
            pool.instances[0].profile.predict_ms(4096), base.predict_ms(4096) / 2.0, places=6,
        )

    def test_randomized_topology_runs(self):
        args = make_args(
            pool_dropout_prob=0.34, pool_expand_prob=0.6,
            topology_instance_choices=(1, 2, 4),
            topology_cap_scale_range=(0.5, 2.0),
        )
        env = BanditEnv()
        obs = env.reset(args=args)
        active_pairs = sum(1 for p, d in env.pairs if p and d)
        self.assertEqual(int(obs.mask.sum()), active_pairs)
        for spec in env.prefill_specs.values():
            self.assertIn(spec.instances, (1, 2, 4))
        while not env.done:
            env.step()
        self.assertEqual(env.get_result()["requests"], args.limit)

    def test_sample_produces_drop_and_copy(self):
        saw_drop = saw_copy = False
        for seed in range(20):
            topo = Topology.sample(
                seed=seed, drop_prob=0.34, expand_prob=0.6, min_pools=2,
                instance_choices=(1, 4), cap_scale_range=(1.0, 2.0),
            )
            saw_drop = saw_drop or None in topo.prefill_slots
            saw_copy = saw_copy or any("_copy" in (n or "") for n in topo.prefill_slots)
        self.assertTrue(saw_drop)
        self.assertTrue(saw_copy)


if __name__ == "__main__":
    unittest.main()
