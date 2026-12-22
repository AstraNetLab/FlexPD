"""反事实逐点 / RankNet Pairwise 训练的单元测试。"""
import csv
import importlib.machinery
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

# 与 test_rl_env.py 一致，避免仿真环境的 sklearn 二进制依赖影响纯训练单元测试。
class _Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


for _module in [
    "sklearn", "sklearn.linear_model", "sklearn.linear_model._base",
    "sklearn.linear_model._stochastic_gradient", "sklearn.preprocessing",
    "sklearn.preprocessing._data", "sklearn.utils", "sklearn.utils._joblib",
]:
    _module_obj = sys.modules.setdefault(_module, types.ModuleType(_module))
    if _module_obj.__spec__ is None:
        _module_obj.__spec__ = importlib.machinery.ModuleSpec(_module, loader=None)
sys.modules["sklearn.linear_model._base"].LinearRegression = _Stub
sys.modules["sklearn.preprocessing._data"].StandardScaler = _Stub
sys.modules["sklearn.linear_model._stochastic_gradient"].SGDRegressor = _Stub

from simulator.controller import train_counterfactual as tc
from simulator.controller.pairwise_scorer import load_checkpoint


class TestPreferencePairs(unittest.TestCase):
    def test_pair_direction_mask_and_nonfinite_rewards(self):
        mask = np.array([
            [True, True, True, True],
            [True, True, True, True],
            [True, False, False, True],
        ])
        rewards = np.array([
            [3.0, 1.0, 2.0, np.nan],
            [np.inf, 2.0, -np.inf, 1.0],
            [5.0, 4.0, 3.0, 2.0],
        ])
        left, right, pair_mask, labels = tc._build_preference_pairs(mask, rewards, 1e-6)

        def pairs(row):
            return [
                (int(left[row, p]), int(right[row, p]), float(labels[row, p]))
                for p in np.flatnonzero(pair_mask[row])
            ]

        self.assertEqual(pairs(0), [(0, 1, 1.0), (0, 2, 1.0), (1, 2, 0.0)])
        self.assertEqual(pairs(1), [(1, 3, 1.0)])
        self.assertEqual(pairs(2), [(0, 3, 1.0)])
        self.assertTrue(np.all(left[pair_mask] < right[pair_mask]))

    def test_tie_threshold_boundary_and_all_tied_state(self):
        mask = np.ones((2, 3), dtype=bool)
        rewards = np.array([[0.0, 1.0, 2.0], [4.0, 4.0, 4.0]])
        left, right, pair_mask, labels = tc._build_preference_pairs(mask, rewards, 1.0)
        self.assertEqual(int(pair_mask[0].sum()), 1)
        self.assertEqual((int(left[0, 0]), int(right[0, 0])), (0, 2))
        self.assertEqual(float(labels[0, 0]), 0.0)
        self.assertFalse(pair_mask[1].any())


class TestRankNetComputation(unittest.TestCase):
    def test_loss_and_gradients_are_finite_with_invalid_actions(self):
        q = torch.tensor([
            [1.0, float("-inf"), 2.0, float("-inf")],
            [0.5, float("-inf"), -0.5, 1.0],
        ], requires_grad=True)
        left = torch.tensor([[0, 0], [2, 0]])
        right = torch.tensor([[2, 0], [3, 0]])
        labels = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
        pair_mask = torch.tensor([[True, False], [True, True]])

        logits, preferences = tc._ranknet_terms(q, left, right, labels, pair_mask)
        loss = F.binary_cross_entropy_with_logits(logits, preferences)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(logits.numel()), 3)
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertEqual(float(q.grad[0, 1]), 0.0)
        self.assertEqual(float(q.grad[0, 3]), 0.0)
        self.assertEqual(float(q.grad[1, 1]), 0.0)

        empty = torch.zeros_like(pair_mask)
        empty_logits, empty_labels = tc._ranknet_terms(q, left, right, labels, empty)
        self.assertEqual(empty_logits.numel(), 0)
        self.assertEqual(empty_labels.numel(), 0)

    def test_pairwise_accuracy_and_top1_regret_known_values(self):
        logits = torch.tensor([2.0, -2.0, 0.0, 0.0, 1.0, -1.0])
        labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        correct = tc._pairwise_correct(logits, labels)
        self.assertEqual(correct.tolist(), [True, False, False, False, False, True])
        self.assertAlmostEqual(float(correct.float().mean()), 2.0 / 6.0)

        q = torch.tensor([[0.9, 0.2, 0.8], [5.0, 4.0, 3.0]])
        rewards = torch.tensor([[1.0, 3.0, 2.0], [float("nan"), 2.0, 1.0]])
        valid = torch.tensor([[True, True, True], [False, True, True]])
        regrets, chosen = tc._top1_regret(q, rewards, valid)
        self.assertEqual(chosen.tolist(), [0, 1])
        self.assertEqual(regrets.tolist(), [2.0, 0.0])


class TestOfflineTrainingSmoke(unittest.TestCase):
    @staticmethod
    def _write_dataset(path):
        rng = np.random.default_rng(7)
        n_samples, n_actions = 4, 9
        state = rng.normal(size=(n_samples, 5)).astype(np.float32)
        pair_feats = rng.normal(size=(n_samples, n_actions, 9)).astype(np.float32)
        mask = np.ones((n_samples, n_actions), dtype=bool)
        rewards = np.zeros((n_samples, n_actions), dtype=np.float32)
        rewards[2] = np.arange(n_actions, dtype=np.float32)
        rewards[3] = np.arange(n_actions, dtype=np.float32)[::-1]
        mask[3, 0] = False
        rewards[3, 0] = np.nan
        np.savez_compressed(
            path, state=state, pair_feats=pair_feats, mask=mask,
            rewards=rewards, qps=np.full(n_samples, 200.0, dtype=np.float32),
            reward_mode=np.asarray("legacy"),
        )

    def test_one_epoch_cpu_smoke_for_both_objectives(self):
        eval_result = {"all_slo": 1.0, "goodput": 1.0, "ttft_p99": 0.0, "reward": 0.0}
        test_dir = Path(__file__).resolve().parent
        for objective in ("pointwise", "pairwise"):
            with self.subTest(objective=objective), tempfile.TemporaryDirectory(dir=test_dir) as tmp:
                root = Path(tmp)
                dataset = root / "synthetic.npz"
                self._write_dataset(dataset)
                config = dict(tc.CONFIG)
                config.update({
                    "dataset": str(dataset), "epochs": 1, "batch_size": 1,
                    "hidden": 8, "state_dim": 5, "pair_dim": 9,
                    "eval_limit": 1, "eval_qps": {"main": 200, "low": 100},
                    "eval_every": 1, "eval_episodes": 1, "reward_mode": "legacy",
                    "log_csv": str(root / "train.csv"),
                    "checkpoint_dir": str(root / "checkpoints"),
                    "init_model": None, "seed": 7,
                    "train_objective": objective,
                })
                if objective == "pointwise":
                    # 不显式提供新配置时，仍必须走原逐点目标。
                    config.pop("train_objective")

                real_adam = torch.optim.Adam

                class CountingAdam(real_adam):
                    call_count = 0

                    def step(self, *args, **kwargs):
                        CountingAdam.call_count += 1
                        return super().step(*args, **kwargs)

                with mock.patch.object(tc, "evaluate", return_value=eval_result), \
                        mock.patch.object(torch.optim, "Adam", CountingAdam):
                    checkpoint = tc.train_offline(config, "cpu")

                # 前两个状态全是平局；Pairwise 只能在后两个非空 batch 更新。
                self.assertEqual(CountingAdam.call_count, 4 if objective == "pointwise" else 2)
                self.assertTrue(checkpoint.exists())
                self.assertTrue((checkpoint.parent / "scorer_ep0.pt").exists())
                loaded = load_checkpoint(checkpoint)
                self.assertEqual((loaded.state_dim, loaded.pair_dim, loaded.hidden), (5, 9, 8))
                for parameter in loaded.state_dict().values():
                    self.assertTrue(torch.isfinite(parameter).all())

                with (root / "train.csv").open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    rows = list(reader)
                    self.assertEqual(reader.fieldnames[-4:], [
                        "train_objective", "pair_count", "pairwise_accuracy", "top1_regret",
                    ])
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["train_objective"], objective)
                self.assertGreater(int(rows[0]["pair_count"]), 0)
                self.assertTrue(np.isfinite(float(rows[0]["loss"])))
                self.assertTrue(np.isfinite(float(rows[0]["pairwise_accuracy"])))
                self.assertTrue(np.isfinite(float(rows[0]["top1_regret"])))


if __name__ == "__main__":
    unittest.main()
