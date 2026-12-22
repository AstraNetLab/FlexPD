import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from common.utils.config_loader import Config
import controller.ControllerService as controller_service
from controller.SchedulerService import Scheduler
from controller.scheduler.pairwise import algorithm as pairwise_algorithm
import controller.scheduler.pairwise as pairwise


class DummyStore:
    async def get_pools_by_type(self, pool_type):
        return []

    async def get_all_network_states(self):
        return {}


class BlockingStore(DummyStore):
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def get_pools_by_type(self, pool_type):
        self.started.set()
        await self.release.wait()
        return []


class DummyModel:
    state_dim = 5
    pair_dim = 9

    def __init__(self, name):
        self.name = name

    def to(self, device):
        return self


class SchedulerSwitchTest(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        pairwise.shutdown()

    async def test_switch_common_algorithms(self):
        scheduler = Scheduler(DummyStore(), "round_robin")
        for name in ("least_load", "max_capability", "pso_direct", "round_robin"):
            with self.subTest(name=name):
                status = await scheduler.switch(name)
                self.assertEqual(status["name"], name)
                self.assertEqual(scheduler.name, name)

    async def test_pairwise_same_name_reload_uses_new_model(self):
        scheduler = Scheduler(DummyStore(), "round_robin")
        model_a = DummyModel("A")
        model_b = DummyModel("B")
        with patch("controller.scheduler.pairwise.scorer.load_checkpoint",
                   side_effect=[model_a, model_b]):
            await scheduler.switch("pairwise", {"checkpoint_path": "a.pt", "device": "cpu"})
            self.assertIs(pairwise_algorithm._model, model_a)
            with patch.object(pairwise, "shutdown", wraps=pairwise.shutdown) as shutdown:
                status = await scheduler.switch(
                    "pairwise", {"checkpoint_path": "b.pt", "device": "cpu"}
                )
                shutdown.assert_not_called()

        self.assertIs(pairwise_algorithm._model, model_b)
        self.assertEqual(status["applied_config"]["checkpoint_path"], "b.pt")

    async def test_failed_pairwise_reload_preserves_old_runtime(self):
        scheduler = Scheduler(DummyStore(), "round_robin")
        model_a = DummyModel("A")
        with patch("controller.scheduler.pairwise.scorer.load_checkpoint", return_value=model_a):
            await scheduler.switch("pairwise", {"checkpoint_path": "a.pt", "device": "cpu"})
        old_algorithm = scheduler.algorithm
        old_config = scheduler.applied_config.copy()

        with patch("controller.scheduler.pairwise.scorer.load_checkpoint",
                   side_effect=RuntimeError("bad checkpoint")), \
             patch.object(pairwise, "shutdown", wraps=pairwise.shutdown) as shutdown:
            with self.assertRaisesRegex(RuntimeError, "bad checkpoint"):
                await scheduler.switch("pairwise", {"checkpoint_path": "bad.pt", "device": "cpu"})
            shutdown.assert_not_called()

        self.assertIs(scheduler.algorithm, old_algorithm)
        self.assertIs(pairwise_algorithm._model, model_a)
        self.assertEqual(scheduler.applied_config, old_config)
        self.assertEqual(pairwise_algorithm._config.checkpoint_path, "a.pt")

    async def test_schedule_and_switch_are_mutually_exclusive(self):
        store = BlockingStore()
        scheduler = Scheduler(store, "round_robin")
        schedule_task = asyncio.create_task(scheduler.schedule(object()))
        await asyncio.wait_for(store.started.wait(), timeout=1)

        switch_task = asyncio.create_task(scheduler.switch("least_load"))
        await asyncio.sleep(0)
        self.assertFalse(switch_task.done())

        store.release.set()
        await asyncio.gather(schedule_task, switch_task)
        self.assertEqual(scheduler.name, "least_load")


class ControllerConfigReloadTest(unittest.IsolatedAsyncioTestCase):
    async def test_cli_switch_reloads_yaml_and_uses_requested_algorithm(self):
        calls = []

        async def switch(name, config):
            calls.append((name, config))
            return {"name": name}

        app = controller_service.app
        old_path = getattr(app.state, "config_path", None)
        old_scheduler = getattr(app.state, "scheduler", None)
        fresh = Config({"scheduler": {
            "default_algorithm": "round_robin",
            "pairwise": {"checkpoint_path": "new.pt"},
        }})
        try:
            app.state.config_path = "E:/config/controller.yaml"
            app.state.scheduler = SimpleNamespace(switch=switch)
            with patch.object(controller_service, "load_config", return_value=fresh) as loader:
                await controller_service.cli_switch_scheduler("pairwise")
                loader.assert_called_once_with("E:/config/controller.yaml")
        finally:
            app.state.config_path = old_path
            app.state.scheduler = old_scheduler

        self.assertEqual(calls, [("pairwise", {"checkpoint_path": "new.pt"})])


if __name__ == "__main__":
    unittest.main()
