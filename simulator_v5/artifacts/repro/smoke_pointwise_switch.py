"""验证主系统热切换：Scheduler.switch('pointwise', cfg) 能加载真实 checkpoint 并完成一次调度。"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from controller.SchedulerService import Scheduler
from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState


class FakeIdent:
    def decode_input_tokens(self):
        return 900

    def effective_output_tokens(self, default):
        return 180

    def __str__(self):
        return "hot-switch-ident"


class FakeTask:
    task_id = 1
    user_ip = "127.0.0.1"
    identifier_hex = "cafe"
    identifier = FakeIdent()


def mk(pid, t, flops, mem_bw, load, ip):
    return PoolInfo(pid, t, ip, 8000, 2, flops, mem_bw, load, 0.05, "qwen2.5-7b",
                    1, 0.0, 900.0, machine_id=ip, max_nic_bandwidth=1000.0,
                    max_prompt_throughput=12750.0, max_decode_req_num=128,
                    pcie_tx_mbps=20000.0, pcie_rx_mbps=20000.0,
                    pcie_available_mbps=18000.0)


class Store:
    async def get_pools_by_type(self, t):
        if t == PoolType.PREFILL:
            return [mk(1, t, 209.6, 3584, 0.2, "10.0.0.1"),
                    mk(2, t, 104.8, 1792, 0.6, "10.0.0.2")]
        return [mk(201, t, 209.6, 3584, 0.3, "10.0.0.1"),
                mk(202, t, 104.8, 1792, 0.5, "10.0.0.2")]

    async def get_all_network_states(self):
        out = {}
        for p in (1, 2):
            for d in (201, 202):
                same = (p == 1 and d == 201) or (p == 2 and d == 202)
                out[(p, d)] = PoolNetworkState(p, d, 18000.0 if same else 700.0,
                                               0.05 if same else 1.5,
                                               20000.0 if same else 750.0, same,
                                               18000.0 if same else 0.0, 0.05)
        return out


async def main():
    store = Store()
    sch = Scheduler(store, "round_robin")
    cfg = {
        "checkpoint_path": "simulator_v5/checkpoints_pointwise/seed777.pt",
        "device": "cpu", "topk": 1, "fallback_algorithm": "pso_direct",
        "log_enabled": True,
        "log_path": "simulator_v5/result/pointwise_hotswitch.jsonl",
        "log_every_n": 1,
    }
    st = await sch.switch("pointwise", cfg)
    print("switched ->", st["name"], "| topk =", st["applied_config"]["topk"])

    p, d = await sch.schedule(FakeTask())
    print(f"schedule -> P{p.pool_id} / D{d.pool_id}")

    # 同名重载（改 topk）不应崩溃
    cfg2 = dict(cfg, topk=2)
    st2 = await sch.switch("pointwise", cfg2)
    print("reload  ->", st2["name"], "| topk =", st2["applied_config"]["topk"])
    p2, d2 = await sch.schedule(FakeTask())
    print(f"schedule -> P{p2.pool_id} / D{d2.pool_id}")

    await sch.shutdown()
    log = Path("simulator_v5/result/pointwise_hotswitch.jsonl")
    print("log lines:", len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0)


if __name__ == "__main__":
    asyncio.run(main())
