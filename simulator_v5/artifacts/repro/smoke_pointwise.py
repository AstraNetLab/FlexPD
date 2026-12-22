"""本地冒烟：不启动服务，直接跑 pointwise 调度器的一次决策 + 日志。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.scheduler.pointwise import configure, shutdown
from controller.scheduler.pointwise.algorithm import Algorithm
from controller.scheduler.pointwise.config import PointwiseConfig


class FakeIdent:
    def decode_input_tokens(self):
        return 1200

    def effective_output_tokens(self, default):
        return 260

    def __str__(self):
        return "fake-ident"


class FakeTask:
    task_id = 7
    user_ip = "127.0.0.1"
    identifier_hex = "deadbeef"
    identifier = FakeIdent()


def mk_pool(pid, ptype, flops, mem_bw, load, ip):
    return PoolInfo(
        pool_id=pid, pool_type=ptype, ip=ip, port=8000, instance_count=2,
        flops=flops, mem_bw=mem_bw, compute_load=load, nic_load=0.1,
        model_name="qwen2.5-7b", region=1, last_heartbeat=0.0,
        nic_bandwidth=900.0, machine_id=ip,
        max_nic_bandwidth=1000.0, max_prompt_throughput=12750.0,
        max_decode_req_num=128, pcie_tx_mbps=20000.0, pcie_rx_mbps=20000.0,
        gpu_util=30.0, gpu_mem_usage=40.0, pcie_available_mbps=18000.0,
    )


def main():
    ps = [mk_pool(1, PoolType.PREFILL, 209.6, 3584, 0.2, "10.0.0.1"),
          mk_pool(2, PoolType.PREFILL, 104.8, 1792, 0.5, "10.0.0.2"),
          mk_pool(3, PoolType.PREFILL, 35.58, 936, 0.9, "10.0.0.3")]
    ds = [mk_pool(201, PoolType.DECODE, 209.6, 3584, 0.3, "10.0.0.1"),
          mk_pool(202, PoolType.DECODE, 104.8, 1792, 0.4, "10.0.0.2"),
          mk_pool(203, PoolType.DECODE, 35.58, 936, 0.8, "10.0.0.3")]

    nets = {}
    for p in ps:
        for d in ds:
            same = p.ip == d.ip
            nets[(p.pool_id, d.pool_id)] = PoolNetworkState(
                prefill_pool_id=p.pool_id, decode_pool_id=d.pool_id,
                bandwidth=18000.0 if same else 700.0,
                latency=0.05 if same else 1.5,
                max_bandwidth=20000.0 if same else 750.0,
                same_machine=same,
                pcie_bandwidth=18000.0 if same else 0.0,
                pcie_rtt_ms=0.05 if same else 0.0,
            )

    cfg = PointwiseConfig(
        checkpoint_path="simulator_v5/checkpoints_pointwise/seed777.pt",
        device="cpu", topk=2, log_enabled=True,
        log_path="simulator_v5/result/pointwise_smoke.jsonl", log_every_n=1,
    )
    configure(None, cfg)
    algo = Algorithm()
    for _ in range(3):
        p, d = algo.select(ps, ds, nets, FakeTask())
        print(f"chosen P{p.pool_id} -> D{d.pool_id}")
    shutdown()

    path = Path(cfg.log_path)
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    print(f"log lines: {len(lines)}")
    meta = lines[0]
    print("meta:", meta["type"], meta["feature_dim"], meta["feature_names"][:3], "...")
    rec = lines[1]
    print("record keys:", sorted(rec.keys()))
    print("request:", rec["request"], "pools:", len(rec["pools"]["prefill"]), "x",
          len(rec["pools"]["decode"]))
    print("candidates:", len(rec["candidates"]))
    c0 = rec["candidates"][0]
    print("cand0 raw:", [round(v, 3) for v in c0["raw_features"]])
    print("cand0 normalized:", [round(v, 3) for v in c0["normalized_features"]])
    print("cand0 score:", c0["score"], "| chosen:", rec["chosen"])


if __name__ == "__main__":
    main()
