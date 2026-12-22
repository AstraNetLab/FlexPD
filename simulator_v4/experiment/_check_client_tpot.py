"""临时校验：按实机口径复算 TTFT（含 KV + 首 token）与 TPOT（后续 token）。"""
import os
import sys

sys.path.insert(0, r"E:\FILES\SDN\MyProject\FlexPD2\FlexPD")
os.chdir(r"E:\FILES\SDN\MyProject\FlexPD2\FlexPD")

from simulator_v4.experiment.run_qps_scan import DEFAULT_MODEL, build_args
from simulator_v4.controller.joint_controller_instance_simulation import simulate

POLICIES = [
    ("ddqn_rr", "learned_scorer"),
    ("full_rr", "round_robin"),
    ("distserve", "distserve"),
]
ROUNDS = 3


def run(qps: float) -> None:
    print("=" * 118)
    print(f"QPS={qps:g}  rounds={ROUNDS}  （client_ttft = prefill + KV + 首 token；client_tpot = 后续 token 平均）")
    for name, policy in POLICIES:
        s = {k: 0.0 for k in ("sim_gp", "cli_gp", "sim_slo", "cli_slo", "ttft_fail", "tpot_fail")}
        s["n"] = 0.0
        for seed in range(ROUNDS):
            result = simulate(build_args(qps, 1000, seed, policy, DEFAULT_MODEL))
            recs = result["request_records"]
            duration = (max(r["decode_done_ms"] for r in recs) - min(r["arrival_ms"] for r in recs)) / 1000.0
            sim_ok = [r for r in recs if r["ttft_met"] and r["tpot_met"]]
            cli_ok = []
            for r in recs:
                n = r["response_tokens"]
                first_step = r["tpot_ms"]
                client_ttft = (r["kv_done_ms"] - r["arrival_ms"]) + first_step
                rest = max(0.0, r["decode_done_ms"] - r["kv_done_ms"] - first_step)
                client_tpot = rest / (n - 1) if n > 1 else 0.0
                if client_ttft > 6000.0:
                    s["ttft_fail"] += 1
                elif client_tpot > 20.0:
                    s["tpot_fail"] += 1
                if client_ttft <= 6000.0 and client_tpot <= 20.0:
                    cli_ok.append(r)
            s["sim_gp"] += sum(r["prompt_tokens"] + r["response_tokens"] for r in sim_ok) / duration
            s["cli_gp"] += sum(r["prompt_tokens"] + r["response_tokens"] for r in cli_ok) / duration
            s["sim_slo"] += len(sim_ok) / len(recs)
            s["cli_slo"] += len(cli_ok) / len(recs)
            s["n"] += len(recs)
        k = ROUNDS
        print(
            f"{name:<10} sim_gp={s['sim_gp']/k:8.0f}  client_gp={s['cli_gp']/k:8.0f}  "
            f"sim_slo={s['sim_slo']/k:.3f}  client_slo={s['cli_slo']/k:.3f}  "
            f"ttft_fail={s['ttft_fail']/s['n']:.3f}  tpot_fail={s['tpot_fail']/s['n']:.3f}"
        )


if __name__ == "__main__":
    for q in (4.0, 5.0):
        run(q)
