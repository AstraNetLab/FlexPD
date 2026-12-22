"""回归测试：验证 BanditEnv 重构后所有 6 个原有策略正常运行。

对比 all_slo、goodput、ttft_p99_ms、decode_instance_util_cv 四个指标。
"""
import sys
import types
from pathlib import Path

# ---- 注入 sklearn stub（兼容无 sklearn 环境） ----
class _Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): self.__dict__.update(s)

_SKLEARN_MODS = [
    "sklearn", "sklearn.linear_model", "sklearn.linear_model._base",
    "sklearn.linear_model._stochastic_gradient", "sklearn.preprocessing",
    "sklearn.preprocessing._data", "sklearn.utils", "sklearn.utils._joblib",
]
for _m in _SKLEARN_MODS:
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["sklearn.linear_model._base"].LinearRegression = _Stub
sys.modules["sklearn.preprocessing._data"].StandardScaler = _Stub
sys.modules["sklearn.linear_model._stochastic_gradient"].SGDRegressor = _Stub
# ---- stub 结束 ----

from types import SimpleNamespace
from pathlib import Path

# 允许 `python simulator/verify_regression.py` 从仓库根目录直接运行
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator.controller.rl_env import BanditEnv
from simulator.controller.controller_bandwidth_simulation import DEFAULT_DATASET
from simulator.controller.slo_config import SLO_TTFT_MS

POLICIES = ("pso_slo", "round_robin", "least_load", "adaptive_variance", "distserve_batched", "distserve")


def make_args(policy: str) -> SimpleNamespace:
    return SimpleNamespace(
        dataset=DEFAULT_DATASET,
        limit=100,
        qps=50,
        scenario="dynamic",
        time_scale=None,
        slo_ttft_ms=SLO_TTFT_MS,   # 统一在 controller/slo_config.py 中配置
        slo_tpot_ms=40.0,
        slo_e2e_ms=21500.0,
        max_num_batched_tokens=4096,
        distserve_prefill_batch_tokens=2048,
        local_bandwidth_mbps=36000.0,
        cross_bandwidth_mbps=1000.0,
        compress_factor=1.0,
        policy=policy,
    )


def run_policy(policy: str) -> dict:
    env = BanditEnv()
    env.reset(args=make_args(policy))
    while not env.done:
        env.step()
    return env.get_result()


def extract_metrics(result: dict) -> dict:
    from simulator.controller.joint_controller_instance_simulation import comparison_metrics
    m = comparison_metrics(result)
    return {
        "all_slo": m["all_slo"],
        "goodput": m["goodput_requests_per_second"],
        "ttft_p99_ms": m["ttft_p99_ms"],
        "decode_instance_util_cv": m["decode_instance_util_cv"],
    }


def main():
    print(f"{'policy':<20} {'all_slo':>10} {'goodput':>10} {'ttft_p99':>10} {'dec_cv':>10}")
    print("-" * 60)
    all_ok = True
    for policy in POLICIES:
        try:
            result = run_policy(policy)
            metrics = extract_metrics(result)
            print(
                f"{policy:<20} "
                f"{metrics['all_slo']:>10.4f} "
                f"{metrics['goodput']:>10.3f} "
                f"{metrics['ttft_p99_ms']:>10.1f} "
                f"{metrics['decode_instance_util_cv']:>10.4f}"
            )
        except Exception as e:
            all_ok = False
            print(f"{policy:<20} ERROR: {e}")
    print("-" * 60)
    if all_ok:
        print("所有策略运行成功（指标需与重构前人工对比确认一致性）")
    else:
        print("存在失败策略，请检查")
        sys.exit(1)


if __name__ == "__main__":
    main()
