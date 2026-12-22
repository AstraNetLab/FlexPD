"""网关二级调度算法的组合策略。

Controller 的 ``switch gateway -t both -a <bundle>`` 使用该表一次性
同时切换 Prefill 与 Decode 网关，避免两侧算法不配套。

放在 ``common/`` 顶层而不是 ``common.scheduling`` 下：后者的包
``__init__`` 会 eagerly import ``algo_helpers`` → ``profile``，而本地
``profile`` 包会被 stdlib 的 ``profile.py`` 遮蔽（entrypoint 用
``sys.path.append`` 把项目根追加到末尾）。Controller 启动期不应触发
这条链路，因此把这份纯数据常量独立出来。
"""

from __future__ import annotations

from typing import Dict, Optional

# bundle 名 -> {"prefill": 算法模块名, "decode": 算法模块名}
GATEWAY_ALGORITHM_BUNDLES: Dict[str, Dict[str, str]] = {
    "round_robin": {
        "prefill": "round_robin",
        "decode": "round_robin",
    },
    "slo_aware": {
        "prefill": "slo_aware_prefill",
        "decode": "slo_aware_decode",
    },
    "slo_balance": {
        "prefill": "slo_balance",
        "decode": "slo_aware_decode",
    },
}

# 与 gateway/<side>/scheduler/ 下的模块名保持一致，供 CLI 补全使用。
PREFILL_ALGORITHMS = tuple(
    dict.fromkeys(
        ("round_robin", "jsq", "slo_aware_prefill", "slo_balance")
    )
)
DECODE_ALGORITHMS = tuple(
    dict.fromkeys(
        ("round_robin", "lowest_generation_throughput", "slo_aware_decode")
    )
)


def resolve_bundle(name: str) -> Optional[Dict[str, str]]:
    """返回组合策略；不是组合策略名时返回 None。"""
    return GATEWAY_ALGORITHM_BUNDLES.get(name)
