"""simulator_v5：PD 分离仿真器（新目录结构）。

顶层包只做版本标记，不在此处汇入子模块，避免导入副作用与循环依赖。
现役主链路：
    experiment.qps_scan -> controller.joint_controller_instance_simulation.simulate
    -> env.simulator.BanditEnv -> gateway.slo_instance_scheduler
"""
from __future__ import annotations

import importlib.util
import os
import sys


def _preload_stdlib_profile() -> None:
    """避免仓库根目录的本地 ``profile`` 包遮蔽标准库 ``profile``（torch 依赖）。

    仓库根目录存在同名的真实机器 profile 工程；从仓库根以 ``-m`` 运行时，
    它会先于标准库被导入，导致 torch 内部的 ``cProfile`` 加载失败。
    这里在包初始化时抢先加载标准库版本，保证训练/仿真入口开箱可用。
    """
    current = sys.modules.get("profile")
    if current is not None and hasattr(current, "run"):
        return
    stdlib_path = os.path.join(os.path.dirname(os.__file__), "profile.py")
    if not os.path.isfile(stdlib_path):
        return
    spec = importlib.util.spec_from_file_location("profile", stdlib_path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules["profile"] = module
    spec.loader.exec_module(module)


_preload_stdlib_profile()
