"""profile 路径解析与 pickle 反序列化工具。

数据布局：``profile/artifacts/profile_<machine>/{TTFT,TPOT}_predictor/artifacts/*.pkl``
"""
from __future__ import annotations

import pickle
import sys
import types
import warnings
from pathlib import Path
from typing import Dict, Optional

PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profile" / "artifacts"


def profile_path(machine: str, kind: str) -> Path:
    if kind == "ttft":
        return PROFILE_ROOT / f"profile_{machine}" / "TTFT_predictor" / "artifacts" / "prefill_ttft_regressor.pkl"
    return PROFILE_ROOT / f"profile_{machine}" / "TPOT_predictor" / "artifacts" / "decode_tpot_regressor.pkl"


def _install_sklearn_stubs() -> Dict[str, Optional[types.ModuleType]]:
    """无 sklearn 环境下用于反序列化 profile 的桩类。"""

    class _SklearnStub:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __setstate__(self, state: dict) -> None:
            self.__dict__.update(state)

    module_names = [
        "sklearn", "sklearn.linear_model", "sklearn.linear_model._base",
        "sklearn.linear_model._stochastic_gradient", "sklearn.preprocessing",
        "sklearn.preprocessing._data", "sklearn.utils", "sklearn.utils._joblib",
    ]
    previous = {name: sys.modules.get(name) for name in module_names}
    for name in module_names:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["sklearn.linear_model._base"].LinearRegression = _SklearnStub
    sys.modules["sklearn.preprocessing._data"].StandardScaler = _SklearnStub
    sys.modules["sklearn.linear_model._stochastic_gradient"].SGDRegressor = _SklearnStub
    return previous


def _load_profile_pickle(path: Path):
    """加载 profile；缺少 sklearn 时注入桩类后重试，兼容纯净环境。"""
    try:
        with path.open("rb") as handle:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pickle.load(handle)
    except ModuleNotFoundError as exc:
        if not str(exc).endswith("'sklearn'"):
            raise

    installed = _install_sklearn_stubs()
    try:
        with path.open("rb") as handle:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pickle.load(handle)
    finally:
        for name, previous in installed.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
