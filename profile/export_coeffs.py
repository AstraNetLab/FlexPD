"""
profile/export_coeffs.py
========================
一次性工具：遍历 profile/controller 下各机器的拟合 pkl，把其中仅用于预测的
``coeffs`` 字段导出为同目录的 ``coeffs.json``。

设计目的：
  - 运行时 ``ProfileStore`` 优先读取 ``coeffs.json``，避免反序列化 pkl 里的
    sklearn 对象（跨 sklearn 版本会有 InconsistentVersionWarning，极端情况可能失败）。
  - coeffs 是纯数字，JSON 可读、可校验、零依赖。

用法（全局变量配置，无需命令行参数）：
  直接 ``python profile/export_coeffs.py`` 即可；可重复运行，会覆盖已有 coeffs.json。
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np

# ===================== 全局配置（按用户偏好：用全局变量而非控制台参数） =====================
# 项目根目录（本文件位于 <root>/profile/export_coeffs.py，上一级即项目根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 池级调度 profile 根目录（相对项目根）
PROFILE_ROOT = PROJECT_ROOT / "profile" / "controller"
# 仅导出这些键，丢弃 sklearn model / training_data 等大对象
EXPORT_KEYS = ("coeffs",)
# =========================================================================================


def _to_builtin(value):
    """把 numpy 标量/数组递归转成 Python 原生类型，确保 json 可序列化。"""
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def export_one(pkl_path: Path) -> Path:
    """读取单个 pkl，导出 coeffs.json，返回 json 路径。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pkl_path.open("rb") as fh:
            state = pickle.load(fh)

    if not isinstance(state, dict):
        raise ValueError(f"{pkl_path} 不是 dict，无法导出")

    payload = {}
    for key in EXPORT_KEYS:
        if key in state:
            payload[key] = _to_builtin(state[key])

    json_path = pkl_path.with_name("coeffs.json")
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return json_path


def main():
    if not PROFILE_ROOT.is_dir():
        raise SystemExit(f"profile 根目录不存在: {PROFILE_ROOT}")

    pkl_files = sorted(PROFILE_ROOT.glob("profile_*/*/artifacts/*.pkl"))
    if not pkl_files:
        raise SystemExit(f"在 {PROFILE_ROOT} 下未找到任何 .pkl")

    print(f"[export_coeffs] PROFILE_ROOT = {PROFILE_ROOT}")
    print(f"[export_coeffs] 发现 {len(pkl_files)} 个 pkl，开始导出 coeffs.json ...")
    for pkl in pkl_files:
        rel = pkl.relative_to(PROFILE_ROOT)
        try:
            json_path = export_one(pkl)
            print(f"  OK   {rel}  ->  {json_path.name}")
        except Exception as exc:  # noqa: BLE001 - 工具脚本，单个失败不影响整体
            print(f"  FAIL {rel}  : {exc}")
    print("[export_coeffs] 完成。")


if __name__ == "__main__":
    main()
