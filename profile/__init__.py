"""
profile 包：机器级延迟预测器的拟合数据与共享加载器。

目录结构::

    profile/
      __init__.py          # 本文件，导出对外接口
      loader.py            # ProfileStore / TTFTProfile / TPOTProfile / infer_machine_id
      export_coeffs.py     # 一次性工具：pkl -> coeffs.json
      controller/          # 池级调度用的每机拟合数据
        profile_166/
        profile_167/       # 166 与 167 硬件相同，互相拷贝补齐（各含 TTFT + TPOT）
        profile_169/
        profile_170/
          <machine>/{TTFT,TPOT}_predictor/artifacts/
            prefill_ttft_regressor.pkl / decode_tpot_regressor.pkl
            coeffs.json    # 运行时优先读取，零 sklearn 依赖
"""

from profile.loader import (
    ProfileStore,
    TPOTProfile,
    TTFTProfile,
    infer_machine_id,
)

__all__ = [
    "ProfileStore",
    "TTFTProfile",
    "TPOTProfile",
    "infer_machine_id",
]
