"""全局 SLO 统一配置。

训练（train_pairwise / train_counterfactual）、评估、对比脚本（compare_learned、
joint_controller_instance_simulation）都从这里读取 SLO，修改 SLO 只需改本文件，
不需要再去各个入口逐个改常量。
"""

from __future__ import annotations

# TTFT SLO：首 token 时延上限（毫秒），当前设置 6 秒
SLO_TTFT_MS = 3000.0
