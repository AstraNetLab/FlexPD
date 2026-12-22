# ============================================================
# identifier_config.py
# 智算推理标识 - 配置映射表
# 与 identifier.py 放在同一目录下
# ============================================================

# 模型映射: 模型名称 -> (model_series, model_version)
# series: 1=DeepSeek系列, 2=Llama系列, 3=Qwen系列
# version: 1=1.5B, 2=7B, 3=14B, 4=70B
MODEL_MAP = {
    "DeepSeek-R1-Distill-Qwen-1.5B": (1, 1),
    "DeepSeek-R1-Distill-Qwen-7B":   (1, 2),
    "DeepSeek-R1-Distill-Qwen-14B":  (1, 3),
    "Meta-Llama-3-70B-Instruct":     (2, 1),
    "Qwen2.5-7B-Instruct":           (3, 2),
    "Qwen2.5-14B-Instruct":          (3, 3),
}

# TTFT 映射: 延迟(ms) -> 等级编码 (4-bit, 0-15)
# 等级按 SLO 大小线性递增（12000ms 记为 15 的锚点），必须保证 level 唯一，
# 因为 controller/scheduler/drl/state_builder.py 会用反查表还原真实 ms。
TTFT_MAP = {
    500:  1,
    1000: 3,
    1500: 4,
    2000: 5,
    3000: 8,
    6000: 15,
}

# TPOT 映射: 延迟(ms) -> 等级编码 (4-bit, 0-15)
TPOT_MAP = {
    10: 1,
    20: 3,
    30: 4,
    40: 5,
    50: 7,
    100: 15,
}

# 反向映射: 等级 -> 延迟(ms)，供网关二级 SLO-aware 调度反解真实 SLO 阈值。
# 要求 level 唯一（TTFT_MAP / TPOT_MAP 已保证），反转安全；未命中的 level
# 由调用方传入 default 兜底。
TTFT_LEVEL_TO_MS = {level: ms for ms, level in TTFT_MAP.items()}
TPOT_LEVEL_TO_MS = {level: ms for ms, level in TPOT_MAP.items()}