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
TTFT_MAP = {
    500:  1,
    1000: 5,
    1500: 10,
    2000: 12,
    3000: 15,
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