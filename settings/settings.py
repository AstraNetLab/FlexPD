# ==================================================
# 全局
# ==================================================
VLLM_OFFSET = 1  # vLLM 端口偏置
PD_OFFSET = 0  # PDSched 端口偏置
CR_OFFSET = 2  # CacheRoute业务平面端口偏置
CR_CP_OFFSET = 3  # CacheRoute控制平面端口偏置


class ModelConfig:
    DEFAULT_MODEL = "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    DEFAULT_MODEL_SHORTNAME = "DeepSeek-R1-Distill-Qwen-7B"
    EMBED_MODEL = "/workspace/llm-stack/models/intfloat/multilingual-e5-large-instruct"
    EMBED_MODEL_SHORTNAME = "intfloat/multilingual-e5-large-instruct"


# ==================================================
# 用户侧网关
# ==================================================
class GatewayUserConfig:
    HOST = "172.18.0.170"  # 地址
    PORT = 5000  # 基础端口


# ==================================================
# 控制器
# ==================================================
class ControllerConfig:
    HOST = "172.18.0.170"  # 地址
    BASE_PORT = 8000  # 基础端口
    PD_PORT = BASE_PORT + PD_OFFSET  # PDSched 端口
    CR_PORT = BASE_PORT + CR_OFFSET  # CacheRoute业务平面端口
    CR_CP_PORT = BASE_PORT + CR_CP_OFFSET  # CacheRoute控制平面端口


# ==================================================
# Prefill池
# ==================================================
class GatewayPConfig:
    HOST = "172.18.0.170"  # 地址
    BASE_PORT = 8100  # 基础端口
    PD_PORT = BASE_PORT + PD_OFFSET  # PDSched 端口
    CR_PORT = BASE_PORT + CR_OFFSET  # CacheRoute业务平面端口
    CR_CP_PORT = BASE_PORT + CR_CP_OFFSET  # CacheRoute控制平面端口
    # 临时配置，之后版本会删除
    PD_CONFIG_INSTANCE = [
        {  # 放具体的实例
            "ip": "172.18.0.170",
            "port": 7100,
            "vllm_port": 7101,
        },
    ]


# ==================================================
# Decode池
# ==================================================
class GatewayDConfig:
    HOST = "172.18.0.170"  # 地址
    BASE_PORT = 8200  # 基础端口
    PD_PORT = BASE_PORT + PD_OFFSET  # PDSched 端口
    CR_PORT = BASE_PORT + CR_OFFSET  # CacheRoute业务平面端口
    CR_CP_PORT = BASE_PORT + CR_CP_OFFSET  # CacheRoute控制平面端口
    # 临时配置，之后版本会删除
    PD_CONFIG_INSTANCE = [
        {  # 放具体的实例
            "ip": "172.18.0.170",
            "port": 7200,
            "vllm_port": 7201,
        },
    ]


# ==================================================
# Prefill实例
# ==================================================
class InstancePConfig:
    HOST = "172.18.0.170"  # 地址
    BASE_PORT = 7100  # 基础端口
    vLLM_PORT = BASE_PORT + VLLM_OFFSET  # vLLM端口
    PD_PORT = BASE_PORT + PD_OFFSET  # PDSched 端口
    CR_PORT = BASE_PORT + CR_OFFSET  # CacheRoute业务平面端口
    CR_CP_PORT = BASE_PORT + CR_CP_OFFSET  # CacheRoute控制平面端口


# ==================================================
# Decode实例
# ==================================================
class InstanceDConfig:
    HOST = "172.18.0.170"  # 地址
    BASE_PORT = 7200  # 基础端口
    vLLM_PORT = BASE_PORT + VLLM_OFFSET  # vLLM端口
    PD_PORT = BASE_PORT + PD_OFFSET  # PDSched 端口
    CR_PORT = BASE_PORT + CR_OFFSET  # CacheRoute业务平面端口
    CR_CP_PORT = BASE_PORT + CR_CP_OFFSET  # CacheRoute控制平面端口


# ==================================================
# KDN
# ==================================================
class KDNConfig:
    HOST = "172.18.0.170"  # 地址
    PORT = 9101  # 端口
    REDIS_HOST = "172.18.0.170"  # Redis地址
    REDIS_PORT = 6378  # Redis端口
    DEFAULT_API_URL = "http://127.0.0.1:7101/v1/chat/completions"   # 构建KVCache块时送入的vllm服务url
