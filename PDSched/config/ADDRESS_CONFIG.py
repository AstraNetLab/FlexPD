# 用于方便地修改不同配置中的IP地址和端口等
import sys
from pathlib import Path

PRJ_DIR = Path(__file__).resolve().parents[2]
if str(PRJ_DIR) not in sys.path:
    sys.path.append(str(PRJ_DIR))

from settings.settings import *


# ==================================================
#                      控制器
# ==================================================
# CONFIG_CONTROLLER_IP = '172.18.0.170'
# CONFIG_CONTROLLER_PORT = 5000
CONFIG_CONTROLLER_IP = ControllerConfig.HOST
CONFIG_CONTROLLER_PORT = ControllerConfig.PD_PORT


# ==================================================
#                    Prefill 池
# ==================================================
# CONFIG_GATEWAY_P_IP = '172.18.0.170'
# CONFIG_GATEWAY_P_PORT = 8081
CONFIG_GATEWAY_P_IP = GatewayPConfig.HOST
CONFIG_GATEWAY_P_PORT = GatewayPConfig.PD_PORT


# ==================================================
#                    Decode 池
# ==================================================
# CONFIG_GATEWAY_D_IP = '172.18.0.170'
# CONFIG_GATEWAY_D_PORT = 8082
CONFIG_GATEWAY_D_IP = GatewayDConfig.HOST
CONFIG_GATEWAY_D_PORT = GatewayDConfig.PD_PORT


# ==================================================
#                    P Instance代理
# ==================================================
# CONFIG_INSTANCE_P_POOL = [
#     {
#         "ip": "172.18.0.170",
#         "port": 7001,
#         "vllm_port": 8001,
#     },
#     {
#         "ip": "172.18.0.170",
#         "port": 7002,
#         "vllm_port": 8002,
#     },
# ]
CONFIG_INSTANCE_P_POOL = GatewayPConfig.PD_CONFIG_INSTANCE

CONFIG_INSTANCE_P_ADDRS = [
    f"{item['ip']}:{item['port']}" for item in CONFIG_INSTANCE_P_POOL
]

CONFIG_INSTANCE_P_IP = CONFIG_INSTANCE_P_POOL[0]["ip"] if CONFIG_INSTANCE_P_POOL else None
CONFIG_INSTANCE_P_PORT = CONFIG_INSTANCE_P_POOL[0]["port"] if CONFIG_INSTANCE_P_POOL else None
CONFIG_VLLM_P_PORT = CONFIG_INSTANCE_P_POOL[0]["vllm_port"] if CONFIG_INSTANCE_P_POOL else None


# ==================================================
#                    D Instance代理
# ==================================================
# CONFIG_INSTANCE_D_POOL = [
#     {
#         "ip": "172.18.0.170",
#         "port": 7003,
#         "vllm_port": 8003,
#     },
#     {
#         "ip": "172.18.0.170",
#         "port": 7004,
#         "vllm_port": 8004,
#     },
# ]
CONFIG_INSTANCE_D_POOL = GatewayDConfig.PD_CONFIG_INSTANCE

CONFIG_INSTANCE_D_ADDRS = [
    f"{item['ip']}:{item['port']}" for item in CONFIG_INSTANCE_D_POOL
]

CONFIG_INSTANCE_D_IP = CONFIG_INSTANCE_D_POOL[0]["ip"] if CONFIG_INSTANCE_D_POOL else None
CONFIG_INSTANCE_D_PORT = CONFIG_INSTANCE_D_POOL[0]["port"] if CONFIG_INSTANCE_D_POOL else None
CONFIG_VLLM_D_PORT = CONFIG_INSTANCE_D_POOL[0]["vllm_port"] if CONFIG_INSTANCE_D_POOL else None


# ==================================================
#                    Metadata Server
# ==================================================
CONFIG_METADATA_IP = '172.18.0.170'
CONFIG_METADATA_PORT = 8080
