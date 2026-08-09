import grpc
import random
import logging
import inference_pb2
import inference_pb2_grpc

# ---------- 日志配置 ----------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s.%(msecs)03d] [%(levelname)s] - %(message)s',
    datefmt='%H:%M:%S'
)

# ---------- 用户请求特征 ----------
user_request = {
    "task_type": "chat/completions",
    "model_name": "DeepSeek-R1-Distill-Qwen-7B",
    "input_len": 256,
    "expected_len": 512,
    "user_ip": "192.168.1.100"
}

MODEL_MAP = {
    "DeepSeek-R1-Distill-Qwen-1.5B": (1, 1),
    "DeepSeek-R1-Distill-Qwen-7B":   (1, 2),
    "DeepSeek-R1-Distill-Qwen-14B":  (1, 3),
    "Meta-Llama-3-70B-Instruct":     (2, 1),
}
TTFT_LEVEL_MAP = {1500: 10}
TPOT_LEVEL_MAP  = {40: 5}

def get_location(ip: str):
    parts = list(map(int, ip.split('.')))
    ip_int = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]
    loc1 = (ip_int >> 16) & 0x3F
    loc2 = (ip_int & 0xFFFF) & 0x3FF
    return loc1, loc2

def generate_session_id(ip: str) -> int:
    return random.getrandbits(32)

def encode_identifier(task_type, model_name, input_len, expected_len, user_ip):
    series, version = MODEL_MAP[model_name]
    task_bit = 0 if task_type == "chat/completions" else 1
    input_idx = min((input_len - 1) // 128, 31)
    output_idx = min((expected_len - 1) // 64, 63)
    func_req = (task_bit << 11) | (input_idx << 6) | output_idx
    ttft_level = TTFT_LEVEL_MAP[1500]
    tpot_level = TPOT_LEVEL_MAP[40]
    loc1, loc2 = get_location(user_ip)
    session_id = generate_session_id(user_ip)

    parts = [
        (0x200400, 24),
        (0x07, 8),
        (series, 8),
        (version, 8),
        (func_req, 12),
        (ttft_level, 4),
        (tpot_level, 4),
        (loc1, 6),
        (loc2, 10),
        (session_id, 32),
        (0, 12)
    ]
    ident_int = 0
    for value, bits in parts:
        value &= (1 << bits) - 1
        ident_int = (ident_int << bits) | value
    return ident_int.to_bytes(16, byteorder='big')

def print_identifier(ident_bytes, label="标识"):
    """打印标识的十六进制、IPv6格式和二进制，使用 logging"""
    # logging.info(f"{label} (十六进制): {ident_bytes.hex()}")
    ipv6_groups = []
    for i in range(0, 16, 2):
        group = (ident_bytes[i] << 8) | ident_bytes[i+1]
        ipv6_groups.append(f"{group:04x}")
    logging.info(f"{label} h| {':'.join(ipv6_groups)}")
    bin_str = ' '.join(f'{b:08b}' for b in ident_bytes)
    logging.info(f"{label} b| {bin_str}")

def run():
    task_type = user_request["task_type"]
    model_name = user_request["model_name"]
    input_len = user_request["input_len"]
    expected_len = user_request["expected_len"]
    user_ip = user_request["user_ip"]

    logging.info("\n\n\n\n\n\n\n\n\n\n")
    logging.info("===== [DBG] BUILD =====")
    # logging.info("智算网关向控制器发送请求:")
    logging.info(f"  Task Type: {task_type}")
    logging.info(f"  Model: {model_name}")
    logging.info(f"  Prompt Token: {input_len} tokens")
    #logging.info(f"  Max Token: {expected_len} tokens")
    logging.info(f"  SLO: TTFT(1500) | TPOT(40)")
    # logging.info(f"  用户IP: {user_ip}")

    identifier_bytes = encode_identifier(
        task_type, model_name, input_len, expected_len, user_ip
    )
    print_identifier(identifier_bytes, "ID")
    logging.info("\n\n\n\n\n\n\n\n\n\n")
    with grpc.insecure_channel('127.0.0.1:50051') as channel:
        stub = inference_pb2_grpc.GatewayControllerStub(channel)
        request = inference_pb2.IdentifyRequest(identifier=identifier_bytes)
        try:
            response = stub.SendIdentify(request)
            logging.info(f"\n控制器返回的 IP 地址: {response.ip1}, {response.ip2}")
            if response.new_identifier:
                print_identifier(response.new_identifier, "新标识（含新会话ID）")
                ident_int = int.from_bytes(response.new_identifier, byteorder='big')
                new_sess = (ident_int >> 12) & 0xFFFFFFFF
                logging.info(f"提取的新会话ID: 0x{new_sess:08X}")
            else:
                logging.info("未收到新标识")
        except grpc.RpcError as e:
            logging.error(f"gRPC 调用失败: {e.code()} - {e.details()}")

if __name__ == '__main__':
    run()
