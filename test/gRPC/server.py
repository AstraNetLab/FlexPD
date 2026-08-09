import grpc
from concurrent import futures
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

RETURN_IP1 = "172.18.0.169:8001"
RETURN_IP2 = "172.18.0.170:8002"

MODEL_MAP = {
    "DeepSeek-R1-Distill-Qwen-1.5B": (1, 1),
    "DeepSeek-R1-Distill-Qwen-7B":   (1, 2),
    "DeepSeek-R1-Distill-Qwen-14B":  (1, 3),
    "Meta-Llama-3-70B-Instruct":     (2, 1),
}
MODEL_REV_MAP = {v: k for k, v in MODEL_MAP.items()}
TTFT_REV_MAP = {10: 1500}
TPOT_REV_MAP  = {5: 40}


class GatewayControllerServicer(inference_pb2_grpc.GatewayControllerServicer):
    def SendIdentify(self, request, context):
        ident_int = int.from_bytes(request.identifier, byteorder='big')

        # ---------- 按位提取 ----------
        offset = 0
        prefix = (ident_int >> (128 - 24)) & 0xFFFFFF
        offset += 24
        type_val = (ident_int >> (128 - offset - 8)) & 0xFF
        offset += 8
        model_series = (ident_int >> (128 - offset - 8)) & 0xFF
        offset += 8
        model_version = (ident_int >> (128 - offset - 8)) & 0xFF
        offset += 8
        func_req = (ident_int >> (128 - offset - 12)) & 0xFFF
        offset += 12
        task_bit = (func_req >> 11) & 0x1
        input_idx = (func_req >> 6) & 0x1F
        output_idx = func_req & 0x3F
        ttft_level = (ident_int >> (128 - offset - 4)) & 0xF
        offset += 4
        tpot_level = (ident_int >> (128 - offset - 4)) & 0xF
        offset += 4
        loc1 = (ident_int >> (128 - offset - 6)) & 0x3F
        offset += 6
        loc2 = (ident_int >> (128 - offset - 10)) & 0x3FF
        offset += 10
        session_id = (ident_int >> (128 - offset - 32)) & 0xFFFFFFFF
        offset += 32
        reserved = (ident_int >> (128 - offset - 12)) & 0xFFF
        offset += 12

        # 反量化
        input_approx = (input_idx + 1) * 128
        output_approx = (output_idx + 1) * 64
        task_type_str = "chat/completions" if task_bit == 0 else "completions"
        model_name = MODEL_REV_MAP.get((model_series, model_version), f"未知({model_series},{model_version})")
        ttft_real = TTFT_REV_MAP.get(ttft_level, f"未知({ttft_level})")
        tpot_real = TPOT_REV_MAP.get(tpot_level, f"未知({tpot_level})")

        logging.info("\n\n\n\n\n\n\n\n\n\n")
        # ---------- 完整解析打印（原风格，但使用 logging） ----------
        logging.info("\n====== 控制器解析标识语义 ======")
        logging.info(f"前缀: 0x{prefix:06X} (预期 0x200400)")
        logging.info(f"类型: 0x{type_val:02X} (预期 0x07)")
        logging.info(f"模型: {model_name}")
        logging.info(f"任务类型: {task_type_str}")
        logging.info(f"输入长度: {input_approx} tokens (idx {input_idx})")
        logging.info(f"输出长度: {output_approx} tokens (idx {output_idx})")
        logging.info(f"TTFT: {ttft_real} ms")
        logging.info(f"TPOT: {tpot_real} ms")
        logging.info(f"一级定位符: {loc1}")
        logging.info(f"二级定位符: {loc2}")
        logging.info(f"会话ID: 0x{session_id:08X}")
        # logging.info(f"保留字段: 0x{reserved:03X}")
        logging.info("==================================\n")

        logging.info("\n\n\n\n\n\n\n\n\n\n")
        # ---------- 重新生成会话ID ----------
        new_session_id = random.getrandbits(32)
        logging.info(f"新生成的会话ID: 0x{new_session_id:08X}")

        # ---------- 重构标识 ----------
        mask = ~(0xFFFFFFFF << 12) & ((1 << 128) - 1)
        new_ident_int = (ident_int & mask) | (new_session_id << 12)
        new_identifier = new_ident_int.to_bytes(16, byteorder='big')

        logging.info(f"新标识hex: {new_identifier.hex()}")

        return inference_pb2.AddressResponse(
            ip1=RETURN_IP1,
            ip2=RETURN_IP2,
            new_identifier=new_identifier
        )

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    inference_pb2_grpc.add_GatewayControllerServicer_to_server(
        GatewayControllerServicer(), server
    )
    server.add_insecure_port('0.0.0.0:50051')
    logging.info("控制器已启动，监听 0.0.0.0:50051 ...")
    server.start()
    server.wait_for_termination()

if __name__ == '__main__':
    serve()