import logging
import requests
from store.gateway.manager import GatewayStoreManager
from utils.network_metric import get_interface_metrics

def prefill_compute_register():
    """向 Scheduler 注册 Prefill 节点"""
    endpoint = "prefill_pool/register"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"

    gpu_type, flops, _, max_prompt_throughput = storage.get_compute_params()
    payload = {
        "proxy_ip_address": storage.host,
        "proxy_port": storage.port,
        "flops": flops,
        "GPU_type": gpu_type,
        "max_prompt_throughput": max_prompt_throughput
    }

    logging.info(f"[Node] 正在发起注册...")
    try:
        response = requests.post(target_url, json=payload)
        if response.status_code == 200:
            data = response.json()
            storage.set_pool_id(data.get("pool_id"))
            logging.info(f"[Node] 注册成功! ID: {storage.get_pool_id()}")
            return True
        else:
            logging.error(f"[Node] 注册失败: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        logging.error(f"[Node] 连接失败: {e}")
        return False


def prefill_compute_update():
    """发送节点负载心跳"""
    endpoint = "prefill_pool/update"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"

    pool_id = storage.get_pool_id()
    load = storage.get_prefill_load()
    payload = {
        "pool_id": pool_id,
        "current_load": load
    }

    try:
        resp = requests.post(target_url, json=payload)
        if resp.status_code == 404:
            logging.warning("[Node] 未注册，重试...")
            storage.set_pool_id(None)
        elif resp.status_code != 200:
            logging.warning(f"[Node] 心跳异常: {resp.status_code}")
    except Exception as e:
        logging.error(f"[Node] 心跳错误: {e}")


def decode_compute_register():
    """向 Scheduler 注册 Decode 节点"""
    endpoint = "decode_pool/register"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"

    gpu_type, _, mem_bandwidth, _ = storage.get_compute_params()
    payload = {
        "proxy_ip_address": storage.host,
        "proxy_port": storage.port,
        "mem_bandwidth": mem_bandwidth,
        "GPU_type": gpu_type
    }

    logging.info(f"[Node] 正在发起注册...")
    try:
        response = requests.post(target_url, json=payload)
        if response.status_code == 200:
            data = response.json()
            storage.set_pool_id(data.get("pool_id"))
            logging.info(f"[Node] 注册成功! ID: {storage.get_pool_id()}")
            return True
        else:
            logging.error(f"[Node] 注册失败: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        logging.error(f"[Node] 连接失败: {e}")
        return False


def decode_compute_update():
    """发送节点负载心跳"""
    endpoint = "decode_pool/update"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"

    pool_id = storage.get_pool_id()
    load = storage.get_decode_load()
    payload = {
        "pool_id": pool_id,
        "current_load": load
    }

    try:
        resp = requests.post(target_url, json=payload)
        if resp.status_code == 404:
            logging.warning("[Node] 未注册，重试...")
            storage.set_pool_id(None)
        elif resp.status_code != 200:
            logging.warning(f"[Node] 心跳异常: {resp.status_code}")
    except Exception as e:
        logging.error(f"[Node] 心跳错误: {e}")


def network_register():
    """向 Scheduler 注册网络链路"""
    endpoint = "network/register"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"
    peers = storage.get_peer_links()

    try:
        for peer_addr, peer in peers.items():
            payload = {
                "prefill_ip": peer["prefill_ip"],  # 本机 IP
                "prefill_port": int(peer["prefill_port"]),  # 本机端口
                "decode_ip": peer["decode_ip"],  # 对端 IP
                "decode_port": int(peer["decode_port"]),  # 对端端口
                "bandwidth": peer["bandwidth"],
                "rtt": peer["rtt"]
            }
            if peer_addr not in storage.network_register_table:
                response = requests.post(target_url, json=payload)
                if response.status_code == 200:
                    my_ip = peer["prefill_ip"]
                    my_port = peer["prefill_port"]
                    peer_ip = peer["decode_ip"]
                    peer_port = peer["decode_port"]
                    logging.info(f"[Network] 链路注册成功: Me({my_ip}:{my_port}) -> Peer({peer_ip}:{peer_port})")
                    storage.register_network(peer_addr)
                else:
                    # 404 可能是对端 Decode 还没注册，稍后重试
                    logging.warning(f"[Network] 链路注册失败 ({response.status_code}): {response.text}")
                    return False
        return True
    except Exception as e:
        logging.error(f"[Network] 链路注册异常: {e}")
        return False


def network_update():
    """向 Scheduler 更新网络链路"""
    endpoint = "network/update"
    storage = GatewayStoreManager()
    target_url = f"http://{storage.controller}/{endpoint}"
    peers = storage.get_peer_links()

    try:
        # 获取当前本机网口的实际可用带宽
        # 注意：这里假设所有的 peer 链路共享同一个物理网口，这是最常见的情况
        net_metrics = get_interface_metrics(storage.host)
        # 如果获取失败，real_available_bw 为 None，后续逻辑可以回退使用配置值或保持不变
        available_bw = net_metrics['available_mbps'] if net_metrics else None

        for peer_addr, peer in peers.items():
            payload = {
                "prefill_ip": peer["prefill_ip"],  # 本机 IP
                "prefill_port": int(peer["prefill_port"]),  # 本机端口
                "decode_ip": peer["decode_ip"],  # 对端 IP
                "decode_port": int(peer["decode_port"]),  # 对端端口
                "bandwidth": available_bw if available_bw else peer["bandwidth"],
                "rtt": peer["rtt"]
            }
            if peer_addr in storage.network_register_table:
                resp = requests.post(target_url, json=payload)
                peer_ip = peer["decode_ip"]
                peer_port = peer["decode_port"]
                new_bw = available_bw if available_bw else peer["bandwidth"]
                if resp.status_code == 200:
                    logging.debug(f"[Network] 更新: -> {peer_ip}:{peer_port} | BW:{new_bw}")
                elif resp.status_code == 404:
                    logging.warning(f"[Network] 链路404，重置注册状态: -> {peer_ip}:{peer_port}")
                    storage.unregister_network(peer_addr)
                else:
                    logging.warning(f"[Network] 更新异常: {resp.status_code}")
    except Exception as e:
        logging.error(f"[Network] 更新请求出错: {e}")
