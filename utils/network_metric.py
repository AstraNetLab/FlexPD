import psutil
import time
import sys
import socket


def get_interface_from_ip(target_ip):
    """
    [辅助函数] 根据 IP 地址反查对应的网卡名称
    """
    # 获取所有网卡的地址信息
    interfaces = psutil.net_if_addrs()
    
    for iface_name, addrs in interfaces.items():
        for addr in addrs:
            # 只查找 IPv4 地址 (AF_INET)
            if addr.family == socket.AF_INET:
                if addr.address == target_ip:
                    return iface_name
    return None


def get_bandwidth_usage(interval=1):
    """获取全局（所有网卡）指定时间间隔内的带宽使用情况"""
    old = psutil.net_io_counters()
    time.sleep(interval)
    new = psutil.net_io_counters()

    upload = (new.bytes_sent - old.bytes_sent) / interval / 1000000 * 8
    download = (new.bytes_recv - old.bytes_recv) / interval / 1000000 * 8

    return upload, download


def get_max_bandwidth():
    """获取网络接口的理论最大带宽"""
    stats = psutil.net_if_stats()
    max_bandwidths = {}

    for name, info in stats.items():
        if info.isup and info.speed > 0:
            max_bandwidths[name] = info.speed

    return max_bandwidths


def calculate_available_bandwidth(current_upload, current_download, max_bandwidth):
    """计算剩余可用带宽"""
    total_used = current_upload + current_download
    total_available = max(0, max_bandwidth - total_used)
    return total_available


# ==========================================
#  修改后的对外接口函数
# ==========================================
def get_interface_metrics(ip_address, interval=0.05):
    """
    [对外接口] 根据 IP 地址获取对应网卡的当前带宽指标。
    
    Args:
        ip_address (str): 本机的 IP 地址 (如 '192.168.1.5')
        interval (float): 采样时间间隔，单位秒。
        
    Returns:
        dict: 包含详细指标的字典，如果找不到对应的 IP 则返回 None。
    """
    # 1. 根据 IP 查找网卡名称
    interface_name = get_interface_from_ip(ip_address)
    
    if not interface_name:
        print(f"[Error] No network interface found with IP: {ip_address}")
        return None

    # 2. 检查网卡是否存在于计数器中
    per_nic_counts = psutil.net_io_counters(pernic=True)
    if interface_name not in per_nic_counts:
        print(f"[Error] Statistics not available for interface: {interface_name}")
        return None

    # 3. 获取最大物理带宽
    max_bandwidths = get_max_bandwidth()
    max_bw = max_bandwidths.get(interface_name, 0)

    # 4. 采样数据 (第一次快照)
    old_stats = per_nic_counts[interface_name]
    
    # 5. 等待采样间隔
    time.sleep(interval)
    
    # 6. 采样数据 (第二次快照)
    new_stats = psutil.net_io_counters(pernic=True)[interface_name]

    # 7. 计算速率 (Mbps)
    bytes_sent = new_stats.bytes_sent - old_stats.bytes_sent
    bytes_recv = new_stats.bytes_recv - old_stats.bytes_recv
    
    tx_mbps = (bytes_sent * 8) / (1000000 * interval)
    rx_mbps = (bytes_recv * 8) / (1000000 * interval)
    total_used = tx_mbps + rx_mbps
    
    # 8. 计算衍生指标
    available_bw = calculate_available_bandwidth(tx_mbps, rx_mbps, max_bw)
    usage_pct = (total_used / max_bw * 100) if max_bw > 0 else 0.0

    return {
        "interface": interface_name,  # 返回解析出的网卡名，便于调试
        "bind_ip": ip_address,        # 返回查询的IP
        "tx_mbps": round(tx_mbps, 4),
        "rx_mbps": round(rx_mbps, 4),
        "total_mbps": round(total_used, 4),
        "max_mbps": max_bw,
        "available_mbps": round(available_bw, 4),
        "usage_percent": round(usage_pct, 2)
    }


def monitor_passive_bandwidth(interface_name, interval=1):
    """(保留旧函数) 实时监控指定网卡的带宽使用情况"""
    if interface_name not in psutil.net_io_counters(pernic=True):
        print(f"错误: 找不到网口 '{interface_name}'")
        return

    max_bandwidths = get_max_bandwidth()
    max_bw = max_bandwidths.get(interface_name, 0)

    print(f"正在实时监控网口: {interface_name} (按 Ctrl+C 停止)")
    print("-" * 90)
    print(f"{'时间':<10} | {'发送(Mbps)':<12} | {'接收(Mbps)':<12} | {'总使用':<10} | {'总可用':<10} | {'使用率':<8}")
    print("-" * 90)
    
    old_stats = psutil.net_io_counters(pernic=True).get(interface_name)

    try:
        while True:
            time.sleep(interval)
            new_stats = psutil.net_io_counters(pernic=True)[interface_name]
            
            bytes_sent = new_stats.bytes_sent - old_stats.bytes_sent
            bytes_recv = new_stats.bytes_recv - old_stats.bytes_recv
            
            tx_mbps = (bytes_sent * 8) / (1000000 * interval)
            rx_mbps = (bytes_recv * 8) / (1000000 * interval)
            
            total_used = tx_mbps + rx_mbps
            available_bw = calculate_available_bandwidth(tx_mbps, rx_mbps, max_bw)
            usage_pct = (total_used / max_bw * 100) if max_bw > 0 else 0
            
            current_time = time.strftime("%H:%M:%S")
            output = f"\r{current_time:<10} | {tx_mbps:>10.2f}   | {rx_mbps:>10.2f}   | {total_used:>8.2f}   | {available_bw:>8.2f}   | {usage_pct:>6.1f}% "
            
            sys.stdout.write(output)
            sys.stdout.flush()
            
            old_stats = new_stats
            
    except KeyboardInterrupt:
        print("\n\n监控已停止。")


if __name__ == "__main__":
    # --- 测试区域 ---
    
    # 1. 自动获取本机的一个 IP 地址进行测试
    # (这里只是为了演示，实际使用时你会传入你知道的 IP)
    test_ip = "172.18.0.168" 
    print(f"正在测试 IP: {test_ip}")
    
    # 2. 调用新接口

    data = get_interface_metrics(test_ip, interval=1)
    
    if data:
        print("\n获取成功:")
        for k, v in data.items():
            print(f"  {k}: {v}")
    else:
        print("\n获取失败: 未找到该 IP 对应的网卡或网卡不可用")