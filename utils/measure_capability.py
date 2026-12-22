#!/usr/bin/env python3
"""
utils/measure_capability.py
---------------------------
测量网关所在机器的"静态能力参数"，用于填充网关 yaml 中的：

    network:
      interface: <网卡名>
      max_bandwidth_mbps: <网卡标称速率>
    capability:
      pcie_tx_mbps: <PCIe 上行带宽>
      pcie_rx_mbps: <PCIe 下行带宽>

这些值在运行时基本不变，因此主系统只在注册时上报一次，无需实时采集。

用法：
    python utils/measure_capability.py                 # 自动选择默认路由网卡
    python utils/measure_capability.py --interface eth0
    python utils/measure_capability.py --json          # 输出 JSON（便于脚本消费）

说明：
    · 网卡速率优先读 psutil 的 link speed；容器/虚拟网卡常读不到，此时请以
      物理机 `ethtool <iface>` 的结果为准手填。
    · PCIe 带宽通过 nvidia-smi 查询链路代数与 lane 数，按理论编码后速率换算为
      Mbps（单向）。tx/rx 在 PCIe 上是对称的，因此两者相同。
"""

import argparse
import json
import shutil
import subprocess
import sys
from typing import Dict, Optional

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# PCIe 每 lane 单向有效带宽（MB/s），已扣除 8b/10b 或 128b/130b 编码开销
PCIE_MBPS_PER_LANE = {1: 250.0, 2: 500.0, 3: 985.0, 4: 1969.0, 5: 3938.0}


def default_interface() -> Optional[str]:
    """选择默认路由对应网卡（与 NicSensor 的自动选择逻辑保持一致）"""
    if psutil is None:
        return None
    stats = psutil.net_if_stats()
    candidates = [name for name, st in stats.items() if st.isup and not name.startswith(("lo", "docker", "veth"))]
    for name in candidates:
        if name.startswith(("eth", "en", "em", "ens", "eno")):
            return name
    return "eth0" if "eth0" in stats else (candidates[0] if candidates else None)


def nic_capability(interface: Optional[str]) -> Dict:
    """读取网卡标称速率（Mbps）"""
    result = {"interface": interface, "max_bandwidth_mbps": 0.0}
    if psutil is None:
        result["error"] = "psutil 未安装，无法读取网卡速率"
        return result
    if not interface:
        result["error"] = "未找到可用网卡"
        return result
    stats = psutil.net_if_stats().get(interface)
    if not stats:
        result["error"] = f"网卡 {interface} 不存在"
        return result
    # psutil 的 speed 单位就是 Mbps；0 表示无法获取（虚拟网卡常见）
    result["max_bandwidth_mbps"] = float(stats.speed or 0)
    if not stats.speed:
        result["error"] = "系统未上报网卡速率，请用 ethtool 查看后手填 max_bandwidth_mbps"
    return result


def pcie_capability() -> Dict:
    """通过 nvidia-smi 读取 PCIe 链路能力（返回 Mbps，单向）"""
    out = {"pcie_generation": 0, "pcie_width": 0,
           "pcie_tx_mbps": 0.0, "pcie_rx_mbps": 0.0}
    if not shutil.which("nvidia-smi"):
        out["error"] = "未找到 nvidia-smi，跳过 PCIe 测量"
        return out
    try:
        raw = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=pcie.link.gen.max,pcie.link.width.max",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        lines = [ln.strip() for ln in raw.stdout.strip().splitlines() if ln.strip()]
        if not lines:
            out["error"] = "nvidia-smi 未返回 PCIe 信息"
            return out
        gens, widths = [], []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) != 2:
                continue
            try:
                gens.append(int(parts[0]))
                widths.append(int(parts[1]))
            except ValueError:
                continue
        if not gens or not widths:
            out["error"] = "PCIe 字段解析失败"
            return out
        # 取所有 GPU 中的最小能力（多卡机器以瓶颈为准）
        gen, width = min(gens), min(widths)
        per_lane = PCIE_MBPS_PER_LANE.get(gen, 0.0)
        mbps = per_lane * width * 8.0   # MB/s → Mbps
        out.update({
            "pcie_generation": gen, "pcie_width": width,
            "pcie_tx_mbps": round(mbps, 1), "pcie_rx_mbps": round(mbps, 1),
        })
    except Exception as e:
        out["error"] = f"PCIe 测量失败: {e}"
    return out


def main():
    parser = argparse.ArgumentParser(description="测量网卡/PCIe 静态能力参数")
    parser.add_argument("--interface", default=None, help="网卡名，默认自动选择")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = parser.parse_args()

    iface = args.interface or default_interface()
    nic = nic_capability(iface)
    pcie = pcie_capability()

    if args.json:
        print(json.dumps({"nic": nic, "pcie": pcie}, ensure_ascii=False, indent=2))
        return

    print("=" * 60)
    print("静态能力测量结果")
    print("=" * 60)
    print(f"网卡: {nic.get('interface')}")
    print(f"  标称带宽: {nic.get('max_bandwidth_mbps', 0)} Mbps")
    if nic.get("error"):
        print(f"  注意: {nic['error']}")
    print(f"PCIe: Gen{pcie.get('pcie_generation')} x{pcie.get('pcie_width')}")
    print(f"  单向带宽: {pcie.get('pcie_tx_mbps', 0)} Mbps")
    if pcie.get("error"):
        print(f"  注意: {pcie['error']}")

    print("\n请将以下内容填入网关 yaml：")
    print("-" * 60)
    print("network:")
    print(f"  interface: {nic.get('interface') or 'null'}")
    print(f"  max_bandwidth_mbps: {int(nic.get('max_bandwidth_mbps', 0) or 0)}")
    print("capability:")
    print(f"  pcie_tx_mbps: {int(pcie.get('pcie_tx_mbps', 0) or 0)}")
    print(f"  pcie_rx_mbps: {int(pcie.get('pcie_rx_mbps', 0) or 0)}")
    print("-" * 60)


if __name__ == "__main__":
    sys.exit(main())
