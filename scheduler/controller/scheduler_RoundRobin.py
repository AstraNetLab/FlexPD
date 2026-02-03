import threading
from typing import List, Tuple

from store.controller.pool_base import PrefillPool, DecodePool

# ==========================================
#   轮询调度策略实现 (Round Robin)
# ==========================================
class RoundRobin_Scheduler:
    """
    轮询调度器 (Round-Robin Scheduler)
    按顺序轮流选择 Prefill 和 Decode 节点，实现简单的负载分发。
    """
    def __init__(self):
        # 维护轮询索引
        self._p_index = 0
        self._d_index = 0
        # 线程锁，保证并发调用的原子性
        self._lock = threading.Lock()

    def schedule(self, prefill_pools: List[PrefillPool], decode_pools: List[DecodePool]) -> Tuple[str, int, str, int]:
        """
        执行调度：
        1. 检查资源池是否为空
        2. 原子递增索引并取模
        3. 返回选中节点的地址
        """
        if not prefill_pools or not decode_pools:
            raise ValueError("Nodes list is empty")
        
        with self._lock:
            # 1. 选择 Prefill 节点
            # 使用取模运算确保索引在有效范围内循环
            # 注意：如果节点列表发生变化（如扩缩容），直接取模依然安全
            p_idx = self._p_index % len(prefill_pools)
            p_node = prefill_pools[p_idx]
            self._p_index = (self._p_index + 1) % len(prefill_pools)

            # 2. 选择 Decode 节点
            d_idx = self._d_index % len(decode_pools)
            d_node = decode_pools[d_idx]
            self._d_index = (self._d_index + 1) % len(decode_pools)

        # 模拟负载增加 (可选，仅作演示)
        # p_node.current_load += 0.1
        # d_node.current_load += 0.1
        
        return (p_node.proxy_ip_address, p_node.proxy_port, 
                d_node.proxy_ip_address, d_node.proxy_port)