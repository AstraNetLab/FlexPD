import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Union
from enum import Enum

# --- 导入节点定义 ---
from store.controller.pool_base import PrefillPool, DecodePool, PoolType
from store.controller.pool_manager import PoolManager

# =============================================================================
#                                 1. Network (数据实体)
# =============================================================================

@dataclass
class Network:
    """
    Network实体类：表示 Prefill节点 和 Decode节点 之间的网络链路状态。
    """
    prefill_pool: "PrefillPool"  
    decode_pool: "DecodePool"   
    bandwidth: float             # Mbps
    rtt: float                   # ms
    last_updated: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        """序列化为字典 (仅存ID，避免循环引用)"""
        return {
            "prefill_pool_id": self.prefill_pool.pool_id,
            "decode_pool_id": self.decode_pool.pool_id,
            "bandwidth": self.bandwidth,
            "rtt": self.rtt,
            "last_updated": self.last_updated
        }

    def __repr__(self):
        return (f"Network(P{self.prefill_pool.pool_id} -> D{self.decode_pool.pool_id}, "
                f"BW={self.bandwidth:.1f}, RTT={self.rtt:.1f})")


# =============================================================================
#                                 2. ResourceManager (管理层)
# =============================================================================

class NetworkManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(NetworkManager, cls).__new__(cls)
                    cls._instance._init_db()
        return cls._instance

    def _init_db(self):
        """初始化内存存储"""

        # 网络存储: Key为 (prefill_id, decode_id) 元组
        self._networks: Dict[Tuple[int, int], Network] = {}
        
        # 读写锁
        self.db_lock = threading.RLock()

        self.pool_manager = PoolManager()

    # -------------------------------------------------------------------------
    # A. 网络管理 (Network Management)
    # -------------------------------------------------------------------------

    def update_network_status(self, prefill_id: int, decode_id: int, bandwidth: float, rtt: float) -> bool:
        """
        更新网络链路状态。如果链路不存在，且两端节点都存在，则创建新链路对象。
        """
        link_key = (prefill_id, decode_id)
        
        with self.db_lock:
            current_time = time.time()
            
            # 1. 尝试更新现有链路
            if link_key in self._networks:
                net = self._networks[link_key]
                net.bandwidth = bandwidth
                net.rtt = rtt
                net.last_updated = current_time
                # print(f"[Manager] Link P{prefill_id}->D{decode_id} updated.")
                return True
            
            # 2. 如果不存在，创建新链路 (必须先获取到两端的节点对象引用)
            p_pool = self.pool_manager.get_pool_by_id(PoolType.PREFILL, prefill_id)
            d_pool = self.pool_manager.get_pool_by_id(PoolType.DECODE, decode_id)
            
            if not p_pool or not d_pool:
                # 如果任意一端节点没注册，就无法创建链路
                print(f"[Manager] Cannot create link P{prefill_id}->D{decode_id}: Node missing.")
                return False
            
            # 3. 组装 Network 对象
            new_net = Network(
                prefill_pool=p_pool,  # 引用真实对象
                decode_pool=d_pool,   # 引用真实对象
                bandwidth=bandwidth,
                rtt=rtt,
                last_updated=current_time
            )
            self._networks[link_key] = new_net
            print(f"[Manager] New Link created: {new_net}")
            return True

    def get_all_networks(self, timeout: int = 60) -> List[Network]:
        """获取所有活跃的网络连接"""
        active_nets = []
        now = time.time()
        with self.db_lock:
            for net in self._networks.values():
                if now - net.last_updated <= timeout:
                    active_nets.append(net)
        return active_nets
    