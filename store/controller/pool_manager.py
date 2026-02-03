import threading
import time
from typing import Dict, List, Union, Optional, Tuple

# 导入上面定义的类
from store.controller.pool_base import BasePool, PrefillPool, DecodePool, PoolType


class PoolManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(PoolManager, cls).__new__(cls)
                    cls._instance._init_db()
        return cls._instance

    def _init_db(self):
        # 主存储: {'prefill': {id: Obj}, 'decode': {id: Obj}}
        self._pools: Dict[str, Dict[int, BasePool]] = {
            PoolType.PREFILL.value: {},
            PoolType.DECODE.value: {}
        }

        # 反向索引: (type_str, ip, port) -> pool_id
        self._ip_index: Dict[Tuple[str, str, int], int] = {}
        self.db_lock = threading.RLock()

    def get_pool_by_id(self, pool_type: PoolType, pool_id: int) -> Optional[BasePool]:
        """
        根据 ID 获取节点对象。
        供 NetworkManager 在创建链路时使用。
        """
        type_key = pool_type.value
        with self.db_lock:
            return self._pools[type_key].get(pool_id)

    def get_id_by_ip_port(self, pool_type: PoolType, ip: str, port: int) -> Optional[int]:
        """
        根据 (类型, IP, Port) 查找 ID。
        时间复杂度: O(1)
        """
        type_key = pool_type.value
        index_key = (type_key, ip, port)

        with self.db_lock:
            # 直接从哈希表中获取，无需遍历
            return self._ip_index.get(index_key)

    # ==========================================
    # 统一接口 A1: 注册 (Register)
    # ==========================================
    def register_Pool(self,
                      Pool_type: PoolType,
                      pool_id: int,
                      ip: str,
                      port: int,
                      capacity: float,
                      max_prompt_throughput: float = None) -> bool:
        type_key = Pool_type.value

        with self.db_lock:
            current_time = time.time()
            target_storage = self._pools[type_key]

            # 1. 节点对象管理 (创建或更新)
            if pool_id in target_storage:
                print(f"[Manager] Warning: {type_key} Pool {pool_id} exists. Updating info.")
                pool_obj = target_storage[pool_id]
                pool_obj.proxy_ip_address = ip
                pool_obj.proxy_port = port
                pool_obj.last_updated = current_time

                if Pool_type == PoolType.PREFILL:
                    pool_obj.flops = capacity
                elif Pool_type == PoolType.DECODE:
                    pool_obj.mem_bandwidth = capacity
            else:
                if Pool_type == PoolType.PREFILL:
                    # 对于 PrefillPool，确保 max_prompt_throughput 有值
                    if max_prompt_throughput is None:
                        max_prompt_throughput = 0.0
                    new_Pool = PrefillPool(
                        pool_id=pool_id, proxy_ip_address=ip, proxy_port=port,
                        last_updated=current_time, flops=capacity, max_prompt_throughput=max_prompt_throughput
                    )
                elif Pool_type == PoolType.DECODE:
                    new_Pool = DecodePool(
                        pool_id=pool_id, proxy_ip_address=ip, proxy_port=port,
                        last_updated=current_time, mem_bandwidth=capacity
                    )
                else:
                    return False

                target_storage[pool_id] = new_Pool
                print(f"[Manager] {type_key.capitalize()} Pool {pool_id} registered.")

            # 2. 更新反向索引 O(1)
            index_key = (type_key, ip, port)
            self._ip_index[index_key] = pool_id

            return True

    # ==========================================
    # 统一接口 A2: 更新状态 (Update/Heartbeat)
    # ==========================================
    def update_Pool_status(self, Pool_type: PoolType, pool_id: int, load: float) -> bool:
        """
        统一心跳接口。
        因为 update 逻辑对于两种节点完全一样（都是更新 load 和 time），
        所以代码高度复用。
        """
        type_key = Pool_type.value

        with self.db_lock:
            target_storage = self._pools[type_key]

            if pool_id not in target_storage:
                print(f"[Manager] Error: {type_key} Pool {pool_id} not registered.")
                return False

            Pool = target_storage[pool_id]
            Pool.current_load = load
            Pool.last_updated = time.time()

            # print(f"[Manager] {type_key} Pool {pool_id} heartbeat: load={load}")
            return True

    # ==========================================
    # 统一接口 B: 获取活跃节点 (Read)
    # ==========================================
    def get_active_Pools(self, Pool_type: PoolType, timeout: int = 3000) -> List[Union[PrefillPool, DecodePool]]:
        """根据类型获取活跃节点列表"""
        type_key = Pool_type.value
        active_Pools = []
        now = time.time()

        with self.db_lock:
            target_storage = self._pools[type_key]
            for pid, Pool in target_storage.items():
                if now - Pool.last_updated <= timeout:
                    active_Pools.append(Pool)
                else:
                    print(f"[Manager] Pool {pid} ({type_key}) is offline.")

        return active_Pools

    def show_pool_id(self):
        """FIXME: 展示id和pool的对应关系，以后可能更改为更通用的接口"""
        with self.db_lock:
            print()
            print("PoolType | ID  | Address")
            print("---------|-----|----------------")
            for pool_type in [PoolType.PREFILL, PoolType.DECODE]:
                for v in self._pools[pool_type.value].values():
                    print(f"{pool_type.value:8} | {v.pool_id:3} | {v.proxy_ip_address}:{v.proxy_port}")
            print()

    def add_req(self, req_obj):
        """FIXME: 用于演示的临时函数 存储请求"""
        if not hasattr(self, '_req_list'):
            self._req_list = []
        self._req_list.append(req_obj)

    def get_reqs(self):
        """FIXME: 用于演示的临时函数 获取req_list，如果不存在则创建空列表"""
        if not hasattr(self, '_req_list'):
            self._req_list = []
        return self._req_list
