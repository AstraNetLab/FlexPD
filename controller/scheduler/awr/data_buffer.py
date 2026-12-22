"""采集数据缓冲区。

- 记录每条采样（原始数据 + 计算出的子项 + 序号）
- 奖励通过 user_ip 反查填充
- 达到 max_samples 后自动保存到磁盘
"""
import logging
import os
import pickle
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask

from .config import AWRConfig
from .features import compute_step_reward


def _pool_to_dict(pool: PoolInfo) -> Dict:
    return {
        "pool_id": int(pool.pool_id),
        "pool_type": pool.pool_type.value,
        "ip": str(pool.ip),
        "port": int(pool.port),
        "instance_count": int(pool.instance_count),
        "flops": float(pool.flops),
        "mem_bw": float(pool.mem_bw),
        "compute_load": float(pool.compute_load),
        "nic_load": float(pool.nic_load),
        "model_name": str(pool.model_name),
        "region": int(pool.region),
        "nic_bandwidth": float(pool.nic_bandwidth),
    }


def _ns_to_dict(ns: PoolNetworkState) -> Dict:
    return {
        "prefill_pool_id": int(ns.prefill_pool_id),
        "decode_pool_id": int(ns.decode_pool_id),
        "latency": float(ns.latency),
        "bandwidth": float(ns.bandwidth),
    }


class DataBuffer:
    """采集数据缓冲区。

    批次保存机制：
      - 每积累到 max_samples 条有效样本，触发一次 save()
      - save() 会把当前 records 存成一个独立文件，然后清空 records
      - batch_id 递增，继续收集下一批
      - shutdown 时会保存最后一批未满的数据（如果有）

    文件命名：
      - 原始路径: data/awr/collected.pkl
      - 第 0 批: data/awr/collected_0000.pkl
      - 第 1 批: data/awr/collected_0001.pkl
      - ...
    """

    def __init__(self, save_path: str, max_samples: int, config: AWRConfig):
        self.save_path = save_path
        self.max_samples = max_samples
        self.config = config

        self.records: List[Dict] = []
        self.pending: "OrderedDict[str, Dict]" = OrderedDict()
        self.sample_counter = 0      # 全局累计样本计数（含所有批次）
        self.batch_id = 0            # 当前批次序号
        self.saved_batches: List[str] = []  # 已保存的批次文件路径
        self.closed = False          # shutdown 后标记，避免重复保存

        # pending 清理（丢弃迟迟收不到 reward 的失败请求，防止内存无限增长）
        self.pruned_count = 0
        self._prune_interval = 256   # 每新增多少条扫描一次
        self._adds_since_prune = 0

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    def add(
        self,
        task: SchedulingTask,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        global_state: np.ndarray,
        terms: np.ndarray,
        mask: np.ndarray,
        shape: Tuple[int, int],
        i: int,
        j: int,
        collector_name: str,
        extras: Optional[Dict[str, np.ndarray]] = None,
    ):
        """记录一条采样。"""
        if self.closed:
            return

        record = {
            # --- 序号 ---
            "sample_id": self.sample_counter,
            "batch_id": self.batch_id,
            "timestamp": time.time(),
            "task_id": int(task.task_id),
            "user_ip": str(task.user_ip),

            # --- 原始采集数据 ---
            "identifier": {
                "input_idx": int(task.identifier.input_idx),
                "output_idx": int(task.identifier.output_idx),
                # region 编码在 identifier.loc1 中（0~63），与 pool.region 对齐
                "region": int(task.identifier.loc1),
            },
            "prefill_pools": [_pool_to_dict(p) for p in prefill_pools],
            "decode_pools": [_pool_to_dict(p) for p in decode_pools],
            "network_states": [_ns_to_dict(ns) for ns in network_states.values()],

            # --- 采集器信息 ---
            "collector_name": collector_name,

            # --- 动作 ---
            "action": {
                "i": int(i),
                "j": int(j),
                "prefill_pool_id": int(prefill_pools[i].pool_id),
                "decode_pool_id": int(decode_pools[j].pool_id),
            },

            # --- 计算出的子项 ---
            "features": {
                "global_state": global_state.astype(np.float32),
                "terms": terms.astype(np.float32),
                "mask": mask.astype(bool),
                "shape": tuple(shape),
            },

            # --- alpha 及计算原料（来自 extract_features，配对级 (M,N)）---
            # 采集器“分开选”时不再用 alpha 加权打分，但这些量存档，
            # 供后续训练分析或重建 alpha*match 等加权项使用。
            "extras": extras if extras is not None else {},

            # --- 奖励（待填） ---
            "reward": None,
            "reward_info": None,
            "ttft": None,
            "tpot": None,
            "input_tokens": int(task.identifier.input_idx) + 1,
            "output_tokens": int(task.identifier.output_idx) + 1,

            # --- 客户端反馈的原始数据集细节（待填） ---
            "client_meta": None,
        }

        self.sample_counter += 1
        self.pending[task.user_ip] = record

        # 定期丢弃过期的 pending 记录（失败请求，reward 不会再回来）
        self._adds_since_prune += 1
        if self._adds_since_prune >= self._prune_interval:
            self._prune_pending()
            self._adds_since_prune = 0

    def _prune_pending(self):
        """按 pending_ttl 丢弃最老的、已不可能收到 reward 的记录。

        pending 是 OrderedDict，插入顺序即时间顺序，
        所以从最老的开始删，遇到第一条未过期的即可停止。
        """
        ttl = getattr(self.config, "pending_ttl", 0) or 0
        if ttl <= 0 or not self.pending:
            return

        cutoff = time.time() - ttl
        pruned = 0
        while self.pending:
            oldest_key, oldest_rec = next(iter(self.pending.items()))
            if oldest_rec["timestamp"] >= cutoff:
                break
            self.pending.pop(oldest_key)
            pruned += 1

        if pruned:
            self.pruned_count += pruned
            logging.info(
                "[AWR] Pruned %d expired pending records (ttl=%.0fs)", pruned, ttl
            )

    def fill_reward(
        self,
        user_ip: str,
        ttft: float,
        tpot: float,
        extra: Optional[Dict] = None,
    ):
        """按 user_ip 从 pending 中查找并填充奖励。

        参数：
            user_ip: 请求的唯一标识
            ttft:    首 token 延迟（秒）
            tpot:    每 token 延迟（毫秒）
            extra:   客户端回传的扩展字段（可选）
        """
        if self.closed:
            return

        record = None
        keys = list(self.pending.keys())
        for k in reversed(keys):
            if k == user_ip:
                record = self.pending.pop(k)
                break

        if record is None:
            return

        r, info = compute_step_reward(
            ttft, tpot, record["input_tokens"], record["output_tokens"], self.config
        )
        record["reward"] = r
        record["reward_info"] = info
        record["ttft"] = float(ttft) if ttft is not None else None
        record["tpot"] = float(tpot) if tpot is not None else None

        # 保存客户端反馈的原始数据集细节
        if extra is None:
            extra = {}
        record["client_meta"] = {
            "trace_input_tokens": extra.get("trace_input_tokens"),
            "trace_output_tokens": extra.get("trace_output_tokens"),
            "current_qps": extra.get("current_qps"),
            "extra_meta": extra.get("extra_meta"),
        }

        self.records.append(record)

        # 达到阈值就保存一批，但不清空全局计数器，继续收集
        if len(self.records) >= self.max_samples:
            self._save_batch()

    def _save_batch(self):
        """保存当前批次，然后清空 records，batch_id 递增。"""
        if not self.records:
            return

        # 生成批次文件名
        base_path = self.save_path
        dir_name = os.path.dirname(base_path) or "."
        base_name = os.path.basename(base_path)
        name, ext = os.path.splitext(base_name)
        if not ext:
            ext = ".pkl"

        batch_filename = "{}_{:04d}{}".format(name, self.batch_id, ext)
        batch_path = os.path.join(dir_name, batch_filename)

        try:
            with open(batch_path, "wb") as f:
                pickle.dump(self.records, f, protocol=pickle.HIGHEST_PROTOCOL)
            logging.info(
                "[AWR] Saved batch %d: %d samples -> %s",
                self.batch_id, len(self.records), batch_path
            )
            self.saved_batches.append(batch_path)
            self.batch_id += 1
            self.records = []
        except Exception as e:
            logging.exception("[AWR] Save batch %d failed: %s", self.batch_id, e)

    def save(self):
        """shutdown 时调用：保存最后一批未满的数据（如果有）。"""
        if self.closed:
            return
        self.closed = True

        if self.records:
            self._save_batch()

        logging.info(
            "[AWR] DataBuffer closed. Total batches: %d, files: %s",
            len(self.saved_batches), self.saved_batches
        )

    def stats(self) -> Dict:
        return {
            "total_sampled": self.sample_counter,
            "current_batch_size": len(self.records),
            "current_batch_id": self.batch_id,
            "pending": len(self.pending),
            "pruned_pending": self.pruned_count,
            "saved_batches": list(self.saved_batches),
            "closed": self.closed,
        }