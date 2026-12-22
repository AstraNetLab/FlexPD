"""AWR 调度算法，对接 SchedulerService。

支持两种模式：
  - mode="collect": 多策略轮转采样，记录数据，达到上限后自动保存
  - mode="inference": 加载离线训练的模型，argmax 推理
"""
import logging
import os
import time
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask

from . import state
from .config import AWRConfig
from .features import extract_features, compute_step_reward
from .model import ContextualScorer, Critic
from .collectors import build_collectors
from .data_buffer import DataBuffer


_INSTANCE: Optional["Algorithm"] = None


def get_instance() -> Optional["Algorithm"]:
    return _INSTANCE


class Algorithm:
    """AWR 调度器（单例）。"""

    def __new__(cls):
        global _INSTANCE
        if _INSTANCE is None:
            _INSTANCE = super().__new__(cls)
        return _INSTANCE

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        self.config: AWRConfig = state.get_config()
        if self.config is None:
            raise RuntimeError("AWR config not set. Call configure() first.")
        self.store = state.get_store()
        self.device = torch.device(self.config.device)

        os.makedirs(self.config.log_dir, exist_ok=True)

        if self.config.mode == "collect":
            self.collectors = build_collectors(self.config)
            self.collector_idx = 0
            self.buffer = DataBuffer(
                save_path=self.config.collect_data_path,
                max_samples=self.config.collect_max_samples,
                config=self.config,
            )
            logging.info(
                f"[AWR] Collect mode: {len(self.collectors)} collectors, "
                f"max_samples={self.config.collect_max_samples}, "
                f"save_path={self.config.collect_data_path}"
            )
        elif self.config.mode == "inference":
            self.actor = ContextualScorer(
                global_dim=self.config.global_dim,
                term_dim=self.config.term_dim,
                ctx_dim=self.config.ctx_dim,
                hidden=self.config.hidden_dim,
            ).to(self.device)
            self.actor.eval()
            self._load_checkpoint()
            logging.info(
                f"[AWR] Inference mode: loaded from {self.config.checkpoint_path}"
            )
        else:
            raise ValueError(f"Unknown mode: {self.config.mode}")

    def _load_checkpoint(self):
        path = self.config.checkpoint_path
        if not path or not os.path.exists(path):
            logging.warning(f"[AWR] No checkpoint at {path}, using random init")
            return
        try:
            ckpt = torch.load(path, map_location=self.device)
            if "actor" in ckpt:
                self.actor.load_state_dict(ckpt["actor"])
            else:
                self.actor.load_state_dict(ckpt)
            logging.info(f"[AWR] Loaded checkpoint from {path}")
        except Exception as e:
            logging.exception(f"[AWR] Failed to load checkpoint: {e}")

    # ==================== 核心选择 ====================
    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        if self.config.mode == "collect":
            return self._select_collect(prefill_pools, decode_pools, network_states, task)
        else:
            return self._select_inference(prefill_pools, decode_pools, network_states, task)

    def _select_collect(self, prefill_pools, decode_pools, network_states, task):
        # 轮转采集器
        collector = self.collectors[self.collector_idx]
        self.collector_idx = (self.collector_idx + 1) % len(self.collectors)

        i, j = collector.select(prefill_pools, decode_pools, network_states, task)

        # 提取特征并记录
        try:
            global_state, terms, mask, shape, extras = extract_features(
                task.identifier, prefill_pools, decode_pools, network_states, self.config
            )
            self.buffer.add(
                task=task,
                prefill_pools=prefill_pools,
                decode_pools=decode_pools,
                network_states=network_states,
                global_state=global_state,
                terms=terms,
                mask=mask,
                shape=shape,
                i=i,
                j=j,
                collector_name=collector.name,
                extras=extras,
            )
        except Exception as e:
            logging.exception(f"[AWR] collect record failed: {e}")

        return prefill_pools[i], decode_pools[j]

    def _select_inference(self, prefill_pools, decode_pools, network_states, task):
        try:
            global_state, terms, mask, shape, _ = extract_features(
                task.identifier, prefill_pools, decode_pools, network_states, self.config
            )
        except Exception as e:
            logging.exception(f"[AWR] extract_features failed: {e}")
            return prefill_pools[0], decode_pools[0]

        g_t = torch.tensor(global_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        p_t = torch.tensor(terms, dtype=torch.float32, device=self.device).unsqueeze(0)
        m_t = torch.tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        with torch.no_grad():
            scores = self.actor(g_t, p_t)
            scores = scores.masked_fill(~m_t, -1e9)

        action_idx = int(torch.argmax(scores, dim=-1).item())
        M, N = shape
        i = action_idx // N
        j = action_idx % N
        return prefill_pools[i], decode_pools[j]

    # ==================== 反馈 ====================
    async def receive_reward(
            self,
            user_ip: str,
            ttft: float,
            tpot: float,
            extra: Optional[Dict] = None,
    ):
        """接收客户端反馈。

        参数：
            user_ip: 客户端构造 identifier 时用的 user_ip
            ttft:    首 token 延迟（秒）
            tpot:    每 token 延迟（毫秒）
            extra:   新版客户端回传的扩展字段，可能包含：
                     - trace_input_tokens:  trace 里的原始输入 token 数
                     - trace_output_tokens: trace 里的原始输出 token 数
                     - current_qps:         当前轮的 QPS 目标
                     - extra_meta:          其他自定义字段
                     旧版客户端不传时为 None。
        """
        if self.config.mode != "collect":
            return
        self.buffer.fill_reward(user_ip, ttft, tpot, extra=extra)

    # ==================== 生命周期 ====================
    def shutdown(self):
        if self.config.mode == "collect":
            try:
                self.buffer.save()
                stats = self.buffer.stats()
                logging.info(f"[AWR] shutdown stats: {stats}")
            except Exception as e:
                logging.exception(f"[AWR] shutdown save failed: {e}")
        logging.info("[AWR] Algorithm shutdown")