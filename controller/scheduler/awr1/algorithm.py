"""AWR1 调度器 —— 加载训练好的模型，实时推理。"""
import logging
import os
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask

from . import state
from .config import AWR1Config
from .features import extract_state, extract_all_candidates
from .model import Actor


_INSTANCE: Optional["Algorithm"] = None


def get_instance() -> Optional["Algorithm"]:
    return _INSTANCE


class Algorithm:
    def __new__(cls, config: Optional[AWR1Config] = None):
        global _INSTANCE
        if _INSTANCE is None:
            _INSTANCE = super().__new__(cls)
        return _INSTANCE

    def __init__(self, config: Optional[AWR1Config] = None):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        # 优先用传入的 config；否则从 state 拿（configure 时注入的）
        self.config = config or state.get_config() or AWR1Config()
        self.device = torch.device(self.config.device)

        self.actor = Actor(
            state_dim=self.config.state_dim,
            cand_dim=self.config.cand_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)
        self._load_checkpoint()
        self.actor.eval()

        logging.info(
            "[AWR1] Loaded %s | Top-K=%d T=%.1f",
            self.config.model_path, self.config.top_k, self.config.temperature,
        )

    def _load_checkpoint(self):
        path = self.config.model_path
        if not path or not os.path.exists(path):
            raise RuntimeError(f"[AWR1] Model not found: {path}")
        ckpt = torch.load(path, map_location=self.device)
        s = ckpt["actor"] if "actor" in ckpt else ckpt
        self.actor.load_state_dict(s)
        if "metrics" in ckpt:
            m = ckpt["metrics"]
            logging.info(
                "[AWR1] Training metrics: Spearman=%.4f hit_K1=%.4f hit_K2=%.4f",
                m.get("spearman", 0), m.get("hit_K1", 0), m.get("hit_K2", 0),
            )

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        # 1. 特征
        st = extract_state(task.identifier, prefill_pools,
                            decode_pools, network_states)
        candidates, valid_actions = extract_all_candidates(
            prefill_pools, decode_pools, network_states, task.identifier)

        if not candidates:
            return prefill_pools[0], decode_pools[0]

        # 2. 打分
        K = len(candidates)
        s_t = torch.tensor(st, dtype=torch.float32,
                            device=self.device).unsqueeze(0).expand(K, -1)
        c_t = torch.tensor(np.stack(candidates),
                            dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.actor(s_t, c_t).cpu().numpy()

        # 3. Top-K + Boltzmann 采样
        top_K = min(self.config.top_k, K)
        top_idx = np.argsort(-scores)[:top_K]
        logits = scores[top_idx] / self.config.temperature
        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()

        chosen = int(np.random.choice(top_idx, p=probs))
        i, j = valid_actions[chosen]
        return prefill_pools[i], decode_pools[j]