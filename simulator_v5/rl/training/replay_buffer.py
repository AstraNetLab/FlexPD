"""经验回放缓冲：bandit 模式为主，同时预留 DDQN 所需字段。

设计要点：
- 索引稳定：push 返回绝对索引 idx，奖励延迟回填用 set_reward(idx, r)
- O(1) 采样：维护 valid_ids 列表 + pos 映射，支持随机访问与 O(1) 删除
- bandit 模式只存 (s, pf, mask, a, r)；ddqn 模式额外存 (s_next, pf_next, mask_next, done)
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ReplayBuffer:
    def __init__(self, capacity: int, mode: str = "bandit"):
        if mode not in ("bandit", "ddqn"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.capacity = int(capacity)
        self._slots: List[Optional[Dict[str, Any]]] = [None] * self.capacity
        self._next_idx = 0
        # valid 结构：只包含奖励已回填的样本，保证采样时 r 一定非 None
        self._valid_ids: List[int] = []
        self._valid_pos: Dict[int, int] = {}

    # ------------------------------------------------------------------ 写入

    def next_write_idx(self) -> int:
        """返回下一次 push 将使用的索引（供训练循环先拿到 idx 再 push）。"""
        return self._next_idx

    def push(self, s, pf, mask, a: int, r: Optional[float] = None,
             s_next=None, pf_next=None, mask_next=None, done: bool = False) -> int:
        idx = self._next_idx
        old = self._slots[idx % self.capacity]
        if old is not None:
            # 覆盖旧样本：若它还在 valid 中，需要同步移除
            self._remove_valid(old["idx"])

        slot = {
            "idx": idx,
            "s": s,
            "pf": pf,
            "mask": mask,
            "a": int(a),
            "r": r,
            "s_next": s_next,
            "pf_next": pf_next,
            "mask_next": mask_next,
            "done": bool(done),
        }
        self._slots[idx % self.capacity] = slot
        self._next_idx += 1
        if r is not None:
            self._add_valid(idx)
        return idx

    def set_reward(self, idx: int, r: float) -> None:
        """延迟回填奖励。索引已被覆盖时静默忽略（样本已淘汰）。"""
        slot = self._slots[idx % self.capacity]
        if slot is None or slot["idx"] != idx:
            return
        slot["r"] = float(r)
        self._add_valid(idx)

    def _add_valid(self, idx: int) -> None:
        if idx in self._valid_pos:
            return
        self._valid_pos[idx] = len(self._valid_ids)
        self._valid_ids.append(idx)

    def _remove_valid(self, idx: int) -> None:
        pos = self._valid_pos.pop(idx, None)
        if pos is None:
            return
        last = self._valid_ids.pop()
        if pos < len(self._valid_ids):
            self._valid_ids[pos] = last
            self._valid_pos[last] = pos

    # ------------------------------------------------------------------ 采样

    def __len__(self) -> int:
        return len(self._valid_ids)

    def sample(self, batch_size: int) -> Tuple[List, List, List, List, List]:
        """只采样奖励已回填的样本，返回 (s, pf, mask, a, r) 五个 list。"""
        n = min(batch_size, len(self._valid_ids))
        chosen = random.sample(self._valid_ids, n)
        s, pf, mask, a, r = [], [], [], [], []
        for idx in chosen:
            slot = self._slots[idx % self.capacity]
            s.append(slot["s"])
            pf.append(slot["pf"])
            mask.append(slot["mask"])
            a.append(slot["a"])
            r.append(slot["r"])
        return s, pf, mask, a, r

    def sample_transitions(self, batch_size: int) -> List[Dict[str, Any]]:
        """DDQN 用：返回完整样本 dict 列表。"""
        n = min(batch_size, len(self._valid_ids))
        chosen = random.sample(self._valid_ids, n)
        return [self._slots[idx % self.capacity] for idx in chosen]
