"""CB 调度算法，对接 SchedulerService。"""
import asyncio
import csv
import logging
import os
import time
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask

from . import state
from .config import CBConfig
from .features import extract_features, compute_step_reward
from .model import ContextualScorer, Critic
from .buffer import ReplayBuffer, Transition
from .trainer import CBTrainer


_INSTANCE: Optional["Algorithm"] = None


def get_instance() -> Optional["Algorithm"]:
    return _INSTANCE


class Algorithm:
    """CB 调度器（单例）。"""

    def __new__(cls):
        global _INSTANCE
        if _INSTANCE is None:
            _INSTANCE = super().__new__(cls)
        return _INSTANCE

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        self.config: CBConfig = state.get_config()
        if self.config is None:
            raise RuntimeError("CB config not set. Call configure() first.")
        self.store = state.get_store()

        self.device = torch.device(self.config.device)

        self.actor = ContextualScorer(
            global_dim=self.config.global_dim,
            term_dim=self.config.term_dim,
            ctx_dim=self.config.ctx_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)

        self.actor_deploy = ContextualScorer(
            global_dim=self.config.global_dim,
            term_dim=self.config.term_dim,
            ctx_dim=self.config.ctx_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)
        self.actor_deploy.load_state_dict(self.actor.state_dict())
        self.actor_deploy.eval()

        self.critic = Critic(
            global_dim=self.config.global_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.config.learning_rate,
        )

        self.buffer = ReplayBuffer(max_size=self.config.max_buffer_size)
        self.trainer = CBTrainer(self.actor, self.critic, self.optimizer, self.config)

        self.update_count = 0
        self._update_lock = asyncio.Lock()

        os.makedirs(self.config.log_dir, exist_ok=True)
        self.metrics_csv = os.path.join(self.config.log_dir, "training_metrics.csv")
        self._init_metrics_csv()

        self._load_checkpoint()

        logging.info(
            f"[CB] Algorithm initialized: device={self.device}, "
            f"training_mode={self.config.training_mode}, "
            f"sync_interval={self.config.sync_interval}, "
            f"update_threshold={self.config.update_threshold}"
        )

    def _init_metrics_csv(self):
        if not os.path.exists(self.metrics_csv):
            with open(self.metrics_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "update_count", "timestamp",
                    "slo_pass_rate", "goodput", "avg_step_reward",
                    "avg_r_ttft", "avg_r_tpot", "avg_r_token",
                    "policy_loss", "value_loss", "entropy",
                ])

    def _load_checkpoint(self):
        path = self.config.checkpoint_path
        if not path or not os.path.exists(path):
            return
        try:
            ckpt = torch.load(path, map_location=self.device)
            self.actor.load_state_dict(ckpt["actor"])
            self.actor_deploy.load_state_dict(ckpt["actor"])
            self.critic.load_state_dict(ckpt["critic"])
            self.update_count = int(ckpt.get("update_count", 0))
            logging.info(f"[CB] Loaded checkpoint from {path}")
        except Exception as e:
            logging.warning(f"[CB] Failed to load checkpoint: {e}")

    def _save_checkpoint(self):
        path = self.config.checkpoint_path
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "update_count": self.update_count,
            }, path)
            logging.info(f"[CB] Saved checkpoint to {path}")
        except Exception as e:
            logging.error(f"[CB] Failed to save checkpoint: {e}")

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

        M, N = len(prefill_pools), len(decode_pools)

        try:
            global_state, terms, mask, shape = extract_features(
                task.identifier, prefill_pools, decode_pools, network_states, self.config
            )
        except Exception as e:
            logging.exception(f"[CB] extract_features failed: {e}")
            return prefill_pools[0], decode_pools[0]

        g_t = torch.tensor(global_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        p_t = torch.tensor(terms, dtype=torch.float32, device=self.device).unsqueeze(0)
        m_t = torch.tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        infer_actor = self.actor if self.config.training_mode else self.actor_deploy
        infer_actor.eval()

        with torch.no_grad():
            scores = infer_actor(g_t, p_t)
            scores = scores.masked_fill(~m_t, -1e9)
            value = float(self.critic(g_t).item())

        # 纯策略采样，无 ε-greedy，保证 log_prob 与采样分布一致
        if self.config.training_mode:
            probs = torch.softmax(scores, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action_idx = int(dist.sample().item())
        else:
            action_idx = int(torch.argmax(scores, dim=-1).item())

        probs_np = torch.softmax(scores, dim=-1)[0].detach().cpu().numpy()
        log_prob = float(np.log(probs_np[action_idx] + 1e-9))

        i = action_idx // N
        j = action_idx % N

        if self.config.training_mode:
            trans = Transition(
                task_id=task.task_id,
                user_ip=task.user_ip,
                global_state=global_state,
                terms=terms,
                mask=mask,
                shape=shape,
                action_idx=action_idx,
                log_prob=log_prob,
                value=value,
                input_tokens=int(task.identifier.input_idx) + 1,
                output_tokens=int(task.identifier.output_idx) + 1,
                timestamp=time.time(),
            )
            self.buffer.add(trans)

        return prefill_pools[i], decode_pools[j]

    # ==================== 反馈 ====================
    async def receive_reward(self, user_ip: str, ttft: float, tpot: float):
        if not self.config.training_mode:
            return

        trans = self.buffer.fill_reward(user_ip, ttft, tpot)
        if trans is None:
            return

        r_step, info = compute_step_reward(
            ttft, tpot, trans.input_tokens, trans.output_tokens, self.config
        )
        trans.step_reward = r_step
        trans.reward = r_step
        trans.r_ttft = info["r_ttft"]
        trans.r_tpot = info["r_tpot"]
        trans.r_token = info["r_token"]
        trans.slo_pass = (
            trans.ttft is not None and trans.ttft <= self.config.ttft_slo
            and trans.tpot is not None and trans.tpot <= self.config.tpot_slo_ms
        )

        if self.buffer.ready_count() >= self.config.update_threshold:
            await self._maybe_update()

    async def _maybe_update(self):
        async with self._update_lock:
            if self.buffer.ready_count() < self.config.update_threshold:
                return
            try:
                await self._do_update()
            except Exception as e:
                logging.exception(f"[CB] Update failed: {e}")

    async def _do_update(self):
        transitions = self.buffer.get_ready_sorted()
        if len(transitions) < 2:
            return

        # 只统计指标，不加 episode bonus
        slo_pass_count = sum(1 for t in transitions if t.slo_pass)
        slo_pass_rate = slo_pass_count / len(transitions)

        total_slo_tokens = sum(
            t.input_tokens + t.output_tokens for t in transitions if t.slo_pass
        )
        duration = transitions[-1].timestamp - transitions[0].timestamp
        goodput = total_slo_tokens / max(duration, 1e-6)

        avg_step_reward = float(np.mean([t.step_reward for t in transitions]))
        avg_r_ttft = float(np.mean([t.r_ttft for t in transitions]))
        avg_r_tpot = float(np.mean([t.r_tpot for t in transitions]))
        avg_r_token = float(np.mean([t.r_token for t in transitions]))

        info = await asyncio.to_thread(self.trainer.update, transitions)

        # 只删本次用过的 transition
        used_task_ids = {t.task_id for t in transitions}
        self.buffer.remove_by_ids(used_task_ids)

        self.update_count += 1

        logging.info(
            f"[CB] Update #{self.update_count} | "
            f"SLO={slo_pass_rate:.3f} goodput={goodput:.1f} | "
            f"r_step={avg_step_reward:.3f} (ttft={avg_r_ttft:.3f} tpot={avg_r_tpot:.3f} token={avg_r_token:.3f}) | "
            f"ploss={info['policy_loss']:.4f} vloss={info['value_loss']:.4f} "
            f"ent={info['entropy']:.4f}"
        )

        self._append_metrics({
            "update_count": self.update_count,
            "timestamp": time.time(),
            "slo_pass_rate": slo_pass_rate,
            "goodput": goodput,
            "avg_step_reward": avg_step_reward,
            "avg_r_ttft": avg_r_ttft,
            "avg_r_tpot": avg_r_tpot,
            "avg_r_token": avg_r_token,
            "policy_loss": info["policy_loss"],
            "value_loss": info["value_loss"],
            "entropy": info["entropy"],
        })

        # 同步部署策略
        if self.update_count % self.config.sync_interval == 0:
            self.actor_deploy.load_state_dict(self.actor.state_dict())
            logging.info(f"[CB] Synced deploy actor at update {self.update_count}")

        if self.update_count % self.config.save_every_updates == 0:
            self._save_checkpoint()

    def _append_metrics(self, row: Dict):
        try:
            with open(self.metrics_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    row["update_count"], row["timestamp"],
                    row["slo_pass_rate"], row["goodput"], row["avg_step_reward"],
                    row["avg_r_ttft"], row["avg_r_tpot"], row["avg_r_token"],
                    row["policy_loss"], row["value_loss"], row["entropy"],
                ])
        except Exception as e:
            logging.error(f"[CB] Failed to write metrics: {e}")

    def shutdown(self):
        try:
            self._save_checkpoint()
        except Exception:
            pass
        logging.info("[CB] Algorithm shutdown")