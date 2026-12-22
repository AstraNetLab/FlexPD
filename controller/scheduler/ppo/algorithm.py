"""PPO 调度算法，对接 SchedulerService。

================================================================================
本次修改说明（供审阅）
================================================================================
【已修改 1】去掉 ε-greedy 探索
  原代码：
      if np.random.random() < self.epsilon:
          action_idx = 随机选
      else:
          action_idx = 从策略采样
      但 log_prob 永远用 softmax 分布算
  问题：
      ε-greedy 的实际行为策略是 π_behavior = ε/|A| + (1-ε)·π(a|s)，
      但记录的 log_prob = log π(a|s)，不匹配。
      PPO 的 ratio = exp(new_log_prob - old_log_prob) 中 old_log_prob
      对应的是"策略网络"的概率，而不是"实际采样用的混合策略"概率，
      导致重要性采样权重错误。
  修复：
      去掉 ε-greedy 分支，所有探索都通过策略本身的随机采样完成。
      探索性由 entropy_coef 保证（config.py 里 0.005）。
      所有采样的动作，其 log_prob 都直接从同一个策略分布算出，完全自洽。

【已修改 2】Episode bonus 平均分摊到所有 transition
  原代码：
      transitions[-1].reward += episode_bonus
  问题：
      只加在最后一步，靠 GAE 从后往前传播。
      由于 gamma<1，越靠前的 transition 拿到的 bonus 越少。
      这不符合"整个 episode 的整体表现"的本意。
  修复：
      per_step_bonus = episode_bonus / len(transitions)
      每个 transition 的 reward 都加上 per_step_bonus。
      这样每一步都能直接感受到整体表现的贡献，
      不再依赖 GAE 远距离传播，梯度信号更均匀。

【已修改 3】Buffer 只删本次实际用过的 transition
  原代码：
      transitions = self.buffer.get_ready_sorted()
      info = await asyncio.to_thread(self.trainer.update, transitions)
      self.buffer.remove_with_reward()  # 删除所有已填奖励的
  问题：
      在 await 期间，可能有新的 reward 通过 receive_reward() 填进来。
      remove_with_reward() 会把它们一起删掉，
      这些新填的 transition 既没参与本次训练，也没参与下次。
  修复：
      记录本次实际使用的 task_id 集合，只删这些。
      新填的保留在 buffer 中，等下一轮。

【未修改】
  - select() 中仍然使用 eval() 模式做推理，与 trainer 里 train() 配对。
  - Critic 的网络结构和 GAE 计算逻辑不变。
  - GAE 仍然使用 gamma=0.95 计算，因为本任务是标准 MDP（选择影响负载，
    负载影响下一状态），不是独立 bandit。
  - Buffer 的并发访问仍是单线程事件循环中隐式串行，
    未加额外锁。因为 asyncio 单线程中，同一个 await 点前后逻辑是原子的，
    本次修改 3 已经解决了跨 await 的数据竞争。
================================================================================
"""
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
from .config import PPOConfig
from .features import extract_features, compute_step_reward, compute_episode_bonus
from .model import ContextualScorer, Critic
from .buffer import ReplayBuffer, Transition
from .trainer import PPOTrainer


_INSTANCE: Optional["Algorithm"] = None


def get_instance() -> Optional["Algorithm"]:
    return _INSTANCE


class Algorithm:
    """PPO 调度器（单例）。"""

    def __new__(cls):
        global _INSTANCE
        if _INSTANCE is None:
            _INSTANCE = super().__new__(cls)
        return _INSTANCE

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        self.config: PPOConfig = state.get_config()
        if self.config is None:
            raise RuntimeError("PPO config not set. Call configure() first.")
        self.store = state.get_store()

        self.device = torch.device(self.config.device)

        # 训练用 Actor
        self.actor = ContextualScorer(
            global_dim=self.config.global_dim,
            term_dim=self.config.term_dim,
            ctx_dim=self.config.ctx_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)

        # 推理用 Actor（阶梯曲线用，定期从 actor 同步）
        self.actor_deploy = ContextualScorer(
            global_dim=self.config.global_dim,
            term_dim=self.config.term_dim,
            ctx_dim=self.config.ctx_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)
        self.actor_deploy.load_state_dict(self.actor.state_dict())
        self.actor_deploy.eval()

        # Critic
        self.critic = Critic(
            global_dim=self.config.global_dim,
            hidden=self.config.hidden_dim,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.config.learning_rate,
        )

        self.buffer = ReplayBuffer(max_size=self.config.max_buffer_size)
        self.trainer = PPOTrainer(self.actor, self.critic, self.optimizer, self.config)

        # [本次修改] epsilon 不再使用，但保留字段用于兼容旧的日志
        self.epsilon = self.config.min_epsilon
        self.update_count = 0
        self.episode_count = 0
        self._update_lock = asyncio.Lock()

        # 指标文件
        os.makedirs(self.config.log_dir, exist_ok=True)
        self.metrics_csv = os.path.join(self.config.log_dir, "training_metrics.csv")
        self._init_metrics_csv()

        self._load_checkpoint()

        logging.info(
            f"[PPO] Algorithm initialized: device={self.device}, "
            f"training_mode={self.config.training_mode}, "
            f"sync_interval={self.config.sync_interval}, "
            f"episode_length={self.config.episode_length}, "
            f"gamma={self.config.gamma}, "
            f"exploration=pure_entropy"
        )

    # ==================== 辅助 ====================
    def _init_metrics_csv(self):
        if not os.path.exists(self.metrics_csv):
            with open(self.metrics_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "update_count", "episode_count", "timestamp",
                    "slo_pass_rate", "goodput", "avg_step_reward",
                    "avg_r_ttft", "avg_r_tpot", "avg_r_token",
                    "policy_loss", "value_loss", "entropy",
                    "epsilon", "episode_bonus",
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
            logging.info(f"[PPO] Loaded checkpoint from {path}")
        except Exception as e:
            logging.warning(f"[PPO] Failed to load checkpoint: {e}")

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
            logging.info(f"[PPO] Saved checkpoint to {path}")
        except Exception as e:
            logging.error(f"[PPO] Failed to save checkpoint: {e}")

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

        # 特征提取
        try:
            global_state, terms, mask, shape = extract_features(
                task.identifier, prefill_pools, decode_pools, network_states, self.config
            )
        except Exception as e:
            logging.exception(f"[PPO] extract_features failed: {e}")
            return prefill_pools[0], decode_pools[0]

        g_t = torch.tensor(global_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        p_t = torch.tensor(terms, dtype=torch.float32, device=self.device).unsqueeze(0)
        m_t = torch.tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        # 训练模式用 actor 推理，保证 log_prob 与实际采样策略一致
        # 生产模式用 actor_deploy 推理
        infer_actor = self.actor if self.config.training_mode else self.actor_deploy
        infer_actor.eval()

        with torch.no_grad():
            scores = infer_actor(g_t, p_t)
            scores = scores.masked_fill(~m_t, -1e9)
            value = float(self.critic(g_t).item())

        # ============================================================
        # [本次修改 1] 去掉 ε-greedy，改为纯策略采样
        #
        # 原代码是 ε-greedy 混合策略，但 log_prob 用的是纯策略概率，
        # 导致 PPO 的重要性采样权重错误。现在统一用策略分布采样，
        # log_prob 与采样分布完全一致。
        #
        # 探索性由 entropy_coef（config.py 中 0.005）保证。
        # ============================================================
        if self.config.training_mode:
            probs = torch.softmax(scores, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action_idx = int(dist.sample().item())
        else:
            action_idx = int(torch.argmax(scores, dim=-1).item())

        # 记录 log_prob：与采样分布完全一致
        probs_np = torch.softmax(scores, dim=-1)[0].detach().cpu().numpy()
        log_prob = float(np.log(probs_np[action_idx] + 1e-9))

        i = action_idx // N
        j = action_idx % N

        # 记录经验（训练模式）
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

        if self.buffer.ready_count() >= self.config.episode_length:
            await self._maybe_update()

    async def _maybe_update(self):
        async with self._update_lock:
            if self.buffer.ready_count() < self.config.episode_length:
                return
            try:
                await self._do_update()
            except Exception as e:
                logging.exception(f"[PPO] Update failed: {e}")

    async def _do_update(self):
        transitions = self.buffer.get_ready_sorted()
        if len(transitions) < 2:
            return

        # episode 指标
        slo_pass_count = sum(1 for t in transitions if t.slo_pass)
        slo_pass_rate = slo_pass_count / len(transitions)

        total_slo_tokens = sum(
            t.input_tokens + t.output_tokens for t in transitions if t.slo_pass
        )
        duration = transitions[-1].timestamp - transitions[0].timestamp
        goodput = total_slo_tokens / max(duration, 1e-6)

        episode_bonus = compute_episode_bonus(slo_pass_rate, goodput, self.config)

        # ============================================================
        # [本次修改 2] Episode bonus 平均分摊到所有 transition
        #
        # 原代码：transitions[-1].reward += episode_bonus
        # 问题：只加在最后一步，靠 GAE 长距离传播，越靠前拿到的越少。
        # 修复：per_step = bonus / N，每一步都加上。
        # ============================================================
        per_step_bonus = episode_bonus / len(transitions)
        for t in transitions:
            t.reward += per_step_bonus

        avg_step_reward = float(np.mean([t.step_reward for t in transitions]))
        avg_r_ttft = float(np.mean([t.r_ttft for t in transitions]))
        avg_r_tpot = float(np.mean([t.r_tpot for t in transitions]))
        avg_r_token = float(np.mean([t.r_token for t in transitions]))

        # 训练放到线程里
        info = await asyncio.to_thread(self.trainer.update, transitions)

        # ============================================================
        # [本次修改 3] 只删本次实际用过的 transition
        #
        # 原代码：self.buffer.remove_with_reward()  # 删所有已填的
        # 问题：await 期间可能有新 reward 填进来，会被误删。
        # 修复：记录本次用过的 task_id，只删这些。
        # ============================================================
        used_task_ids = {t.task_id for t in transitions}
        for tid in used_task_ids:
            self.buffer.buffer.pop(tid, None)

        self.update_count += 1
        self.episode_count += 1

        # [本次修改] epsilon 不再衰减，保留字段供日志显示
        # self.epsilon = max(...)  # 已弃用

        # 日志
        logging.info(
            f"[PPO] Update #{self.update_count} (Episode #{self.episode_count}) | "
            f"SLO={slo_pass_rate:.3f} goodput={goodput:.1f} bonus={episode_bonus:.2f} | "
            f"r_step={avg_step_reward:.3f} (ttft={avg_r_ttft:.3f} tpot={avg_r_tpot:.3f} token={avg_r_token:.3f}) | "
            f"ploss={info['policy_loss']:.4f} vloss={info['value_loss']:.4f} "
            f"ent={info['entropy']:.4f}"
        )

        self._append_metrics({
            "update_count": self.update_count,
            "episode_count": self.episode_count,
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
            "epsilon": 0.0,   # 已弃用，写 0 保证 CSV 列数一致
            "episode_bonus": episode_bonus,
        })

        # 同步部署策略
        if self.episode_count % self.config.sync_interval == 0:
            self.actor_deploy.load_state_dict(self.actor.state_dict())
            logging.info(f"[PPO] Synced deploy actor at episode {self.episode_count}")

        # 保存 checkpoint
        if self.update_count % self.config.save_every_updates == 0:
            self._save_checkpoint()

    def _append_metrics(self, row: Dict):
        try:
            with open(self.metrics_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    row["update_count"], row["episode_count"], row["timestamp"],
                    row["slo_pass_rate"], row["goodput"], row["avg_step_reward"],
                    row["avg_r_ttft"], row["avg_r_tpot"], row["avg_r_token"],
                    row["policy_loss"], row["value_loss"], row["entropy"],
                    row["epsilon"], row["episode_bonus"],
                ])
        except Exception as e:
            logging.error(f"[PPO] Failed to write metrics: {e}")

    def shutdown(self):
        try:
            self._save_checkpoint()
        except Exception:
            pass
        logging.info("[PPO] Algorithm shutdown")