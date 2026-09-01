"""DRL DQN 训练器（后台线程）。"""
import os
import sys
import time
import logging
import threading
import random
from typing import List, Optional, Tuple
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from controller.scheduler.drl.config import DRLConfig
from controller.scheduler.drl.model import PDMatchingModel
from controller.scheduler.drl.buffer import ReplayBuffer
from controller.scheduler.drl.state_builder import build_model_input_from_state

_MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    pass


def setup_logging(save_dir: str) -> logging.Logger:
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, "train.log")
    logger = logging.getLogger('DRL_Trainer')
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(ch)
    return logger


class DRLTrainer:
    """DQN 后台训练器。"""

    def __init__(self, model: PDMatchingModel, config: DRLConfig,
                 logger: logging.Logger, device: torch.device, plot_dir: str):
        # 训练模型
        self.model = model
        # 目标网络
        self.target_model = PDMatchingModel(
            input_dim=config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim,
            hidden_dims=list(config.hidden_dims),
            dropout=config.dropout,
        ).to(device)
        self.target_model.load_state_dict(model.state_dict())
        # 推理模型（用于 select 决策，与训练模型解耦）
        self.inference_model = PDMatchingModel(
            input_dim=config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim,
            hidden_dims=list(config.hidden_dims),
            dropout=config.dropout,
        ).to(device)
        self.inference_model.load_state_dict(model.state_dict())

        self.config = config
        self.batch_size = config.batch_size
        self.logger = logger
        self.device = device
        self.plot_dir = plot_dir
        os.makedirs(self.plot_dir, exist_ok=True)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.criterion = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(config.buffer_capacity)

        # 统计
        self.train_steps = 0                    # 梯度更新步数（累计）
        self.loss_history: List[float] = []
        self.reward_history: List[float] = []
        self.epsilon_history: List[float] = []
        self.last_train_time = 0.0
        self.sync_count = 0                     # 训练会话计数
        self.inference_sync_count = 0           # 推理模型同步计数

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._new_reward_count = 0

        # CSV 日志
        self._loss_csv = os.path.join(self.plot_dir, "loss_data.csv")
        self._reward_csv = os.path.join(self.plot_dir, "reward_data.csv")
        self._epsilon_csv = os.path.join(self.plot_dir, "epsilon_data.csv")
        self._init_csv_files()

    def _init_csv_files(self):
        headers = [
            (self._loss_csv, "step,loss,grad_norm,buffer_size,epsilon,timestamp"),
            (self._reward_csv, "step,reward,ttft_ms,tpot_ms,ttft_ratio,tpot_ratio,epsilon,timestamp"),
            (self._epsilon_csv, "step,epsilon,timestamp"),
        ]
        for path, header in headers:
            if not os.path.exists(path):
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(header + "\n")

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="DRL-Trainer")
        self._thread.start()
        self.logger.info("DRL 训练器已启动")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._plot_curves(final=True)
        self._save_model()
        self.logger.info("DRL 训练器已停止")

    def get_inference_model(self):
        """返回当前推理模型（select 决策用）。"""
        return self.inference_model

    def sync_inference_model(self):
        """将训练模型权重复制到推理模型（阶梯同步）。"""
        self.inference_model.load_state_dict(self.model.state_dict())
        self.inference_sync_count += 1
        self.logger.info(f"🔄 推理模型已同步 (sync #{self.inference_sync_count}, step={self.train_steps})")

    def get_epsilon(self, step: int) -> float:
        """计算当前 epsilon（与原始脚本一致：线性衰减）。"""
        start = self.config.epsilon_start
        end = self.config.epsilon_end
        decay = self.config.epsilon_decay
        eps = start - (start - end) * min(1.0, step / decay)
        return max(end, eps)

    def record_epsilon(self, epsilon: float):
        """记录 epsilon 到历史（用于绘图）。"""
        self.epsilon_history.append(epsilon)

    def enqueue(self, state, action, reward, next_state, done,
                ttft, tpot, ttft_ratio, tpot_ratio, epsilon):
        """由 algorithm.receive_reward 调用，存入 buffer。"""
        if next_state is None:
            done = True
        with self._lock:
            self.buffer.push(state, action, reward, next_state, done)
            self._new_reward_count += 1
        self.reward_history.append(reward)
        self.epsilon_history.append(epsilon)

        # 写 reward CSV
        try:
            with open(self._reward_csv, 'a', encoding='utf-8') as f:
                f.write(f"{len(self.reward_history)},{reward:.6f},{ttft:.1f},{tpot:.1f},"
                        f"{ttft_ratio:.4f},{tpot_ratio:.4f},{epsilon:.4f},{time.time():.3f}\n")
        except Exception:
            pass

    def _run(self):
        self.logger.info("=" * 60)
        self.logger.info("DRL 训练主循环启动")
        self.logger.info(f"Buffer容量: {self.config.buffer_capacity}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Gamma: {self.config.gamma}")
        self.logger.info(f"Target更新频率: {self.config.target_update_freq}")
        self.logger.info(f"推理模型同步频率: {self.config.inference_sync_freq} 次训练会话/同步")
        self.logger.info(f"Epsilon: {self.config.epsilon_start} -> {self.config.epsilon_end} (decay={self.config.epsilon_decay})")
        self.logger.info("=" * 60)

        while self._running:
            time.sleep(1.0)
            if not self.config.train_mode:
                continue
            try:
                self._maybe_train()
            except Exception as e:
                self.logger.error(f"训练异常: {e}")

    def _maybe_train(self):
        now = time.time()
        with self._lock:
            new_count = self._new_reward_count
            buffer_len = len(self.buffer)

        if buffer_len < self.config.batch_size:
            return

        data_ready = new_count >= self.config.train_trigger_interval
        time_ready = (now - self.last_train_time >= self.config.train_interval and
                      buffer_len >= self.config.batch_size)

        if not (data_ready or time_ready):
            return

        reason = "data" if data_ready else "time"
        self.logger.info(f"触发训练会话 (reason={reason}, new_rewards={new_count}, buffer={buffer_len})")

        with self._lock:
            self._new_reward_count = 0

        # 执行训练会话
        session_losses = []
        for _ in range(self.config.train_steps_per_session):
            loss_val = self._train_step()
            if loss_val is None:
                break
            session_losses.append(loss_val)
            self.train_steps += 1
            self.loss_history.append(loss_val)

            # 目标网络同步
            if self.train_steps % self.config.target_update_freq == 0:
                self.target_model.load_state_dict(self.model.state_dict())
                self.logger.info(f"🎯 目标网络已同步 (step={self.train_steps})")

            # 定期保存
            if self.train_steps % 50 == 0:
                self._save_model()
                self._plot_curves(final=False)

        if session_losses:
            avg_loss = np.mean(session_losses)
            self.sync_count += 1
            self.logger.info(
                f"✅ 训练会话 #{self.sync_count} 完成 | "
                f"{len(session_losses)} 步, avg_loss={avg_loss:.6f}, total_steps={self.train_steps}"
            )

            # ========== 推理模型同步（阶梯式） ==========
            if self.sync_count % self.config.inference_sync_freq == 0:
                self.sync_inference_model()
            else:
                self.logger.debug(f"推理模型暂不同步 (sync_count={self.sync_count}, freq={self.config.inference_sync_freq})")

        self.last_train_time = now

    def _train_step(self):
        """执行一次 DQN 更新。"""
        if len(self.buffer) < self.config.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.config.batch_size)

        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        actions_t = torch.tensor(actions, device=self.device, dtype=torch.long)
        dones_t = torch.tensor(dones, device=self.device, dtype=torch.bool)

        # 当前 Q 值
        q_vals_list = []
        for i, s in enumerate(states):
            pair_input = build_model_input_from_state(s).to(self.device)
            scores = self.model(pair_input)
            a = actions_t[i].item()
            if a < scores.shape[0]:
                q_vals_list.append(scores[a])
            else:
                q_vals_list.append(scores.mean())
        q_vals = torch.stack(q_vals_list)

        # 目标 Q 值
        with torch.no_grad():
            next_q_list = []
            non_final_mask = ~dones_t
            non_final_indices = torch.where(non_final_mask)[0]
            for i in non_final_indices.tolist():
                ns = next_states[i]
                if ns is None:
                    continue
                pair_input = build_model_input_from_state(ns).to(self.device)
                scores = self.target_model(pair_input)
                next_q_list.append(scores.max())
            next_q_vals = torch.zeros(self.batch_size, device=self.device)
            if next_q_list:
                next_q_vals[non_final_indices] = torch.tensor(next_q_list, device=self.device)

            target_q_vals = rewards_t + self.config.gamma * next_q_vals

        # 损失
        loss = self.criterion(q_vals, target_q_vals)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()

        # CSV
        try:
            eps = self.get_epsilon(self.train_steps)
            with open(self._loss_csv, 'a', encoding='utf-8') as f:
                f.write(f"{self.train_steps},{loss.item():.6f},{grad_norm.item():.4f},"
                        f"{len(self.buffer)},{eps:.4f},{time.time():.3f}\n")
        except Exception:
            pass

        return loss.item()

    def _save_model(self):
        try:
            torch.save(self.model.state_dict(), self.config.model_path)
        except Exception as e:
            self.logger.error(f"保存模型失败: {e}")

    def _plot_curves(self, final: bool = False):
        if not _MATPLOTLIB_AVAILABLE:
            return
        if not self.loss_history and not self.reward_history:
            return

        save_path = os.path.join(self.plot_dir, "training_curves.png")
        try:
            fig, axes = plt.subplots(3, 1, figsize=(12, 10))

            loss_hist = self.loss_history
            reward_hist = self.reward_history
            eps_hist = self.epsilon_history

            # Loss
            if loss_hist:
                axes[0].plot(range(1, len(loss_hist) + 1), loss_hist, linewidth=0.8, color='blue')
                axes[0].set_title(f'Loss (total: {len(loss_hist)})')
                axes[0].set_xlabel('Train step')
                axes[0].set_ylabel('Loss')
                axes[0].grid(alpha=0.3)

            # Reward
            if reward_hist:
                max_r = max(reward_hist) if reward_hist else 1.0
                axes[1].scatter(range(1, len(reward_hist) + 1), reward_hist,
                                s=2, alpha=0.3, color='gray')
                if len(reward_hist) >= 50:
                    ma = np.convolve(reward_hist, np.ones(50)/50, mode='valid')
                    axes[1].plot(range(50, len(reward_hist) + 1), ma, linewidth=2, color='red')
                axes[1].set_title(f'Reward (total: {len(reward_hist)})')
                axes[1].set_xlabel('Reward index')
                axes[1].set_ylabel('Reward')
                axes[1].set_ylim([0, max(1.0, max_r * 1.1)])
                axes[1].grid(alpha=0.3)

            # Epsilon（与原始脚本一致：按步数线性衰减）
            if eps_hist:
                axes[2].plot(range(1, len(eps_hist) + 1), eps_hist, linewidth=0.8, color='green')
                axes[2].set_title(f'Epsilon (current: {eps_hist[-1]:.4f})')
                axes[2].set_xlabel('Reward index')
                axes[2].set_ylabel('Epsilon')
                axes[2].set_ylim([0, 1.05])
                axes[2].grid(alpha=0.3)

            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            self.logger.info(f"📊 训练曲线已更新: {save_path}")
        except Exception as e:
            self.logger.error(f"绘图失败: {e}")