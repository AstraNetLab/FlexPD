"""CB 训练器（监督学习，极简版）。支持阶梯状同步。"""

import os
import sys
import time
import logging
import threading
import random
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from controller.scheduler.cb.config import CBConfig
from controller.scheduler.cb.model import PDMatchingModel
from controller.scheduler.cb.state_builder import build_model_input_from_state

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
    logger = logging.getLogger('CB_Trainer')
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


class CBTrainer:
    """CB 训练器（监督学习，无 MDP 依赖）。"""

    def __init__(self, model: PDMatchingModel, config: CBConfig,
                 logger: logging.Logger, device: torch.device, plot_dir: str):
        self.model = model
        self.inference_model = PDMatchingModel(
            input_dim=config.p_feat_dim + config.d_feat_dim + config.net_feat_dim + config.req_feat_dim,
            hidden_dims=list(config.hidden_dims),
            dropout=config.dropout,
        ).to(device)
        self.inference_model.load_state_dict(model.state_dict())

        self.config = config
        self.logger = logger
        self.device = device
        self.plot_dir = plot_dir
        os.makedirs(self.plot_dir, exist_ok=True)

        self.optimizer = optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.criterion = nn.MSELoss()

        # 会话缓冲区
        self.session_buffer: List[Tuple[dict, int, float]] = []
        self.last_train_time = 0.0
        self.train_steps = 0
        self.sync_count = 0

        # 历史数据
        self.loss_history: List[float] = []
        self.reward_history: List[float] = []
        self.epsilon_history: List[float] = []

        # 后台线程
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._new_reward_count = 0

        # CSV 日志
        self._loss_csv = os.path.join(self.plot_dir, "loss_data.csv")
        self._reward_csv = os.path.join(self.plot_dir, "reward_data.csv")
        self._init_csv_files()

    def _init_csv_files(self):
        headers = [
            (self._loss_csv, "step,loss,grad_norm,buffer_size,epsilon,timestamp"),
            (self._reward_csv, "step,reward,ttft_ms,tpot_ms,ttft_ratio,tpot_ratio,epsilon,timestamp"),
        ]
        for path, header in headers:
            if not os.path.exists(path):
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(header + "\n")

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="CB-Trainer")
        self._thread.start()
        self.logger.info("CB 训练器已启动（监督学习模式）")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._plot_curves(final=True)
        self._save_model()
        self.logger.info("CB 训练器已停止")

    def get_inference_model(self):
        return self.inference_model

    def get_epsilon(self, step: int) -> float:
        start = self.config.epsilon_start
        end = self.config.epsilon_end
        decay = self.config.epsilon_decay
        eps = start - (start - end) * min(1.0, step / decay)
        return max(end, eps)

    def record_epsilon(self, epsilon: float):
        self.epsilon_history.append(epsilon)

    def enqueue(self, state: dict, action: int, reward: float,
                ttft: float, tpot: float, ttft_ratio: float, tpot_ratio: float, epsilon: float):
        with self._lock:
            self.session_buffer.append((state, action, reward))
            self._new_reward_count += 1
        self.reward_history.append(reward)
        self.epsilon_history.append(epsilon)

        try:
            with open(self._reward_csv, 'a', encoding='utf-8') as f:
                f.write(f"{len(self.reward_history)},{reward:.6f},{ttft:.1f},{tpot:.1f},"
                        f"{ttft_ratio:.4f},{tpot_ratio:.4f},{epsilon:.4f},{time.time():.3f}\n")
        except Exception:
            pass

    def _run(self):
        self.logger.info("=" * 60)
        self.logger.info("CB 训练主循环启动（监督学习）")
        self.logger.info(f"触发阈值: {self.config.train_trigger_interval} 条 reward")
        self.logger.info(f"每次会话训练步数: {self.config.train_steps_per_session}")
        self.logger.info(f"推理模型同步频率: 每 {self.config.inference_sync_freq} 次会话同步一次")
        self.logger.info(f"学习率: {self.config.learning_rate}")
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
            buffer_len = len(self.session_buffer)

        if buffer_len < 1:
            return

        data_ready = new_count >= self.config.train_trigger_interval
        time_ready = (now - self.last_train_time >= self.config.train_interval and
                      buffer_len >= 1)

        if not (data_ready or time_ready):
            return

        reason = "data" if data_ready else "time"
        self.logger.info(f"触发训练会话 (reason={reason}, new_rewards={new_count}, buffer={buffer_len})")

        with self._lock:
            self._new_reward_count = 0

        session_losses = []
        for _ in range(self.config.train_steps_per_session):
            loss_val = self._train_step()
            if loss_val is None:
                break
            session_losses.append(loss_val)
            self.train_steps += 1
            self.loss_history.append(loss_val)

            if self.train_steps % 50 == 0:
                self._save_model()
                self._plot_curves(final=False)

        if session_losses:
            avg_loss = np.mean(session_losses)
            self.sync_count += 1

            # ============================================================
            # 阶梯同步：按 inference_sync_freq 控制推理模型更新频率
            # ============================================================
            if self.sync_count % self.config.inference_sync_freq == 0:
                self.inference_model.load_state_dict(self.model.state_dict())
                self.logger.info(
                    f"🔄 [阶梯同步 #{self.sync_count}] 推理模型已更新 | "
                    f"{len(session_losses)} 步, avg_loss={avg_loss:.6f}, total_steps={self.train_steps}"
                )
            else:
                self.logger.debug(
                    f"⏳ 推理模型暂不同步 (sync_count={self.sync_count}, "
                    f"freq={self.config.inference_sync_freq})"
                )
            # ============================================================

        self.last_train_time = now

    def _train_step(self):
        with self._lock:
            if len(self.session_buffer) < self.config.batch_size:
                batch = self.session_buffer.copy()
            else:
                batch = random.sample(self.session_buffer, self.config.batch_size)

        if not batch:
            return None

        states, actions, rewards = zip(*batch)
        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        actions_t = torch.tensor(actions, device=self.device, dtype=torch.long)

        pred_scores = []
        for i, s in enumerate(states):
            pair_input = build_model_input_from_state(s).to(self.device)
            scores = self.model(pair_input)
            a = actions_t[i].item()
            if a < scores.shape[0]:
                pred_scores.append(scores[a])
            else:
                pred_scores.append(scores.mean())
        pred_t = torch.stack(pred_scores)

        loss = self.criterion(pred_t, rewards_t)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()

        try:
            eps = self.get_epsilon(self.train_steps)
            with open(self._loss_csv, 'a', encoding='utf-8') as f:
                f.write(f"{self.train_steps},{loss.item():.6f},{grad_norm.item():.4f},"
                        f"{len(self.session_buffer)},{eps:.4f},{time.time():.3f}\n")
        except Exception:
            pass

        return loss.item()

    def _save_model(self):
        try:
            torch.save(self.inference_model.state_dict(), self.config.model_path)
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

            if loss_hist:
                axes[0].plot(range(1, len(loss_hist) + 1), loss_hist, linewidth=0.8, color='blue')
                axes[0].set_title(f'Loss (total: {len(loss_hist)})')
                axes[0].set_xlabel('Train step')
                axes[0].set_ylabel('Loss (MSE)')
                axes[0].grid(alpha=0.3)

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