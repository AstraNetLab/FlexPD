# controller/scheduler/drl/trainer.py
"""DQN 后台训练线程（PDMatchingModel 版本）。

从 test/drl/train.py 移植：
- 使用 PDMatchingModel（MLP），输入为拼接后的 9 维配对特征
- 后台线程训练，不阻塞主事件循环
- 保留完整日志（文件 + 控制台）
- 定期绘制 loss / reward / epsilon 训练曲线图
"""
import os
import sys
import time
import logging
import threading
import traceback
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import matplotlib
    matplotlib.use('Agg')  # 无显示环境也能绘图
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except Exception:
    _MATPLOTLIB_AVAILABLE = False

from controller.scheduler.drl.config import DRLConfig
from controller.scheduler.drl.model import PDMatchingModel
from controller.scheduler.drl.buffer import ReplayBuffer


# ========================= 日志系统 =========================
def setup_logging(save_dir: str) -> logging.Logger:
    """配置 DRL 训练日志，同时输出到文件和控制台。"""
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, "train.log")

    logger = logging.getLogger('DRL_Trainer')
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    ))
    logger.addHandler(ch)

    return logger


# ========================= 工具函数 =========================
def build_model_input_from_state(state: dict) -> torch.Tensor:
    """state dict -> (M*N, input_dim) 配对特征张量。

    拼接顺序: [req(1), p_feat(3), d_feat(3), net_feat(2)] = 9 维。
    """
    req = state['req_feat']           # (1,)
    p = state['p_feat']               # (M, 3)
    d = state['d_feat']               # (N, 3)
    net = state['net_feat']           # (M, N, 2)

    M, N = p.shape[0], d.shape[0]

    # req 扩展到 (M, N, 1)
    req_exp = req.unsqueeze(0).unsqueeze(0).expand(M, N, -1)
    # p 扩展到 (M, N, 3)
    p_exp = p.unsqueeze(1).expand(-1, N, -1)
    # d 扩展到 (M, N, 3)
    d_exp = d.unsqueeze(0).expand(M, -1, -1)
    # net 已经是 (M, N, 2)

    # 拼接: (M, N, 1+3+3+2) = (M, N, 9)
    combined = torch.cat([req_exp, p_exp, d_exp, net], dim=-1)
    # 展平: (M*N, 9)
    return combined.view(-1, combined.shape[-1])


# ========================= DQN Trainer =========================
class DQNTrainer:
    """后台 DQN 训练器。

    buffer 的 push/sample 已自带锁，model 相关参数仅在此线程中修改。
    """

    GRAD_CLIP = 1.0

    def __init__(
        self,
        model: PDMatchingModel,
        inference_model: PDMatchingModel,
        target_model: PDMatchingModel,
        optimizer: optim.Optimizer,
        buffer: ReplayBuffer,
        config: DRLConfig,
        logger: logging.Logger,
        device: torch.device,
        plot_dir: str,
    ):
        self.model = model                         # 训练模型：仅在此对象内部梯度更新
        self.inference_model = inference_model     # 推理模型：select 时决策用，会话结束时一次性同步
        self.target_model = target_model
        self.optimizer = optimizer
        self.buffer = buffer
        self.config = config
        self.logger = logger
        self.device = device
        self.plot_dir = plot_dir
        os.makedirs(self.plot_dir, exist_ok=True)

        self.train_steps = 0
        self.loss_history: List[float] = []
        self.reward_history: List[float] = []
        self.epsilon_history: List[float] = []
        self.last_train_time = 0.0

        self._running = False
        self._thread: Optional[threading.Thread] = None

        # ---------- 分析日志（analysis.log）----------
        # 独立于 train.log，专门用于训练效果不好时的问题诊断。
        # 记录 reward / TTFT / TPOT / action 分布 / Q值 / loss / 梯度 等统计，
        # 每 ANALYSIS_FLUSH_EVERY 个 reward 写一次汇总 + 每次训练写一次。
        self.analysis_log_path = os.path.join(self.plot_dir, "analysis.log")
        self._analysis_lock = threading.Lock()
        self._ANALYSIS_FLUSH_EVERY = 50          # 每 50 个 reward 写一次汇总
        self._analysis_batch_idx = 0             # reward 汇总批次序号
        # 收集窗口（写完即清空）
        self._win_rewards: List[float] = []
        self._win_ttfts: List[float] = []
        self._win_tpots: List[float] = []
        self._win_ttft_ratios: List[float] = []
        self._win_tpot_ratios: List[float] = []
        self._win_pairs: List[str] = []          # "p_id,d_id"
        self._win_select_count = 0
        self._win_reward_count = 0
        self._win_epsilons: List[float] = []
        self._new_reward_count = 0   # 自上次训练以来的新 reward 数（数据量触发用，_analysis_lock 保护）
        # 训练统计窗口（每次训练都写，不累积）
        self._init_analysis_log()

        # ---------- 绘图原始数据（CSV）+ epsilon 全程记录 ----------
        # 单独保存为 CSV，方便自行绘图分析；同时也用于 training_curves.png 的全程绘制。
        # 解决 epsilon_history 按"reward 到达"记录导致曲线恒为 0.05 的问题：
        #   epsilon 在 select() 中按"调度次数"衰减，但 reward 滞后到达（请求要跑完
        #   prefill+decode 才返回），所以等 reward 到达时 epsilon 早已衰减到 min，
        #   epsilon_history 里几乎全是 0.05，曲线变成直线。
        # 修复：epsilon 改为在 select() 时记录（record_epsilon），按调度序号保存，
        #   体现真实衰减过程；reward / loss 各自按自己的序号保存，三条曲线独立 x 轴。
        self._csv_lock = threading.Lock()
        self._epsilon_data: List[Tuple[int, float]] = []  # (select_idx, epsilon) 用于绘图
        self._select_idx = 0
        self._reward_idx = 0
        self._CSV_FLUSH_EVERY = 50
        self._epsilon_csv = os.path.join(self.plot_dir, "epsilon_data.csv")
        self._reward_csv = os.path.join(self.plot_dir, "reward_data.csv")
        self._loss_csv = os.path.join(self.plot_dir, "loss_data.csv")
        self._eps_buf: List[str] = []
        self._reward_buf: List[str] = []
        self._loss_buf: List[str] = []
        self._init_csv_files()

    # ---------- 生命周期 ----------
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="DRL-Trainer")
        self._thread.start()
        self.logger.info("DRL trainer thread started.")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self.logger.info("DRL trainer thread stopped.")
        # 退出前保存模型 + 绘制最终曲线 + 刷新残留分析日志 + 刷新残留 CSV
        self._save_model()
        self._plot_curves(final=True)
        self._flush_remaining_reward_batch()
        self._flush_all_csv()

    # ---------- 主循环 ----------
    def _run(self):
        cfg = self.config
        self.logger.info("=" * 60)
        self.logger.info("DRL Trainer started")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model: PDMatchingModel (input_dim={cfg.p_feat_dim + cfg.d_feat_dim + cfg.net_feat_dim + cfg.req_feat_dim})")
        self.logger.info(f"Hidden dims: {cfg.hidden_dims}, dropout={cfg.dropout}")
        self.logger.info(f"train_mode: {cfg.train_mode}")
        self.logger.info(f"train_trigger_interval: {cfg.train_trigger_interval} new rewards -> 1 session (数据量触发, 主)")
        self.logger.info(f"train_steps_per_session: {cfg.train_steps_per_session} gradient steps/session")
        self.logger.info(f"train_interval: {cfg.train_interval}s (时间兜底), min_batch_size: {cfg.min_batch_size}")
        self.logger.info(f"buffer_capacity: {cfg.buffer_capacity}, batch_size: {cfg.batch_size}")
        self.logger.info(f"learning_rate: {cfg.learning_rate}, gamma: {cfg.gamma}")
        self.logger.info(f"target_update_freq: {cfg.target_update_freq}")
        self.logger.info(f"epsilon: {cfg.epsilon} (min={cfg.epsilon_min}, decay={cfg.epsilon_decay})")
        self.logger.info(f"Plot dir: {self.plot_dir}")
        self.logger.info("=" * 60)

        while self._running:
            time.sleep(1.0)
            if not self.config.train_mode:
                continue
            try:
                self._maybe_train()
            except Exception as e:
                self.logger.error(f"Training step failed: {e}\n{traceback.format_exc()}")

        self.logger.info("DRL Trainer exited.")

    def _maybe_train(self):
        """检查是否满足训练条件，满足则执行一次训练会话（多步梯度更新）。

        触发条件（任一满足 + buffer >= batch_size）：
          - 数据量触发（主）：自上次训练以来收到 >= train_trigger_interval 个新 reward
          - 时间兜底（低 QPS）：距上次训练 >= train_interval 秒 且 buffer >= min_batch_size
        每次会话做 train_steps_per_session 步梯度更新（每步 backward+optimizer.step）。
        trainer 与 select 共享同一个 model 对象，每次 step 后下一次 select 自动用新权重。
        """
        now = time.time()
        # 读取新 reward 计数（不清零，训练完再清）
        with self._analysis_lock:
            new_rewards = self._new_reward_count

        buffer_len = len(self.buffer)
        if buffer_len < self.config.batch_size:
            self.logger.debug(
                f"Buffer too small ({buffer_len}/{self.config.batch_size}), skipping training."
            )
            return

        data_ready = new_rewards >= self.config.train_trigger_interval
        time_ready = (now - self.last_train_time >= self.config.train_interval
                      and buffer_len >= self.config.min_batch_size)
        if not (data_ready or time_ready):
            return

        reason = "data" if data_ready else "time"
        self.logger.info(
            f"Training session triggered (reason={reason}, new_rewards={new_rewards}, "
            f"buffer={buffer_len}, steps_per_session={self.config.train_steps_per_session})"
        )

        # ---------- 阶梯机制：会话开始，把推理模型权重复制到训练模型 ----------
        # 确保本次训练从"当前对外决策的权重"出发，不会基于旧版本权重继续优化
        try:
            self.model.load_state_dict(self.inference_model.state_dict())
        except Exception as e:
            self.logger.error(f"Failed to load inference_model weights into train_model: {e}")
            return

        # ---------- 执行训练会话：K 步梯度更新 ----------
        session_losses = []
        for step_i in range(self.config.train_steps_per_session):
            result = self._update()
            if result[0] is None:
                # buffer 不足或采样失败，提前结束本次会话
                self.logger.debug(
                    f"Session step {step_i} returned None, ending session early."
                )
                break
            loss, grad_norm, (q_stats, target_q_stats, td_stats) = result
            self.last_train_time = now
            self.train_steps += 1
            self.loss_history.append(loss)
            session_losses.append(loss)

            avg_loss = float(np.mean(self.loss_history[-20:])) if self.loss_history else 0.0
            self.logger.info(
                f"Train step {self.train_steps} | loss={loss:.6f} | grad_norm={grad_norm:.4f} | "
                f"avg_loss(20)={avg_loss:.6f} | buffer={len(self.buffer)}"
            )
            # 写分析日志（每次梯度更新都写）
            self._write_train_step(loss, grad_norm, q_stats, target_q_stats, td_stats)

            # 同步 target 网络
            if self.train_steps % self.config.target_update_freq == 0:
                self.target_model.load_state_dict(self.model.state_dict())
                self.logger.info(f"Target network synced at step {self.train_steps}")

            # 定期保存模型 + 绘制曲线
            if self.train_steps % 50 == 0:
                self._save_model()
                self._plot_curves(final=False)

        # ---------- 阶梯机制：会话结束，把训练好的权重复制回推理模型 ----------
        # 这就是"阶梯跳跃点"：之前的决策用的是老权重，从下一次 select 开始
        # 立即用新权重 → reward 曲线会在这里出现显著变化
        session_steps_done = len(session_losses)
        if session_steps_done > 0:
            try:
                self.inference_model.load_state_dict(self.model.state_dict())
                avg_loss_sess = float(np.mean(session_losses))
                self.logger.info(
                    f"[WEIGHTS SYNCED] inference_model updated after session: "
                    f"{session_steps_done}/{self.config.train_steps_per_session} steps, "
                    f"loss(avg)={avg_loss_sess:.6f}, total_steps={self.train_steps}, "
                    f"buffer={len(self.buffer)}"
                )
                # 同步事件写入 analysis.log（分析阶梯跳跃点用）
                self._write_sync_event(
                    kind="INFERENCE_SYNC",
                    steps_done=session_steps_done,
                    avg_loss=avg_loss_sess,
                    buffer_len=len(self.buffer),
                )
            except Exception as e:
                self.logger.error(f"Failed to sync train_model weights to inference_model: {e}")

            self.logger.info(
                f"Session done: {session_steps_done}/{self.config.train_steps_per_session} steps, "
                f"loss(avg)={float(np.mean(session_losses)):.6f}, "
                f"total_steps={self.train_steps}, buffer={len(self.buffer)}"
            )
        else:
            self.logger.info(
                f"Session done: 0/{self.config.train_steps_per_session} steps (no update performed)"
            )

        # 清零新 reward 计数（本次会话消耗的数据已计入训练）
        with self._analysis_lock:
            self._new_reward_count = 0

    def _update(self):
        """从 buffer 采样一批数据，更新 Q 网络。

        处理变长 action 空间（不同样本 M*N 不同）：逐样本前传，收集选中动作的标量 Q 值。
        """
        if len(self.buffer) < self.config.batch_size:
            return None, None, None

        try:
            states, actions, rewards, next_states, dones = self.buffer.sample(self.config.batch_size)
        except Exception as e:
            self.logger.error(f"Buffer sample failed: {e}")
            return None, None, None

        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        actions_t = torch.tensor(actions, device=self.device, dtype=torch.long)

        # ---------- 当前 Q 值 ----------
        q_vals_list = []
        for i, s in enumerate(states):
            pair_input = build_model_input_from_state(s).to(self.device)  # (M*N, D)
            scores = self.model(pair_input)  # (M*N,)
            q_flat = -scores                 # (M*N,) — 越大越优
            a = actions_t[i].item()
            if a < q_flat.shape[0]:
                q_vals_list.append(q_flat[a])
            else:
                q_vals_list.append(q_flat.mean())
        q_vals = torch.stack(q_vals_list)  # (batch_size,)

        # ---------- 目标 Q 值 ----------
        target_q_vals_list = []
        for i in range(len(states)):
            r = rewards_t[i].item()
            ns = next_states[i]
            done = dones[i]
            if done or ns is None:
                target_q_vals_list.append(torch.tensor(r, device=self.device))
            else:
                with torch.no_grad():
                    next_pair_input = build_model_input_from_state(ns).to(self.device)
                    next_scores = self.target_model(next_pair_input)
                    next_q = -next_scores.max()
                target_q_vals_list.append(r + self.config.gamma * next_q)

        target_q_vals = torch.stack(target_q_vals_list).detach()

        # ---------- 损失 + 更新 ----------
        loss = nn.SmoothL1Loss()(q_vals, target_q_vals)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.GRAD_CLIP)
        self.optimizer.step()

        # ---------- 统计 Q 值 / TD 误差（供分析日志诊断）----------
        with torch.no_grad():
            q_stats = {
                'mean': q_vals.mean().item(),
                'max': q_vals.max().item(),
                'min': q_vals.min().item(),
            }
            target_q_stats = {
                'mean': target_q_vals.mean().item(),
                'max': target_q_vals.max().item(),
                'min': target_q_vals.min().item(),
            }
            td_abs = (q_vals - target_q_vals).abs()
            td_stats = {
                'abs_mean': td_abs.mean().item(),
                'max': td_abs.max().item(),
            }
        return loss.item(), grad_norm.item(), (q_stats, target_q_stats, td_stats)

    # ---------- 模型保存 ----------
    def _save_model(self):
        """保存推理模型权重到 config.model_path。

        部署时加载 inference_model（select 实际使用的模型），不是 train_model。
        """
        try:
            torch.save(self.inference_model.state_dict(), self.config.model_path)
            self.logger.info(f"Inference model saved to {self.config.model_path} (step {self.train_steps})")
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")

    # ---------- 统计 / 绘图 ----------
    # ---------- 分析日志：数据收集接口（由 algorithm 调用）----------
    def record_selection(self, prefill_pool_id: int, decode_pool_id: int):
        """每次调度选配对时调用，统计 action 分布。"""
        with self._analysis_lock:
            self._win_pairs.append(f"{prefill_pool_id},{decode_pool_id}")
            self._win_select_count += 1

    def record_epsilon(self, epsilon: float):
        """每次调度(select)时调用，按调度序号记录 epsilon 衰减过程。

        用于绘图（_plot_curves 的 epsilon 曲线）和 epsilon_data.csv。
        相比旧的 epsilon_history（按 reward 到达记录，会因 reward 滞后而失真），
        这里按调度次数记录，能真实反映 epsilon 从 epsilon 到 epsilon_min 的衰减。
        """
        with self._csv_lock:
            self._select_idx += 1
            self._epsilon_data.append((self._select_idx, float(epsilon)))
            # 写 epsilon CSV 缓冲
            self._eps_buf.append(f"{self._select_idx},{epsilon:.6f},{time.time():.3f}")
            if len(self._eps_buf) >= self._CSV_FLUSH_EVERY:
                self._flush_csv_unlocked(self._epsilon_csv, self._eps_buf)
                self._eps_buf = []

    def record_reward_detail(self, reward: float, ttft: float, tpot: float,
                             ttft_ratio, tpot_ratio, epsilon: float):
        """每次收到 reward 时调用，收集窗口数据，满 ANALYSIS_FLUSH_EVERY 写一次汇总。

        同时维护 reward_history 供 _plot_curves 使用，并写 reward_data.csv。
        （epsilon 不再在此记录，改由 record_epsilon 在 select 时记录，避免滞后失真）
        """
        # 供曲线图使用的历史数据（全程保留，不截断，体现完整训练过程）
        self.reward_history.append(reward)

        with self._analysis_lock:
            self._win_rewards.append(float(reward))
            self._win_ttfts.append(float(ttft))
            self._win_tpots.append(float(tpot) if tpot is not None else 0.0)
            self._win_ttft_ratios.append(float(ttft_ratio) if ttft_ratio is not None else 0.0)
            self._win_tpot_ratios.append(float(tpot_ratio) if tpot_ratio is not None else 0.0)
            self._win_epsilons.append(float(epsilon))
            self._win_reward_count += 1
            self._new_reward_count += 1   # 数据量触发计数
            if self._win_reward_count >= self._ANALYSIS_FLUSH_EVERY:
                self._flush_reward_batch_unlocked()

        # 写 reward CSV（独立 x 轴：reward 序号）
        with self._csv_lock:
            self._reward_idx += 1
            r = float(reward)
            t = float(ttft)
            p = float(tpot) if tpot is not None else 0.0
            tr = float(ttft_ratio) if ttft_ratio is not None else 0.0
            pr = float(tpot_ratio) if tpot_ratio is not None else 0.0
            self._reward_buf.append(
                f"{self._reward_idx},{r:.6f},{t:.1f},{p:.1f},{tr:.4f},{pr:.4f},{epsilon:.6f},{time.time():.3f}"
            )
            if len(self._reward_buf) >= self._CSV_FLUSH_EVERY:
                self._flush_csv_unlocked(self._reward_csv, self._reward_buf)
                self._reward_buf = []

    # ---------- 分析日志：初始化 ----------
    def _init_analysis_log(self):
        """写入 analysis.log 文件头（追加模式，不覆盖历史）。"""
        header = (
            "=" * 80 + "\n"
            f"FlexPD DRL 分析日志  启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            "说明: 本文件用于训练效果诊断，分两类记录:\n"
            "  [REWARD_BATCH] 每 50 个 reward 写一次汇总 (reward/TTFT/TPOT/action分布)\n"
            "  [TRAIN_STEP]   每次训练写一次 (loss/梯度/Q值/TD误差)\n"
            "  exceed_rate = 超过 SLO 的样本比例; ratio = 实测值 / SLO\n"
            + "=" * 80 + "\n"
        )
        try:
            with open(self.analysis_log_path, 'a', encoding='utf-8') as f:
                f.write(header)
        except Exception as e:
            self.logger.error(f"Failed to init analysis.log: {e}")

    # ---------- CSV：初始化 / flush ----------
    def _init_csv_files(self):
        """初始化三个 CSV 文件表头（仅在文件不存在时写表头，追加模式保留历史）。"""
        specs = [
            (self._epsilon_csv, "select_idx,epsilon,timestamp"),
            (self._reward_csv, "reward_idx,reward,ttft_ms,tpot_ms,ttft_ratio,tpot_ratio,epsilon,timestamp"),
            (self._loss_csv, "train_step,loss,grad_norm,q_mean,q_max,q_min,target_q_mean,td_abs_mean,buffer_size,epsilon,timestamp"),
        ]
        for path, header in specs:
            try:
                if not os.path.exists(path):
                    with open(path, 'w', encoding='utf-8') as f:
                        f.write(header + "\n")
            except Exception as e:
                self.logger.error(f"Failed to init csv {path}: {e}")

    def _flush_csv_unlocked(self, path: str, buf: List[str]):
        """把缓冲行写入 CSV（必须在 _csv_lock 内调用）。"""
        if not buf:
            return
        try:
            with open(path, 'a', encoding='utf-8') as f:
                f.write("\n".join(buf) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to flush csv {path}: {e}")

    def _flush_all_csv(self):
        """退出时把残留缓冲全部写入文件。"""
        with self._csv_lock:
            self._flush_csv_unlocked(self._epsilon_csv, self._eps_buf)
            self._eps_buf = []
            self._flush_csv_unlocked(self._reward_csv, self._reward_buf)
            self._reward_buf = []
            self._flush_csv_unlocked(self._loss_csv, self._loss_buf)
            self._loss_buf = []

    # ---------- 分析日志：reward 批次汇总 ----------
    def _flush_reward_batch_unlocked(self):
        """把当前窗口的 reward 相关统计写入 analysis.log（必须在 _analysis_lock 内调用）。"""
        if self._win_reward_count == 0:
            return
        self._analysis_batch_idx += 1
        idx = self._analysis_batch_idx
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        n_r = self._win_reward_count
        n_s = self._win_select_count

        def _stat(arr):
            if not arr:
                return "n/a"
            a = np.asarray(arr, dtype=float)
            return (f"mean={np.mean(a):.3f} std={np.std(a):.3f} "
                    f"min={np.min(a):.3f} max={np.max(a):.3f} "
                    f"p50={np.percentile(a, 50):.3f} p90={np.percentile(a, 90):.3f}")

        def _exceed_rate(ratios):
            if not ratios:
                return "n/a"
            a = np.asarray(ratios, dtype=float)
            return f"{float(np.mean(a > 1.0)):.2f}"

        # 配对分布
        pair_counts = {}
        for p in self._win_pairs:
            pair_counts[p] = pair_counts.get(p, 0) + 1
        pair_str = " ".join(f"({k})={v}" for k, v in sorted(pair_counts.items()))

        eps_now = self._win_epsilons[-1] if self._win_epsilons else 0.0
        lines = [
            f"[REWARD_BATCH] idx={idx} ts={ts} n_reward={n_r} n_select={n_s} "
            f"buffer={len(self.buffer)} eps={eps_now:.4f}",
            f"  reward    : {_stat(self._win_rewards)}",
            f"  ttft_ms   : {_stat(self._win_ttfts)} slo={self.config.ttft_slo_ms} "
            f"exceed_rate={_exceed_rate(self._win_ttft_ratios)}",
            f"  tpot_ms   : {_stat(self._win_tpots)} slo={self.config.tpot_slo_ms} "
            f"exceed_rate={_exceed_rate(self._win_tpot_ratios)}",
            f"  ttft_ratio: {_stat(self._win_ttft_ratios)}",
            f"  tpot_ratio: {_stat(self._win_tpot_ratios)}",
            f"  pair_dist : {pair_str}",
        ]
        try:
            with open(self.analysis_log_path, 'a', encoding='utf-8') as f:
                f.write("\n".join(lines) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to write analysis.log (reward batch): {e}")

        # 清空窗口
        self._win_rewards = []
        self._win_ttfts = []
        self._win_tpots = []
        self._win_ttft_ratios = []
        self._win_tpot_ratios = []
        self._win_pairs = []
        self._win_epsilons = []
        self._win_select_count = 0
        self._win_reward_count = 0

    # ---------- 分析日志：训练步汇总 ----------
    def _write_train_step(self, loss: float, grad_norm: float,
                          q_stats: dict, target_q_stats: dict, td_stats: dict):
        """每次训练后写入 analysis.log 和 loss_data.csv。"""
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        # epsilon 从 _epsilon_data 取（select 时记录的当前值）
        eps_now = self._epsilon_data[-1][1] if self._epsilon_data else 0.0
        lines = [
            f"[TRAIN_STEP] step={self.train_steps} ts={ts} "
            f"buffer={len(self.buffer)} eps={eps_now:.4f}",
            f"  loss={loss:.6f} grad_norm={grad_norm:.4f}",
            f"  q_vals   : mean={q_stats['mean']:.4f} max={q_stats['max']:.4f} min={q_stats['min']:.4f}",
            f"  target_q : mean={target_q_stats['mean']:.4f} max={target_q_stats['max']:.4f} min={target_q_stats['min']:.4f}",
            f"  td_error : abs_mean={td_stats['abs_mean']:.4f} max={td_stats['max']:.4f}",
        ]
        try:
            with open(self.analysis_log_path, 'a', encoding='utf-8') as f:
                f.write("\n".join(lines) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to write analysis.log (train step): {e}")

        # 写 loss CSV（独立 x 轴：训练步数）
        with self._csv_lock:
            self._loss_buf.append(
                f"{self.train_steps},{loss:.6f},{grad_norm:.4f},"
                f"{q_stats['mean']:.4f},{q_stats['max']:.4f},{q_stats['min']:.4f},"
                f"{target_q_stats['mean']:.4f},{td_stats['abs_mean']:.4f},"
                f"{len(self.buffer)},{eps_now:.6f},{time.time():.3f}"
            )
            if len(self._loss_buf) >= self._CSV_FLUSH_EVERY:
                self._flush_csv_unlocked(self._loss_csv, self._loss_buf)
                self._loss_buf = []

    def _flush_remaining_reward_batch(self):
        """退出时把残留窗口写完。"""
        with self._analysis_lock:
            if self._win_reward_count > 0:
                self._flush_reward_batch_unlocked()

    def _write_sync_event(self, kind: str, steps_done: int,
                          avg_loss: float, buffer_len: int):
        """阶梯同步事件写入 analysis.log（标记推理/目标网络权重更新的时间点）。"""
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        eps_now = self._epsilon_data[-1][1] if self._epsilon_data else 0.0
        lines = [
            f"[SYNC] kind={kind} ts={ts} step={self.train_steps} "
            f"steps_done={steps_done} avg_loss={avg_loss:.6f} "
            f"buffer={buffer_len} eps={eps_now:.4f}",
        ]
        try:
            with open(self.analysis_log_path, 'a', encoding='utf-8') as f:
                f.write("\n".join(lines) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to write sync event to analysis.log: {e}")

    def _plot_curves(self, final: bool = False):
        """绘制训练曲线图：loss / step_reward(MA100) / epsilon。

        三条曲线各自独立 x 轴，均体现完整训练过程（不截断）：
          - Loss    : x = 训练步数(每次梯度更新), 数据来自 loss_history / loss_data.csv
          - Reward  : x = reward 序号(每次请求完成), 数据来自 reward_history / reward_data.csv
          - Epsilon : x = 调度序号(每次选配对), 数据来自 _epsilon_data / epsilon_data.csv
        """
        if not _MATPLOTLIB_AVAILABLE:
            self.logger.warning("matplotlib not available, skip plotting curves.")
            return

        # ---------- 字体兜底（防止中文乱码成方块）----------
        # 按 "每次梯度更新 / 每次请求完成 / 每次调度选配对" 这三句原来的
        # 中文标签在 Windows 默认 matplotlib 配置下会显示成方块。
        # 这里做两层防护：
        #   1) 配置 matplotlib 优先尝试常见中文字体（存在即可正常显示中文）
        #   2) 所有标题/轴标签统一用英文，保证永远不会乱码
        try:
            import matplotlib
            # Windows: 微软雅黑 / 黑体；macOS: 苹方；Linux: 文泉驿微米黑
            matplotlib.rcParams['font.sans-serif'] = [
                'Microsoft YaHei', 'SimHei',
                'PingFang SC', 'Heiti SC',
                'WenQuanYi Micro Hei', 'DejaVu Sans',
            ]
            matplotlib.rcParams['axes.unicode_minus'] = False  # 防止负号变成方块
        except Exception:
            pass

        save_path = os.path.join(self.plot_dir, "training_curves.png")

        # copy 一份并发数据，避免绘图时 event loop 写入导致不一致
        with self._csv_lock:
            eps_data = list(self._epsilon_data)
        reward_hist = list(self.reward_history)
        loss_hist = list(self.loss_history)

        try:
            n_plots = 3
            fig, axes = plt.subplots(n_plots, 1, figsize=(10, 4 * n_plots))
            if n_plots == 1:
                axes = [axes]

            # --- Loss (x = train step = 1 gradient update) ---
            if loss_hist:
                axes[0].plot(range(1, len(loss_hist) + 1), loss_hist, linewidth=0.6)
                axes[0].set_title(f"Loss (train_steps={len(loss_hist)})")
                axes[0].set_xlabel("Train step (one optimizer.step per index)")
                axes[0].grid(alpha=0.3)
            else:
                axes[0].set_title("Loss (no data)")

            # --- Step Reward (MA100) (x = reward index = 1 completed request) ---
            if len(reward_hist) > 100:
                ma = np.convolve(reward_hist, np.ones(100) / 100, mode='valid')
                axes[1].plot(range(1, len(ma) + 1), ma, linewidth=0.8)
                axes[1].set_title(f"Step Reward (moving avg 100), total rewards={len(reward_hist)}")
                axes[1].set_xlabel("Reward index (one completed request per index)")
                axes[1].grid(alpha=0.3)
            elif reward_hist:
                axes[1].plot(range(1, len(reward_hist) + 1), reward_hist, linewidth=0.8)
                axes[1].set_title(f"Step Reward (raw, rewards={len(reward_hist)}, need >100 for MA)")
                axes[1].set_xlabel("Reward index (one completed request per index)")
                axes[1].grid(alpha=0.3)
            else:
                axes[1].set_title("Step Reward (no data)")

            # --- Epsilon (x = select index = 1 scheduling decision) ---
            if eps_data:
                xs = [e[0] for e in eps_data]
                ys = [e[1] for e in eps_data]
                axes[2].plot(xs, ys, linewidth=0.6)
                axes[2].set_title(
                    f"Epsilon (selects={len(eps_data)}, current={ys[-1]:.4f})")
                axes[2].set_xlabel("Select index (one (P,D) scheduling decision per index)")
                axes[2].grid(alpha=0.3)
            else:
                axes[2].set_title("Epsilon (no data)")

            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close(fig)
            tag = "FINAL" if final else "periodic"
            self.logger.info(f"Training curves [{tag}] saved to {save_path}")
        except Exception as e:
            self.logger.error(f"Plot curves failed: {e}")
