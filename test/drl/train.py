#!/usr/bin/env python3
"""
train.py - 异步 DQN 训练（非阻塞等待 reward，通过 action_id 匹配）
支持断点续训、日志、曲线、debug采样。
增强版日志系统：使用 logging 模块，输出详细训练状态、异常捕获、关键指标。
"""
import os
import sys
import time
import random
import logging
import traceback
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import PDMatchingModel
# from model import PDGNNMatchingModel

# ========================= 超参数配置 =========================
os.environ["CUDA_VISIBLE_DEVICES"] = "7"

# 训练超参数
TOTAL_STEPS = 40000                  # 总训练步数（执行动作的总次数）
BATCH_SIZE = 64                       # 经验回放采样批次大小
BUFFER_CAPACITY = 10000                # 经验回放池最大容量
GAMMA = 0.95                          # 折扣因子
EPSILON_START = 1.0                   # 探索率起始值
EPSILON_END = 0.1                    # 探索率最终值
EPSILON_DECAY = 10000                  # 探索率衰减步数
TARGET_UPDATE_FREQ = 5000             # 目标网络更新频率
LEARNING_RATE = 1e-4                  # 学习率
WEIGHT_DECAY = 1e-5                   # 权重衰减
GRAD_CLIP = 1.0                       # 梯度裁剪阈值
UPDATE_FREQ = 4                       # 每执行多少步更新一次网络
MAX_PENDING_ACTIONS = 200              # 最大并发未完成动作数

# 模型与路径
PRETRAINED_MODEL_PATH = "logs/best_model.pth"   # 预训练模型加载路径
SAVE_DIR = "rl_logs"                            # 日志、模型、曲线保存目录
CHECKPOINT_FREQ = 5000                          # 检查点保存频率
DEBUG_SAMPLE_FREQ = 200                         # 调试信息采样频率
DEBUG_SAMPLE_ENABLE = True                      # 是否启用调试采样

# 其他
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED = 42

# ========================= 日志系统配置 =========================
def setup_logging(save_dir):
    """配置 logging，同时输出到控制台和文件"""
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, "train.log")

    logger = logging.getLogger('RL_Train')
    logger.setLevel(logging.DEBUG)   # 记录所有级别，控制台只输出 INFO 以上

    # 文件 Handler：记录 DEBUG 及以上
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    fh.setFormatter(fh_formatter)
    logger.addHandler(fh)

    # 控制台 Handler：记录 INFO 及以上
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)

    return logger

# ========================= 工具函数 =========================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model_input_from_state(state, device):
    """
    状态字典 -> 模型输入张量 (M * N, input_dim)
    """
    # req = state['req_feat']  # shape [2]
    # p = state['p_feat']      # shape [M, 2]
    # d = state['d_feat']      # shape [N, 2]
    # net = state['net_feat']  # shape [M, N, 1]
    #
    # M, N = p.shape[0], d.shape[0]
    #
    # req_expanded = req.unsqueeze(0).unsqueeze(0).expand(M, N, -1)
    # p_expanded = p.unsqueeze(1).expand(-1, N, -1)
    # d_expanded = d.unsqueeze(0).expand(M, -1, -1)
    # net_expanded = net
    #
    # combined = torch.cat([req_expanded, p_expanded, d_expanded, net_expanded], dim=-1)
    # batch_input = combined.view(-1, combined.shape[-1])
    # return batch_input.to(device)
    p = state['p_feat'].to(device)  # (M, 2)
    d = state['d_feat'].to(device)  # (N, 2)
    net = state['net_feat'].to(device)  # (M, N, 1)
    req = state['req_feat'].to(device)  # (2,)
    return p, d, net, req

# ========================= 经验回放缓冲区 =========================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return list(states), actions, rewards, list(next_states), dones

    def __len__(self):
        return len(self.buffer)

    def save(self, path):
        torch.save(list(self.buffer), path)

    def load(self, path):
        if os.path.exists(path):
            self.buffer = deque(torch.load(path), maxlen=self.buffer.maxlen)

# ========================= DQN Agent =========================
class DQNAgent:
    def __init__(self, env, model, target_model, optimizer, buffer, args, batch_size, logger):
        self.env = env
        self.model = model
        self.target_model = target_model
        self.optimizer = optimizer
        self.buffer = buffer
        self.args = args
        self.batch_size = batch_size
        self.logger = logger

        self.steps = 0
        self.episode_rewards = []
        self.current_episode_reward = 0.0
        self.pending_actions = {}

    def select_action(self, state):
        # eps = self.epsilon_by_step()
        # if random.random() < eps:
        #     return random.randrange(self.env.get_action_space_size())
        # else:
        #     with torch.no_grad():
        #         input_tensor = build_model_input_from_state(state, DEVICE)
        #         scores = self.model(input_tensor).squeeze(-1)
        #         q_values = -scores
        #         return torch.argmax(q_values).item()
        eps = self.epsilon_by_step()
        if random.random() < eps:
            return random.randrange(self.env.get_action_space_size())
        else:
            with torch.no_grad():
                p, d, net, req = build_model_input_from_state(state, DEVICE)
                scores = self.model(p, d, net, req)  # (M, N)
                q_values = -scores
                # 展平后取最大动作索引
                return torch.argmax(q_values.view(-1)).item()

    def epsilon_by_step(self):
        ratio = max(0, (self.args['epsilon_start'] - self.args['epsilon_end'])) / self.args['epsilon_decay']
        eps = self.args['epsilon_start'] - self.steps * ratio
        return max(self.args['epsilon_end'], eps)

    # def update(self):
    #     """从经验池中采样一批数据，更新 Q 网络"""
    #     if len(self.buffer) < self.batch_size:
    #         return 0.0, 0.0   # loss, grad_norm
    #
    #     # 1. 采样 batch
    #     try:
    #         states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
    #     except Exception as e:
    #         self.logger.error(f"Buffer sample failed: {e}\n{traceback.format_exc()}")
    #         return 0.0, 0.0
    #
    #     actions_t = torch.tensor(actions, device=DEVICE, dtype=torch.long)
    #     rewards_t = torch.tensor(rewards, device=DEVICE, dtype=torch.float32)
    #     dones_t = torch.tensor(dones, device=DEVICE, dtype=torch.bool)
    #
    #     action_dim = self.env.get_action_space_size()
    #
    #     # 2. 当前 Q 值
    #     pair_inputs = []
    #     for s in states:
    #         pair_input = build_model_input_from_state(s, DEVICE)
    #         pair_inputs.append(pair_input)
    #     all_pair_inputs = torch.cat(pair_inputs, dim=0)
    #     all_scores = self.model(all_pair_inputs).squeeze(-1)
    #     split_sizes = [action_dim] * len(states)
    #     q_values_list = torch.split(all_scores, split_sizes)
    #     q_values = torch.stack(q_values_list, dim=0)
    #     q_vals = - q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)
    #
    #     # 3. 目标 Q 值
    #     with torch.no_grad():
    #         non_final_mask = ~dones_t & torch.tensor([ns is not None for ns in next_states], device=DEVICE)
    #         non_final_indices = torch.where(non_final_mask)[0]
    #         non_final_next_states = [next_states[i] for i in non_final_indices.tolist()]
    #
    #         if len(non_final_next_states) > 0:
    #             next_pair_inputs = []
    #             for ns in non_final_next_states:
    #                 next_pair_input = build_model_input_from_state(ns, DEVICE)
    #                 next_pair_inputs.append(next_pair_input)
    #             all_next_inputs = torch.cat(next_pair_inputs, dim=0)
    #             all_next_scores = self.target_model(all_next_inputs).squeeze(-1)
    #             next_q_values_list = torch.split(all_next_scores, [action_dim] * len(non_final_next_states))
    #             next_q_values = torch.stack(next_q_values_list, dim=0)
    #             next_q_vals = - next_q_values.max(dim=1)[0]
    #         else:
    #             next_q_vals = torch.tensor([], device=DEVICE)
    #
    #     target_q_vals = torch.zeros(self.batch_size, device=DEVICE)
    #     target_q_vals[non_final_mask] = next_q_vals
    #     target_q_vals = rewards_t + GAMMA * target_q_vals
    #
    #     # 4. 计算损失并更新
    #     # loss = nn.MSELoss()(q_vals, target_q_vals)
    #     loss = nn.SmoothL1Loss()(q_vals, target_q_vals)  # 对大误差不敏感
    #     self.optimizer.zero_grad()
    #     loss.backward()
    #     grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
    #     self.optimizer.step()
    #
    #     return loss.item(), grad_norm.item()
    def update(self):
        """从经验池中采样一批数据，更新 Q 网络"""
        if len(self.buffer) < self.batch_size:
            return 0.0, 0.0

        # 1. 采样
        try:
            states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        except Exception as e:
            self.logger.error(f"Buffer sample failed: {e}")
            return 0.0, 0.0

        actions_t = torch.tensor(actions, device=DEVICE, dtype=torch.long)
        rewards_t = torch.tensor(rewards, device=DEVICE, dtype=torch.float32)
        dones_t = torch.tensor(dones, device=DEVICE, dtype=torch.bool)

        # 2. 计算当前 Q 值（逐状态前传，再堆叠）
        q_values_list = []
        for s in states:
            p, d, net, req = build_model_input_from_state(s, DEVICE)
            scores = self.model(p, d, net, req)  # (M, N)
            q_flat = -scores.view(-1)  # (M*N, )
            q_values_list.append(q_flat)
        q_values = torch.stack(q_values_list, dim=0)  # (batch_size, M*N)

        # 根据动作选取对应的 Q 值
        q_vals = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # 3. 计算目标 Q 值（只对非终止状态计算）
        with torch.no_grad():
            non_final_mask = ~dones_t & torch.tensor([ns is not None for ns in next_states], device=DEVICE)
            non_final_indices = torch.where(non_final_mask)[0]
            non_final_next_states = [next_states[i] for i in non_final_indices.tolist()]

            if len(non_final_next_states) > 0:
                next_q_list = []
                for ns in non_final_next_states:
                    p, d, net, req = build_model_input_from_state(ns, DEVICE)
                    scores = self.target_model(p, d, net, req)
                    next_q_flat = -scores.view(-1)
                    next_q_list.append(next_q_flat)
                next_q_values = torch.stack(next_q_list, dim=0)  # (K, M*N)
                next_q_vals = next_q_values.max(dim=1)[0]  # (K,)
            else:
                next_q_vals = torch.tensor([], device=DEVICE)

            target_q_vals = torch.zeros(self.batch_size, device=DEVICE)
            target_q_vals[non_final_mask] = next_q_vals
            target_q_vals = rewards_t + GAMMA * target_q_vals

        # 4. 计算损失并更新
        loss = nn.SmoothL1Loss()(q_vals, target_q_vals)
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
        self.optimizer.step()

        return loss.item(), grad_norm.item()

    def save_checkpoint(self, path):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps': self.steps,
            'episode_rewards': self.episode_rewards,
            'buffer': list(self.buffer.buffer),
            'args': self.args
        }
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved to {path} (step {self.steps})")

    def load_checkpoint(self, path, load_buffer=True):
        if os.path.exists(path):
            try:
                checkpoint = torch.load(path, map_location=DEVICE)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.steps = checkpoint['steps']
                self.episode_rewards = checkpoint['episode_rewards']
                if load_buffer and 'buffer' in checkpoint:
                    self.buffer.buffer = deque(checkpoint['buffer'], maxlen=self.buffer.buffer.maxlen)
                self.logger.info(f"Loaded checkpoint from {path}, steps={self.steps}")
                return True
            except Exception as e:
                self.logger.error(f"Failed to load checkpoint {path}: {e}\n{traceback.format_exc()}")
        return False

# ========================= 主训练函数 =========================
def train():
    # ---------- 初始化日志 ----------
    os.makedirs(SAVE_DIR, exist_ok=True)
    logger = setup_logging(SAVE_DIR)
    logger.info("=" * 60)
    logger.info("Starting DQN Training")
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Random seed: {RANDOM_SEED}")
    logger.info("Hyperparameters:")
    for key, val in locals().items():
        if key.isupper() and not key.startswith('_'):
            logger.info(f"  {key} = {val}")
    logger.info("=" * 60)

    set_seed(RANDOM_SEED)

    # 导入环境
    try:
        # from flexpd_env import FlexPDSimEnv
        # env = FlexPDSimEnv()
        from test_env import TestSimEnv
        env = TestSimEnv()
        logger.info("Environment loaded successfully.")
    except ImportError as e:
        logger.error(f"Failed to import FlexPDSimEnv: {e}")
        return

    # 构建模型
    # model = PDMatchingModel().to(DEVICE)
    # target_model = PDMatchingModel().to(DEVICE)
    model = PDGNNMatchingModel().to(DEVICE)
    target_model = PDGNNMatchingModel().to(DEVICE)

    if PRETRAINED_MODEL_PATH and os.path.exists(PRETRAINED_MODEL_PATH):
        try:
            model.load_state_dict(torch.load(PRETRAINED_MODEL_PATH, map_location=DEVICE))
            logger.info(f"Loaded pretrained model from {PRETRAINED_MODEL_PATH}")
        except Exception as e:
            logger.error(f"Failed to load pretrained model: {e}")

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    buffer = ReplayBuffer(BUFFER_CAPACITY)

    agent = DQNAgent(env, model, target_model, optimizer, buffer, args={
        'epsilon_start': EPSILON_START,
        'epsilon_end': EPSILON_END,
        'epsilon_decay': EPSILON_DECAY,
    }, batch_size=BATCH_SIZE, logger=logger)

    log_file = os.path.join(SAVE_DIR, "training_log.txt")
    debug_file = os.path.join(SAVE_DIR, "debug.txt")
    checkpoint_path = os.path.join(SAVE_DIR, "checkpoint.pt")
    best_model_path = os.path.join(SAVE_DIR, "best_model.pt")

    # 尝试加载 checkpoint
    agent.load_checkpoint(checkpoint_path, load_buffer=True)

    # 重置环境
    state = env.reset()
    episode_count = 0
    loss_history = []
    step_rewards = []

    # 准备进度条
    logger.info("Training loop started.")
    pbar = tqdm(total=TOTAL_STEPS, desc="Training", unit="step", ncols=120)

    update_flag = True
    check_flag = True

    # 主循环
    while agent.steps < TOTAL_STEPS:
        # ----- 处理已完成动作 -----
        try:
            completed = env.check_rewards()
        except Exception as e:
            logger.error(f"env.check_rewards() failed: {e}\n{traceback.format_exc()}")
            time.sleep(0.1)
            continue

        for (action_id, reward, done) in completed:
            if action_id not in agent.pending_actions:
                continue
            state_when_sent, action, step_sent, next_state = agent.pending_actions.pop(action_id)

            # 调试采样
            if DEBUG_SAMPLE_ENABLE and (step_sent % DEBUG_SAMPLE_FREQ == 0):
                with open(debug_file, 'a') as dbg:
                    dbg.write(f"\n========== Step {step_sent} Transition ==========\n")
                    dbg.write(f"Action: {action}\n")
                    dbg.write(f"Reward: {reward:.6f}\n")
                    dbg.write(f"Done: {done}\n")
                    # ---- 当前状态完整信息 ----
                    dbg.write("\n--- Current State ---\n")
                    state = state_when_sent
                    dbg.write(f"req_feat (shape {state['req_feat'].shape}): {state['req_feat'].tolist()}\n")
                    dbg.write(f"p_feat (shape {state['p_feat'].shape}):\n{state['p_feat'].tolist()}\n")
                    dbg.write(f"d_feat (shape {state['d_feat'].shape}):\n{state['d_feat'].tolist()}\n")
                    dbg.write(f"net_feat (shape {state['net_feat'].shape}):\n{state['net_feat'].tolist()}\n")
                    with torch.no_grad():
                        # input_t = build_model_input_from_state(state_when_sent, DEVICE)
                        # scores = agent.model(input_t).squeeze(-1)
                        # q_vals = -scores
                        # dbg.write(f"Q-values (first 10): {q_vals[:10].tolist()}\n")
                        p, d, net, req = build_model_input_from_state(state_when_sent, DEVICE)
                        scores = agent.model(p, d, net, req).squeeze(-1)  # (M, N)
                        q_vals = -scores
                        flat_q = q_vals.view(-1)  # 展平为一维
                        dbg.write(f"Q-values (first 10): {flat_q[:10].tolist()}\n")
                logger.debug(f"Debug sample written at step {step_sent}")

            # 防御：如果 next_state 为 None，则标记为终止状态（done=True）
            if next_state is None:
                done = True
            # 存入 buffer
            agent.buffer.push(state_when_sent, action, reward, next_state, done)
            agent.current_episode_reward += reward
            step_rewards.append(reward)

            if done:
                agent.episode_rewards.append(agent.current_episode_reward)
                avg_reward = np.mean(agent.episode_rewards[-100:]) if agent.episode_rewards else agent.current_episode_reward
                logger.info(
                    f"Step {agent.steps} | Episode {episode_count} finished | "
                    f"Reward: {agent.current_episode_reward:.2f} | "
                    f"Epsilon: {agent.epsilon_by_step():.3f} | "
                    f"Avg(100): {avg_reward:.2f}"
                )
                # # 写入传统 log
                # with open(log_file, 'a') as f:
                #     f.write(
                #         f"Step {agent.steps} | Episode {episode_count} finished | "
                #         f"Reward: {agent.current_episode_reward:.2f} | "
                #         f"Epsilon: {agent.epsilon_by_step():.3f} | "
                #         f"Avg(100): {avg_reward:.2f}"
                #     )
                agent.current_episode_reward = 0.0
                episode_count += 1
                state = env.reset()
                logger.debug("Environment reset for new episode.")

        # ----- 控制并发 -----
        if len(agent.pending_actions) >= MAX_PENDING_ACTIONS:
            time.sleep(0.001)
            continue

        # ----- 更新网络 -----
        if agent.steps % UPDATE_FREQ == 0 and len(agent.buffer) >= BATCH_SIZE:
            try:
                loss_val, grad_norm = agent.update()
                if loss_val is not None:
                    loss_history.append(loss_val)
                    # 获取最近一个已完成的动作的即时奖励（如果有）
                    last_reward = step_rewards[-1] if step_rewards else 0.0
                    logger.debug(
                        f"Update step {agent.steps}: loss={loss_val:.6f}, grad_norm={grad_norm:.6f}, last_reward={last_reward:.4f}")
            except Exception as e:
                logger.error(f"Agent update failed at step {agent.steps}: {e}\n{traceback.format_exc()}")

        # ----- 定期更新目标网络 -----
        if agent.steps % TARGET_UPDATE_FREQ == 0 and agent.steps > 0 and update_flag:
            agent.target_model.load_state_dict(agent.model.state_dict())
            logger.info(f"\nTarget network updated at step {agent.steps}")
            update_flag = False

        # ----- 定期保存 checkpoint -----
        if agent.steps % CHECKPOINT_FREQ == 0 and agent.steps > 0 and check_flag:
            agent.save_checkpoint(checkpoint_path)
            torch.save(agent.model.state_dict(), best_model_path)
            logger.info(f"\nModel saved to {best_model_path} at step {agent.steps}")
            check_flag = False


        # ----- 获取最新状态并执行动作 -----
        try:
            state = env.get_state()
        except Exception as e:
            logger.error(f"env.get_state() failed: {e}\n{traceback.format_exc()}")
            time.sleep(0.1)
            continue

        if state is None:
            if agent.pending_actions:
                time.sleep(0.001)
                continue
            else:
                state = env.reset()
                logger.debug("State was None, reset environment.")
                continue

        # 选择动作
        try:
            action = agent.select_action(state)
            action_id = env.take_action(action)
        except Exception as e:
            logger.error(f"Action selection or env.take_action failed: {e}\n{traceback.format_exc()}")
            time.sleep(0.1)
            continue

        # 获取后续状态并记录
        next_state = env.get_state()
        agent.pending_actions[action_id] = (state, action, agent.steps, next_state)
        agent.steps += 1
        update_flag = True
        check_flag = True

        # 更新进度条
        pbar.update(1)
        avg_loss = np.mean(loss_history[-20:]) if loss_history else 0.0
        avg_reward = np.mean(step_rewards[-20:]) if step_rewards else 0.0
        pbar.set_postfix({
            'eps': f"{agent.epsilon_by_step():.3f}",
            'avg_loss': f"{avg_loss:.4f}",
            'avg_reward': f"{avg_reward:.4f}",
            'pend': len(agent.pending_actions),
            'buf': len(agent.buffer)
        })

        # 定期输出训练状态（每50步）
        # if agent.steps % 50 == 0:
        #     avg_loss = np.mean(loss_history[-20:]) if loss_history else 0.0
        #     avg_reward = np.mean(step_rewards[-20:]) if step_rewards else 0.0
        #     logger.info(
        #         f"Step {agent.steps} | eps={agent.epsilon_by_step():.3f} | "
        #         f"loss(avg20)={avg_loss:.4f} | reward(avg20)={avg_reward:.4f} | "
        #         f"buffer={len(agent.buffer)} | pending={len(agent.pending_actions)}"
        #     )

        time.sleep(0.001)  # 控制频率

    # 训练结束
    pbar.close()
    logger.info("Training finished. Saving final models and plots...")
    agent.save_checkpoint(checkpoint_path)
    torch.save(agent.model.state_dict(), best_model_path)

    # 绘制曲线
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        if loss_history:
            axes[0,0].plot(loss_history)
            axes[0,0].set_title("Loss")
            axes[0,0].set_xlabel("Update step")
        if agent.episode_rewards:
            axes[0,1].plot(agent.episode_rewards)
            axes[0,1].set_title("Episode Total Reward")
            axes[0,1].set_xlabel("Episode")
        if len(step_rewards) > 100:
            moving_avg = np.convolve(step_rewards, np.ones(100)/100, mode='valid')
            axes[1,0].plot(moving_avg)
            axes[1,0].set_title("Step Reward (MA100)")
            axes[1,0].set_xlabel("Step")
        eps_curve = [max(EPSILON_END, EPSILON_START - i*(EPSILON_START-EPSILON_END)/EPSILON_DECAY) for i in range(TOTAL_STEPS)]
        axes[1,1].plot(eps_curve[:len(step_rewards)])
        axes[1,1].set_title("Epsilon Decay")
        axes[1,1].set_xlabel("Step")
        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_DIR, "training_curves.png"), dpi=150)
        logger.info(f"Curves saved in {SAVE_DIR}")
    except Exception as e:
        logger.error(f"Plot generation failed: {e}")

    # =================== 新增：保存数据点为 CSV ===================
    try:
        import csv
        # 1. 保存 loss
        if loss_history:
            with open(os.path.join(SAVE_DIR, "loss.csv"), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["update_step", "loss"])
                for i, val in enumerate(loss_history):
                    writer.writerow([i, val])
            logger.info(f"Loss data saved to loss.csv (size={len(loss_history)})")

        # 2. 保存 episode rewards
        if agent.episode_rewards:
            with open(os.path.join(SAVE_DIR, "episode_rewards.csv"), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "total_reward"])
                for i, val in enumerate(agent.episode_rewards):
                    writer.writerow([i, val])
            logger.info(f"Episode rewards saved to episode_rewards.csv (size={len(agent.episode_rewards)})")

        # 3. 保存 step rewards 和对应的 epsilon
        if step_rewards:
            # 注意：step_rewards 的长度等于执行的总步数（可能小于 TOTAL_STEPS）
            steps_count = len(step_rewards)
            eps_curve_actual = eps_curve[:steps_count]  # 截取实际步数的 epsilon
            with open(os.path.join(SAVE_DIR, "step_rewards.csv"), 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["step", "reward", "epsilon"])
                for i in range(steps_count):
                    writer.writerow([i, step_rewards[i], eps_curve_actual[i]])
            logger.info(f"Step rewards saved to step_rewards.csv (size={steps_count})")
    except Exception as e:
        logger.error(f"Saving data points failed: {e}\n")

    logger.info("All done.")


if __name__ == "__main__":
    train()
