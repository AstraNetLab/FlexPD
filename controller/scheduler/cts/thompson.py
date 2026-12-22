"""Neural Thompson Sampling + Tabular Thompson Sampling（后备）。"""
import os
import pickle
import logging
import numpy as np
import torch
from typing import Optional

from .model import NeuralTSModel


# ============================================================================
# Neural Thompson Sampling
# ============================================================================

class NeuralThompsonSampling:
    def __init__(self, state_dim: int = 16, num_strategies: int = 6,
                 hidden: int = 32, lr: float = 1e-3,
                 buffer_size: int = 2000, batch_size: int = 32,
                 update_every: int = 32, l2_coef: float = 1e-4,
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.state_dim = state_dim
        self.num_strategies = num_strategies
        self.batch_size = batch_size
        self.update_every = update_every
        self.buffer_size = buffer_size
        self.l2_coef = l2_coef

        self.model = NeuralTSModel(state_dim, num_strategies, hidden).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.buffer = []
        self.steps_since_update = 0
        self.total_updates = 0
        self.loss_history = []

    def select(self, state: np.ndarray) -> int:
        self.model.eval()
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            mean, log_std = self.model(s)
            std = torch.exp(log_std)
            samples = mean + std * torch.randn_like(mean)
            return int(torch.argmax(samples, dim=-1).item())

    def update(self, state: np.ndarray, strategy_id: int, reward: float):
        reward = float(np.clip(reward, 0.0, 1.0))
        self.buffer.append((state, int(strategy_id), reward))
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)
        self.steps_since_update += 1
        if (self.steps_since_update >= self.update_every
                and len(self.buffer) >= self.batch_size):
            self._train_step()
            self.steps_since_update = 0

    def _train_step(self):
        n = min(self.batch_size, len(self.buffer))
        idx = np.random.choice(len(self.buffer), n, replace=False)
        batch = [self.buffer[i] for i in idx]

        states = torch.tensor(np.stack([b[0] for b in batch]),
                              dtype=torch.float32, device=self.device)
        strategy_ids = torch.tensor([b[1] for b in batch],
                                     dtype=torch.long, device=self.device)
        rewards = torch.tensor([b[2] for b in batch],
                                dtype=torch.float32, device=self.device)

        self.model.train()
        mean, log_std = self.model(states)
        std = torch.exp(log_std)
        mean_a = mean.gather(1, strategy_ids.unsqueeze(1)).squeeze(1)
        std_a = std.gather(1, strategy_ids.unsqueeze(1)).squeeze(1)

        nll = ((rewards - mean_a) ** 2) / (2 * std_a ** 2 + 1e-6) \
              + torch.log(std_a + 1e-6)
        l2 = sum(p.pow(2).sum() for p in self.model.parameters()) * self.l2_coef
        loss = nll.mean() + l2

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        self.total_updates += 1
        self.loss_history.append(loss.item())
        if len(self.loss_history) > 1000:
            self.loss_history.pop(0)

    def save(self, path: str):
        """保存模型 + bucket_edges 到同一个文件。"""
        from .state import save_bucket_edges

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        bucket_edges = save_bucket_edges()   # list of list 或 None

        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "buffer": self.buffer[-500:],
            "total_updates": self.total_updates,
            "loss_history": self.loss_history[-200:],
            "bucket_edges": bucket_edges,   # ★ 新增
        }, path)
        logging.info("[NeuralTS] saved to %s (updates=%d, edges=%s)",
                     path, self.total_updates,
                     "yes" if bucket_edges else "no")

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            logging.info("[NeuralTS] no checkpoint at %s", path)
            return False
        try:
            # ★ weights_only=False 允许加载 numpy 等对象
            ckpt = torch.load(path, map_location=self.device,
                              weights_only=False)
            self.model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            if "buffer" in ckpt:
                self.buffer = ckpt["buffer"]
            self.total_updates = ckpt.get("total_updates", 0)
            self.loss_history = ckpt.get("loss_history", [])

            # ★ 恢复 bucket_edges
            if "bucket_edges" in ckpt and ckpt["bucket_edges"] is not None:
                from .state import load_bucket_edges
                load_bucket_edges(ckpt["bucket_edges"])

            logging.info("[NeuralTS] loaded %s (updates=%d)",
                         path, self.total_updates)
            return True
        except Exception as e:
            logging.error("[NeuralTS] load failed: %s", e)
            return False


# ============================================================================
# Tabular Thompson Sampling（后备）
# ============================================================================

class TabularThompsonSampling:
    def __init__(self, num_buckets: int = 256, num_strategies: int = 6,
                 alpha_init: float = 1.0, beta_init: float = 1.0):
        self.num_buckets = num_buckets
        self.num_strategies = num_strategies
        self.alpha = np.full((num_buckets, num_strategies), alpha_init,
                              dtype=np.float64)
        self.beta = np.full((num_buckets, num_strategies), beta_init,
                             dtype=np.float64)
        self.rng = np.random.default_rng()

    def select(self, state_or_bucket) -> int:
        bucket = int(state_or_bucket)
        samples = [
            self.rng.beta(self.alpha[bucket, k], self.beta[bucket, k])
            for k in range(self.num_strategies)
        ]
        return int(np.argmax(samples))

    def update(self, state_or_bucket, strategy_id: int, reward: float):
        bucket = int(state_or_bucket)
        reward = float(np.clip(reward, 0.0, 1.0))
        self.alpha[bucket, strategy_id] += reward
        self.beta[bucket, strategy_id] += (1.0 - reward)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"alpha": self.alpha, "beta": self.beta}, f)
        logging.info("[TabularTS] saved to %s", path)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
            self.alpha = d["alpha"]
            self.beta = d["beta"]
            logging.info("[TabularTS] loaded from %s", path)
            return True
        except Exception as e:
            logging.error("[TabularTS] load failed: %s", e)
            return False