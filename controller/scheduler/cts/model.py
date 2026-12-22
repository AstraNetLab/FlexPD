"""Neural Thompson Sampling 的神经网络模型。"""
import torch
import torch.nn as nn


class NeuralTSModel(nn.Module):
    def __init__(self, state_dim=16, num_strategies=6, hidden=32):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, num_strategies)
        self.log_std_head = nn.Linear(hidden, num_strategies)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            self.mean_head.weight.mul_(0.01)
            self.mean_head.bias.fill_(0.5)
            self.log_std_head.weight.mul_(0.01)
            self.log_std_head.bias.fill_(0.0)

    def forward(self, state):
        h = self.shared(state)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(-3.0, 1.0)
        return mean, log_std