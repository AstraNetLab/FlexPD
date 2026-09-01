"""PD 匹配 MLP 模型（无 Dropout，用于监督学习推理）。"""
import torch
import torch.nn as nn


class PDMatchingModel(nn.Module):
    def __init__(self, input_dim=9, hidden_dims=None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 256, 128]
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        original_shape = x.shape
        if len(original_shape) == 3:
            batch_size, num_pairs, _ = original_shape
            x = x.view(-1, original_shape[-1])
            scores = self.net(x).squeeze(-1)
            return scores.view(batch_size, num_pairs)
        elif len(original_shape) == 2:
            return self.net(x).squeeze(-1)
        else:
            raise ValueError(f"Unsupported input shape: {original_shape}")