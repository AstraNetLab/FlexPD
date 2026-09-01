"""PD 匹配 MLP 模型（输出预测奖励，越大越好）。"""
import torch
import torch.nn as nn


class PDMatchingModel(nn.Module):
    def __init__(self, input_dim=9, hidden_dims=None, dropout=0.0):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 256, 128]
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        x: (batch_size, num_pairs, input_dim) 或 (batch_size * num_pairs, input_dim)
        返回: (batch_size, num_pairs) 的预测奖励（越大表示该配对越优）。
        """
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