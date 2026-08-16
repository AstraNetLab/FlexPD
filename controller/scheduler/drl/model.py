# controller/scheduler/drl/model.py
"""PD 匹配 MLP 模型（PDMatchingModel）。

从 test/drl/model.py 的 PDMatchingModel 移植，适配新的 9 维 state 布局。
每个 (p, d) 配对拼接成 9 维向量：
  [req_rank(1), p_flops_rank, p_load, p_distance(3),
   d_membw_rank, d_load, d_distance(3), net_latency_rank, net_bandwidth_rank(2)]
  = 1 + 3 + 3 + 2 = 9 维

输出：该配对的分数（越小表示越优）。
"""
import torch
import torch.nn as nn


class PDMatchingModel(nn.Module):
    """多层全连接 + ReLU + Dropout 的配对打分模型。

    输入：(batch_size * num_pairs, input_dim) 或 (batch_size, num_pairs, input_dim)
    输出：配对分数（越小表示越优）。
    """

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
        返回: (batch_size, num_pairs) 的分数（越小表示该配对越优）。
        单样本时返回 (num_pairs,)。
        """
        original_shape = x.shape
        if len(original_shape) == 3:
            batch_size, num_pairs, _ = original_shape
            x = x.view(-1, original_shape[-1])          # (B*N, D)
            scores = self.net(x).squeeze(-1)            # (B*N,)
            return scores.view(batch_size, num_pairs)   # (B, N)
        elif len(original_shape) == 2:
            return self.net(x).squeeze(-1)              # (N,)
        else:
            raise ValueError(f"Unsupported input shape: {original_shape}")
