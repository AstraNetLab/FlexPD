"""
model.py - PD匹配模型定义（与监督学习版本完全一致）
可直接加载之前训练好的 .pth 权重文件，用于强化学习中作为Q网络。
"""
import torch
import torch.nn as nn

class PDMatchingModel(nn.Module):
    """
    输入：每个请求与每个 (p,d) 配对的特征向量（拼接）
    输出：该配对的分数（越小表示越优）
    网络结构：多层全连接 + BatchNorm + ReLU + Dropout
    """
    def __init__(self, input_dim=7, hidden_dims=[128, 256, 128], dropout=0.0):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            # layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            # layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))   # 输出标量分数
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        x: (batch_size, num_pairs, input_dim) 或 (batch_size * num_pairs, input_dim)
        返回: (batch_size, num_pairs) 的分数（越小表示该配对越优）
        """
        original_shape = x.shape
        if len(original_shape) == 3:
            x = x.view(-1, original_shape[-1])
        scores = self.net(x)          # (total, 1)
        if len(original_shape) == 3:
            scores = scores.view(original_shape[0], original_shape[1])
        return scores


class PDGNNMatchingModel(nn.Module):
    """
    轻量级二分图GNN，支持任意M,N
    输入维度固定为：p_feat:(M,2), d_feat:(N,2), net_feat:(M,N,1), req_feat:(2,)
    """

    def __init__(self, p_dim=2, d_dim=2, net_dim=1, req_dim=2,
                 hidden_dim=64, num_layers=2, dropout=0.0):
        super().__init__()
        self.num_layers = num_layers

        # ----- 1. 特征投影层（把低维映射到高维隐藏空间）-----
        self.p_proj = nn.Linear(p_dim, hidden_dim)
        self.d_proj = nn.Linear(d_dim, hidden_dim)
        self.net_proj = nn.Linear(net_dim, hidden_dim)  # 1维 -> H维
        self.req_encoder = nn.Sequential(
            nn.Linear(req_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # ----- 2. 消息传递层（交叉聚合）-----
        self.msg_p2d = nn.Linear(hidden_dim, hidden_dim)  # P发往D的消息
        self.msg_d2p = nn.Linear(hidden_dim, hidden_dim)  # D发往P的消息

        # 更新节点（拼接旧状态+消息，过MLP）
        self.update_p = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        self.update_d = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )

        # LayerNorm加速收敛
        self.norm_p = nn.LayerNorm(hidden_dim)
        self.norm_d = nn.LayerNorm(hidden_dim)

        # ----- 3. 最终打分MLP（输入 = P + D + 边 + 请求 = 4H）-----
        self.score_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, p_feat, d_feat, net_feat, req_feat):
        M, N = p_feat.size(0), d_feat.size(0)

        p_h = self.p_proj(p_feat)  # (M, H)
        d_h = self.d_proj(d_feat)  # (N, H)
        net_h = self.net_proj(net_feat)  # (M, N, H)
        req_h = self.req_encoder(req_feat).unsqueeze(0).unsqueeze(0)  # (1, 1, H)

        for _ in range(self.num_layers):
            # ----- Prefill -> Decode 消息聚合 -----
            # 每个 Prefill 生成消息
            msg_p2d = self.msg_p2d(p_h)  # (M, H)
            # 对所有 Prefill 求平均，保持维度 (1, H)
            agg_p2d = msg_p2d.mean(dim=0, keepdim=True)  # (1, H)
            # 复制给所有 Decode 节点
            agg_p2d = agg_p2d.expand(N, -1)  # (N, H)
            # 拼接并更新 Decode
            d_h_new = self.update_d(torch.cat([d_h, agg_p2d], dim=-1))
            d_h = self.norm_d(d_h + d_h_new)

            # ----- Decode -> Prefill 消息聚合 -----
            msg_d2p = self.msg_d2p(d_h)  # (N, H)
            agg_d2p = msg_d2p.mean(dim=0, keepdim=True)  # (1, H)
            agg_d2p = agg_d2p.expand(M, -1)  # (M, H)
            p_h_new = self.update_p(torch.cat([p_h, agg_d2p], dim=-1))
            p_h = self.norm_p(p_h + p_h_new)

        # 后续扩展和打分
        req_exp = req_h.expand(M, N, -1)  # (M, N, H)
        p_exp = p_h.unsqueeze(1).expand(-1, N, -1)  # (M, N, H)
        d_exp = d_h.unsqueeze(0).expand(M, -1, -1)  # (M, N, H)

        combined = torch.cat([p_exp, d_exp, net_h, req_exp], dim=-1)  # (M,N,4H)
        scores = self.score_mlp(combined).squeeze(-1)  # (M, N)
        return scores
