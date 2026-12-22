"""训练步骤：bandit 回归 + Double DQN。

bandit: Q(s, a) → r（当前 reward，无时序，reward 延迟回填后用 Smooth L1 直接回归）
ddqn:   Q(s, a) → r + γ·max_{a'} Q_target(s', a')（时序回报，在线网络选动作、
        target 网络评估价值，解决 DQN 过估计；done=True 时 next target 清零）
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def train_step_bandit(model, buffer, opt, batch_size: int, device: str = "cpu") -> float:
    """单步 bandit 回归：Q(s, a) → r。"""
    s, pf, mask, a, r = buffer.sample(batch_size)
    if not pf:
        return 0.0
    s = torch.from_numpy(np.stack(s)).to(device)
    pf = torch.from_numpy(np.stack(pf)).to(device)
    mask = torch.from_numpy(np.stack(mask)).to(device)
    a = torch.from_numpy(np.array(a, dtype=np.int64)).to(device)
    r = torch.from_numpy(np.array(r, dtype=np.float32)).to(device)

    Q = model(s, pf, mask)                              # (B, N)
    q_pred = Q.gather(1, a.unsqueeze(1)).squeeze(1)     # (B,)
    loss = F.smooth_l1_loss(q_pred, r)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def train_step_ddqn(
    model,
    target_model,
    buffer,
    opt,
    batch_size: int,
    gamma: float = 0.99,
    device: str = "cpu",
) -> float:
    """Double DQN 单步。

    Double DQN 解决 DQN 的过估计问题：
    - 在线网络选下一个状态的最优动作: a* = argmax_a Q_online(s', a)
    - target 网络评估该动作的价值:   Q_target(s', a*)
    - target = r + γ · (1 - done) · Q_target(s', a*)

    有 mask：把无效动作的 Q 值先置 -inf，argmax 自然跳过它们。
    """
    samples = buffer.sample_transitions(batch_size)
    if not samples:
        return 0.0

    s = torch.from_numpy(np.stack([x["s"] for x in samples])).to(device)
    pf = torch.from_numpy(np.stack([x["pf"] for x in samples])).to(device)
    mask = torch.from_numpy(np.stack([x["mask"] for x in samples])).to(device)
    a = torch.from_numpy(np.array([x["a"] for x in samples], dtype=np.int64)).to(device)
    r = torch.from_numpy(np.array([x["r"] for x in samples], dtype=np.float32)).to(device)
    s_next = torch.from_numpy(np.stack([x["s_next"] for x in samples])).to(device)
    pf_next = torch.from_numpy(np.stack([x["pf_next"] for x in samples])).to(device)
    mask_next = torch.from_numpy(np.stack([x["mask_next"] for x in samples])).to(device)
    done = torch.from_numpy(np.array([x["done"] for x in samples], dtype=np.float32)).to(device)

    # 当前 Q 值: Q(s, pf, a)
    Q_cur = model(s, pf, mask).gather(1, a.unsqueeze(1)).squeeze(1)  # (B,)

    # Double DQN target:
    # 1) 在线网络选 a* = argmax_a Q_online(pf', a)
    with torch.no_grad():
        Q_next_online = model(s_next, pf_next, mask_next)
        # mask 外的动作置 -inf，argmax 自然选有效动作
        Q_next_online = Q_next_online.masked_fill(~mask_next, float("-inf"))
        best_a = Q_next_online.argmax(1, keepdim=True)  # (B, 1)

        # 2) target 网络评估: Q_target(pf', a*)
        Q_next_target = target_model(s_next, pf_next, mask_next)
        Q_next_target = Q_next_target.masked_fill(~mask_next, 0.0)
        next_val = Q_next_target.gather(1, best_a).squeeze(1)  # (B,)

        # 3) 组装 target: done=True 时 next_val 被清零
        target = r + gamma * (1.0 - done) * next_val

    loss = F.smooth_l1_loss(Q_cur, target)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())
