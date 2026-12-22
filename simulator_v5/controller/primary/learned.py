"""学习型一级调度（DDQN）：模型对 9 个槽位的 pair 特征打分后取 argmax。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple


# 模型单例缓存：避免每个 arrival 重复 torch.load
_SCORER_CACHE: Dict[str, object] = {}
_BANDIT_CACHE: Dict[str, object] = {}


def _get_loaded_scorer(model_path=None):
    """按路径懒加载 PairwiseScorer（DDQN 双塔），进程内缓存。"""
    if model_path is None:
        path = Path(__file__).resolve().parents[2] / "checkpoints" / "latest.pt"
    else:
        path = Path(model_path)
    key = str(path.resolve())
    if key not in _SCORER_CACHE:
        from ...rl.agents.ddqn import load_checkpoint
        _SCORER_CACHE[key] = load_checkpoint(path)
    return _SCORER_CACHE[key]


def _get_loaded_bandit(model_path=None):
    """按路径懒加载 PointwiseBanditScorer（点式 bandit），进程内缓存。"""
    if model_path is None:
        path = Path(__file__).resolve().parents[2] / "checkpoints_bandit" / "latest.pt"
    else:
        path = Path(model_path)
    key = str(path.resolve())
    if key not in _BANDIT_CACHE:
        from ...rl.agents.pointwise_bandit import load_checkpoint
        _BANDIT_CACHE[key] = load_checkpoint(path)
    return _BANDIT_CACHE[key]


def select_pair_learned(env, payload: dict, now_ms: float) -> Tuple[str, str]:
    """用已加载的 DDQN 模型在当前观察上选动作（mask 外的槽位不参与）。"""
    model = _get_loaded_scorer(getattr(env.args, "model_path", None))
    obs = env._build_observation(payload, now_ms)
    action = model.act(obs, deterministic=True)
    return env.pairs[action]


def select_pair_bandit(env, payload: dict, now_ms: float) -> Tuple[str, str]:
    """部署态 bandit：同网络取 argmax，无采样（与训练探针行为一致）。"""
    from ...rl.bandit_features import build_bandit_features, structural_mask
    model = _get_loaded_bandit(getattr(env.args, "model_path", None))
    obs = env._build_observation(payload, now_ms)
    feats = build_bandit_features(env, obs)
    action = model.act(feats, structural_mask(env, obs))
    return env.pairs[action]
