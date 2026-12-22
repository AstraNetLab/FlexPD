"""DPO 调度器（单文件实现）。

用法：
  ControllerService 里配置 default_algorithm: "dpo"，并通过 configure() 注入。

依赖：
  controller/scheduler/dpo_model.pt（由 run_final_paper.py 训练生成）
  或通过 yaml 里 checkpoint_path 指定。
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional

from common.schemas.identifier import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from models import DEFAULT_OUTPUT_TOKENS, estimate_kv_transfer_bytes


# ============================================================
# 模型结构（必须与训练时一致）
# ============================================================
class PolicyNet(nn.Module):
    def __init__(self, state_dim=12, cand_dim=4, hidden=64):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(16 + cand_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state, cand):
        B, K, _ = cand.shape
        h = self.state_enc(state).unsqueeze(1).expand(-1, K, -1)
        return self.head(torch.cat([h, cand], dim=-1)).squeeze(-1)


# ============================================================
# 配置
# ============================================================
@dataclass
class DPOConfig:
    checkpoint_path: str = "./dpo_model.pt"
    device: str = "cpu"
    # 1=argmax；2~8=从top-k均匀采样（避免 herding）
    sample_topk: int = 1
    # 兜底：模型加载失败时是否退化为随机
    fallback_random: bool = True

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return cls()
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


# ============================================================
# 特征提取（与训练时 compute_state / compute_cand_features 严格一致）
# ============================================================
def _safe_float(x, d=0.0):
    try:
        return float(x) if x is not None else d
    except Exception:
        return d


def _pool_get(pool, attr, default=0.0):
    """PoolInfo 对象或 dict 都能安全取属性。"""
    if isinstance(pool, dict):
        return _safe_float(pool.get(attr, default), default)
    return _safe_float(getattr(pool, attr, default), default)


def _pool_id(pool):
    if isinstance(pool, dict):
        return pool.get("pool_id", 0)
    return getattr(pool, "pool_id", 0)


def _pool_name(pool):
    """取池的模型名（对象或 dict 均可）"""
    if isinstance(pool, dict):
        return pool.get("model_name", "") or ""
    return getattr(pool, "model_name", "") or ""


def _ns_get(ns, attr, default=None):
    if isinstance(ns, dict):
        return ns.get(attr, default)
    return getattr(ns, attr, default)


def compute_state(task, prefill_pools, decode_pools, network_states):
    """12 维 state。"""
    ident = task.identifier

    pl = [min(max(_pool_get(p, "compute_load"), 0.0), 1.0) for p in prefill_pools] or [0.0]
    dl = [min(max(_pool_get(d, "compute_load"), 0.0), 1.0) for d in decode_pools] or [0.0]

    nl, nb = [], []
    for ns in network_states.values():
        lat = _safe_float(_ns_get(ns, "latency"), -1.0)
        bw = _safe_float(_ns_get(ns, "bandwidth"), 0.0)
        if 0 <= lat < 1e5:
            nl.append(lat)
        nb.append(bw)
    if not nl:
        nl = [0.0]
    if not nb:
        nb = [0.0]

    return np.array([
        ident.decode_input_tokens() / MAX_INPUT_TOKENS,
        ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS) / MAX_OUTPUT_TOKENS,
        float(np.mean(pl)), float(np.max(pl)), float(np.std(pl)),
        float(np.mean(dl)), float(np.max(dl)), float(np.std(dl)),
        float(np.mean(nl)) / 20.0, float(np.std(nl)) / 20.0,
        float(np.mean(nb)) / 1000.0, float(np.std(nb)) / 1000.0,   # 带宽单位 Mbps
    ], dtype=np.float32)


def compute_cand_features(task, prefill_pools, decode_pools, network_states):
    """(M*N, 4) cand features：M_p, M_d, M_n, B_hat。"""
    ident = task.identifier
    input_tokens = ident.decode_input_tokens()
    output_tokens = ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS)
    in_ratio = input_tokens / MAX_INPUT_TOKENS
    out_ratio = output_tokens / MAX_OUTPUT_TOKENS

    flops_list = [_pool_get(p, "flops", 1.0) for p in prefill_pools]
    membw_list = [_pool_get(d, "mem_bw", 1.0) for d in decode_pools]
    flops_max = max(flops_list) + 1e-8
    membw_max = max(membw_list) + 1e-8

    p_loads = np.array([min(max(_pool_get(p, "compute_load"), 0.0), 1.0) for p in prefill_pools])
    d_loads = np.array([min(max(_pool_get(d, "compute_load"), 0.0), 1.0) for d in decode_pools])

    net_map = {}
    for (pid_p, pid_d), ns in network_states.items():
        lat = _safe_float(_ns_get(ns, "latency"), 100.0)
        bw = _safe_float(_ns_get(ns, "bandwidth"), 1.0)
        net_map[(pid_p, pid_d)] = (lat, bw)

    M, N = len(prefill_pools), len(decode_pools)
    feats = np.zeros((M * N, 4), dtype=np.float32)

    for i, p in enumerate(prefill_pools):
        for j, d in enumerate(decode_pools):
            k = i * N + j
            p_cap = flops_list[i] / flops_max
            d_cap = membw_list[j] / membw_max
            M_p = 1.0 - abs(in_ratio - p_cap)
            M_d = 1.0 - abs(out_ratio - d_cap)

            lat, bw = net_map.get((_pool_id(p), _pool_id(d)), (100.0, 1.0))
            if lat > 1e5:
                lat = 100.0
            bw = max(bw, 0.01)                              # Mbps
            kv_bytes = estimate_kv_transfer_bytes(input_tokens, _pool_name(p))
            kv = (kv_bytes * 8.0) / (bw * 1e6 + 1e-8) + lat / 1000.0
            M_n = 1.0 / (1.0 + kv)

            new_p = p_loads.copy(); new_p[i] += 0.05
            new_d = d_loads.copy(); new_d[j] += 0.05
            B_hat = 1.0 - (float(np.var(new_p)) + float(np.var(new_d))) / 2.0

            feats[k] = [M_p, M_d, M_n, B_hat]

    return feats


# ============================================================
# 主调度器
# ============================================================
_STORE = None
_CONFIG: Optional[DPOConfig] = None
_INSTANCE: Optional["Algorithm"] = None


def configure(store, config: DPOConfig):
    global _STORE, _CONFIG
    _STORE = store
    _CONFIG = config
    _ = Algorithm()
    logging.info(f"[DPO] configured (checkpoint={config.checkpoint_path})")


def shutdown():
    logging.info("[DPO] shutdown")


class Algorithm:
    def __new__(cls):
        global _INSTANCE
        if _INSTANCE is None:
            _INSTANCE = super().__new__(cls)
        return _INSTANCE

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self.config = _CONFIG or DPOConfig()
        self.device = torch.device(self.config.device)
        self.rng = np.random.default_rng(42)
        self.policy = None
        self.total = 0
        self._load_model()

    def _load_model(self):
        path = self.config.checkpoint_path
        if not os.path.exists(path):
            logging.error(f"[DPO] checkpoint not found: {path}")
            return
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            cfg = ckpt.get("config", {})
            self.policy = PolicyNet(
                state_dim=cfg.get("state_dim", 12),
                cand_dim=cfg.get("cand_dim", 4),
                hidden=cfg.get("hidden", 64),
            ).to(self.device)
            self.policy.load_state_dict(ckpt["model"])
            self.policy.eval()
            logging.info(
                f"[DPO] loaded {path} "
                f"(beta={ckpt.get('beta', '?')}, "
                f"test_acc={ckpt.get('test_acc', '?')}, "
                f"mode={ckpt.get('mode', '?')})"
            )
        except Exception as e:
            logging.exception(f"[DPO] load failed: {e}")
            self.policy = None

    def select(self, prefill_pools, decode_pools, network_states, task):
        if not prefill_pools or not decode_pools:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)

        # 兜底：模型未加载成功
        if self.policy is None:
            if self.config.fallback_random:
                i = int(self.rng.integers(0, M))
                j = int(self.rng.integers(0, N))
                return prefill_pools[i], decode_pools[j]
            return prefill_pools[0], decode_pools[0]

        try:
            state = compute_state(task, prefill_pools, decode_pools, network_states)
            cand = compute_cand_features(task, prefill_pools, decode_pools, network_states)
        except Exception:
            logging.exception("[DPO] feature extraction failed, fallback to first pool")
            return prefill_pools[0], decode_pools[0]

        with torch.no_grad():
            s_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            c_t = torch.tensor(cand, dtype=torch.float32).unsqueeze(0).to(self.device)
            logits = self.policy(s_t, c_t).squeeze(0).cpu().numpy()

        topk = max(1, int(self.config.sample_topk))
        if topk >= M * N:
            idx = int(self.rng.integers(0, M * N))
        elif topk <= 1:
            idx = int(np.argmax(logits))
        else:
            top_idx = np.argsort(-logits)[:topk]
            idx = int(self.rng.choice(top_idx))

        self.total += 1
        if self.total % 500 == 0:
            logging.info(f"[DPO] total_calls={self.total}")

        return prefill_pools[idx // N], decode_pools[idx % N]

    async def receive_reward(self, user_ip, ttft, tpot=0.0, extra=None):
        """DPO 是离线训练，在线不更新。这里只保留接口兼容。"""
        pass