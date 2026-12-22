import logging
import numpy as np
from typing import Optional

from .config import DataConfig
from .strategies import STRATEGY_REGISTRY
from .collector import DataCollector
from .fitness import compute_subitems, compute_fitness

_INSTANCE: Optional["Algorithm"] = None
_CONFIG: Optional[DataConfig] = None
_STORE = None


def set_config(store, config):
    global _STORE, _CONFIG
    _STORE = store
    _CONFIG = config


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

        self.config = _CONFIG or DataConfig()
        self.collector = DataCollector(self.config)
        self.rng = np.random.default_rng(self.config.seed)
        self.total = 0
        self._rr = 0

        name = self.config.collector_name
        if name not in STRATEGY_REGISTRY:
            raise ValueError(
                f"Unknown collector_name: {name}\n"
                f"可选: {list(STRATEGY_REGISTRY.keys())}"
            )
        self.strategy = STRATEGY_REGISTRY[name]

        logging.info(
            f"[Data] strategy={name} top_k={self.config.top_k} "
            f"save_path={self.config.save_path} "
            f"save_every={self.config.save_every} "
            f"max_per_file={self.config.max_per_file}"
        )

    def _compute_features(self, pp, dp, ns, task):
        try:
            M_p, M_d, M_n, B_hat = compute_subitems(pp, dp, ns, task)
            name = self.config.collector_name

            # strict：存 -cost 和原 cost
            if name == "fitness_strict":
                from .fitness import compute_cost_strict
                cost = compute_cost_strict(pp, dp, ns, task)
                return {
                    "M_p": M_p.tolist(), "M_d": M_d.tolist(),
                    "M_n": M_n.tolist(), "B_hat": B_hat.tolist(),
                    "F": (-cost).tolist(),
                    "strict_cost": cost.tolist(),
                    "weights": [0.8, 0.2],
                }

            if "fitness" in name:
                preset = None
                weight_mode = "fixed"
                if "time_based" in name:
                    weight_mode = "time_based"
                else:
                    preset = name.replace("fitness_", "")
                    if preset == "sample":
                        preset = "hand_tuned"
                F, _, w = compute_fitness(pp, dp, ns, task,
                                          weight_mode=weight_mode,
                                          preset=preset or "hand_tuned")
                return {
                    "M_p": M_p.tolist(), "M_d": M_d.tolist(),
                    "M_n": M_n.tolist(), "B_hat": B_hat.tolist(),
                    "F": F.tolist(), "weights": list(w),
                }

            return {
                "M_p": M_p.tolist(), "M_d": M_d.tolist(),
                "M_n": M_n.tolist(), "B_hat": B_hat.tolist(),
            }
        except Exception as e:
            logging.warning(f"[Data] compute_features failed: {e}")
            return {}

    def select(self, pp, dp, ns, task):
        if not pp or not dp:
            return None, None

        name = self.config.collector_name
        top_k = getattr(self.config, "top_k", 1)

        try:
            if name == "round_robin":
                i, j = self.strategy(
                    pp, dp, ns, task,
                    counter=self._rr, top_k=top_k, rng=self.rng,
                )
                self._rr += 1
            else:
                # 所有其他策略（random / 打分型）统一传 top_k + rng
                i, j = self.strategy(
                    pp, dp, ns, task, top_k=top_k, rng=self.rng,
                )
        except Exception:
            logging.exception(f"[Data] strategy {name} failed, fallback random")
            i = int(self.rng.integers(0, len(pp)))
            j = int(self.rng.integers(0, len(dp)))

        features = self._compute_features(pp, dp, ns, task)
        self.collector.record_decision(
            task, pp, dp, ns, i, j, name, features)
        self.collector.mark_decision_end(task.user_ip)

        self.total += 1
        if self.total % 200 == 0:
            logging.info(
                f"[Data] total_calls={self.total}, "
                f"saved={self.collector.total_saved}, "
                f"pending={len(self.collector.pending)}, "
                f"top_k={top_k}"
            )
        return pp[i], dp[j]

    async def receive_reward(self, user_ip, ttft, tpot=0.0, extra=None):
        self.collector.complete(user_ip, ttft, tpot, extra=extra)

    def save_now(self):
        try:
            self.collector.flush()
        except Exception:
            logging.exception("[Data] save_now failed")