"""CTS 主调度器（支持 Neural TS / Tabular TS + 周期同步 + fixed 基线）。

关键特性：
  · learning_model + deployed_model 双模型，周期同步
  · 在线探索期（online_warmup_steps）
  · 等值池随机（avoid herding）
  · 完整 metrics 记录（state / token / pool / 网络快照）
"""
import os
import time
import pickle
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask

from . import state as _state
from .config import CTSConfig
from .state import extract_state, state_bucket
from .strategies import (
    set_active_strategies, get_num_strategies, score_all_pairs
)
from .reward import BucketStats, compute_base_reward, normalize_reward
from .thompson import NeuralThompsonSampling, TabularThompsonSampling
from .metrics import OnlineMetrics


_INSTANCE: Optional["Algorithm"] = None


def get_instance() -> Optional["Algorithm"]:
    return _INSTANCE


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

        self.config = _state.get_config() or CTSConfig()

        # ★ 初始化策略池
        set_active_strategies(self.config.enabled_strategies)
        self.num_strategies = get_num_strategies()

        algo_type = self.config.algorithm
        self.use_neural = (algo_type == "neural_ts")

        if self.use_neural:
            self.ts = NeuralThompsonSampling(
                state_dim=self.config.state_dim,
                num_strategies=self.num_strategies,
                hidden=self.config.hidden,
                lr=self.config.learning_rate,
                buffer_size=self.config.buffer_size,
                batch_size=self.config.batch_size,
                update_every=self.config.update_every,
                l2_coef=self.config.l2_coef,
                device=self.config.device,
            )
            self.ts_deployed = NeuralThompsonSampling(
                state_dim=self.config.state_dim,
                num_strategies=self.num_strategies,
                hidden=self.config.hidden,
                lr=self.config.learning_rate,
                buffer_size=self.config.buffer_size,
                batch_size=self.config.batch_size,
                update_every=self.config.update_every,
                l2_coef=self.config.l2_coef,
                device=self.config.device,
            )
            self.ts_deployed.model.load_state_dict(self.ts.model.state_dict())
            self.ts_deployed.model.eval()
        else:
            self.ts = TabularThompsonSampling(
                num_buckets=self.config.num_buckets,
                num_strategies=self.num_strategies,
                alpha_init=self.config.alpha_init,
                beta_init=self.config.beta_init,
            )
            self.ts_deployed = self.ts

        self.stats = BucketStats(
            mode=self.config.stats_update_mode,
            ema_alpha=self.config.stats_ema_alpha,
        )

        self.pending: Dict[str, dict] = {}
        self.total_requests = 0
        self.reward_step = 0

        self.steps_since_sync = 0
        self.sync_count = 0

        self.metrics = OnlineMetrics(
            log_path=self.config.metrics_path,
            flush_every=self.config.metrics_flush_every,
            details_path=self.config.details_path,
            details_flush_every=self.config.details_flush_every,
        )

        self._load_state()

        logging.info(
            "[CTS] initialized | algo=%s state_dim=%d strategies=%d "
            "active=%s stats_mode=%s online_learning=%s "
            "warmup=%d sync_interval=%d save=%s",
            algo_type, self.config.state_dim, self.num_strategies,
            self.config.enabled_strategies,
            self.config.stats_update_mode,
            self.config.online_learning,
            self.config.online_warmup_steps,
            self.config.sync_interval,
            self.config.save_path,
        )

    # ---------- 持久化 ----------

    def _stats_path(self):
        return self.config.save_path.replace(".pt", "_stats.pkl")

    def _load_state(self):
        path = self.config.save_path
        if not path or not os.path.exists(path):
            logging.info("[CTS] no state at %s, starting fresh", path)
            return
        self.ts.load(path)
        if self.use_neural:
            self.ts_deployed.model.load_state_dict(self.ts.model.state_dict())
            self.ts_deployed.model.eval()

        stat_path = self._stats_path()
        if os.path.exists(stat_path):
            try:
                with open(stat_path, "rb") as f:
                    d = pickle.load(f)
                self.stats.load_dict(d.get("stats"))
                self.total_requests = d.get("total_requests", 0)
                self.reward_step = d.get("reward_step", 0)
                self.steps_since_sync = d.get("steps_since_sync", 0)
                self.sync_count = d.get("sync_count", 0)
                logging.info(
                    "[CTS] stats restored (mode=%s, requests=%d, sync_count=%d)",
                    self.stats.mode, self.total_requests, self.sync_count,
                )
            except Exception as e:
                logging.error("[CTS] stat load failed: %s", e)

    def save_state(self):
        path = self.config.save_path
        if not path:
            return
        try:
            self.metrics.flush()
            self.ts.save(path)
            stat_path = self._stats_path()
            with open(stat_path, "wb") as f:
                pickle.dump({
                    "stats": self.stats.to_dict(),
                    "total_requests": self.total_requests,
                    "reward_step": self.reward_step,
                    "steps_since_sync": self.steps_since_sync,
                    "sync_count": self.sync_count,
                }, f)
        except Exception as e:
            logging.error("[CTS] save failed: %s", e)

    # ---------- 同步 ----------

    def _maybe_sync(self) -> bool:
        if not self.use_neural:
            return False
        if self.steps_since_sync < self.config.sync_interval:
            return False

        self.ts_deployed.model.load_state_dict(self.ts.model.state_dict())
        self.ts_deployed.model.eval()
        self.steps_since_sync = 0
        self.sync_count += 1

        logging.info(
            "[CTS] ** SYNC #%d ** at reward_step=%d (learning_updates=%d)",
            self.sync_count, self.reward_step, self.ts.total_updates,
        )
        return True

    # ---------- 调度 ----------

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        state_vec = extract_state(
            task.identifier, prefill_pools, decode_pools, network_states)
        bucket = state_bucket(state_vec)

        # ★ 选策略：探索期 vs 学习期
        in_warmup = (self.reward_step < self.config.online_warmup_steps)
        if in_warmup:
            strategy_id = int(np.random.randint(0, self.num_strategies))
        else:
            if self.use_neural:
                strategy_id = self.ts_deployed.select(state_vec)
            else:
                strategy_id = self.ts_deployed.select(bucket)

        # 打分
        scores, pairs = score_all_pairs(
            strategy_id, prefill_pools, decode_pools, network_states, state_vec)

        if not scores:
            return prefill_pools[0], decode_pools[0]

        # ★ 等值池随机
        scores_arr = np.array(scores)
        max_s = float(scores_arr.max())
        min_s = float(scores_arr.min())

        # 先看"与最优差 < tolerance"的候选
        if max_s > 1e-6:
            tolerance = self.config.equal_pool_tolerance * abs(max_s)
        else:
            tolerance = self.config.equal_pool_tolerance * (abs(max_s) + 1e-6)
        candidates = [k for k, s in enumerate(scores) if s >= max_s - tolerance]

        # 如果容忍度内只有 1 个，退回 topk_ratio
        if len(candidates) <= 1:
            threshold = max_s - (max_s - min_s) * self.config.topk_ratio
            candidates = [k for k, s in enumerate(scores) if s >= threshold]
            if not candidates:
                candidates = [int(np.argmax(scores_arr))]

        chosen_k = int(np.random.choice(candidates))
        i, j = pairs[chosen_k]

        # ---------- 提取 token 数 ----------
        ident = task.identifier
        input_idx = int(getattr(ident, "input_idx", 0))
        output_idx = int(getattr(ident, "output_idx", 0))
        input_tokens = input_idx + 1
        output_tokens = output_idx + 1

        # ---------- 池快照 ----------
        prefill_pool_ids = [p.pool_id for p in prefill_pools]
        decode_pool_ids = [d.pool_id for d in decode_pools]
        prefill_loads = [float(min(max(p.compute_load, 0.0), 1.0)) for p in prefill_pools]
        decode_loads = [float(min(max(d.compute_load, 0.0), 1.0)) for d in decode_pools]
        prefill_flops = [float(p.flops) for p in prefill_pools]
        decode_membw = [float(d.mem_bw) for d in decode_pools]

        # ---------- 网络快照 ----------
        net_latency = []
        net_bandwidth = []
        for ns in network_states.values():
            if ns.latency is not None and np.isfinite(ns.latency) and ns.latency < 1e5:
                net_latency.append(float(ns.latency))
                net_bandwidth.append(float(ns.bandwidth))

        # ---------- 记录 pending ----------
        self.pending[task.user_ip] = {
            "strategy_id": strategy_id,
            "state_vec": state_vec,
            "bucket": bucket,
            "chosen_i": i,
            "chosen_j": j,
            "task_id": getattr(task, "task_id", None),
            "input_idx": input_idx,
            "output_idx": output_idx,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "prefill_pool_ids": prefill_pool_ids,
            "decode_pool_ids": decode_pool_ids,
            "prefill_loads": prefill_loads,
            "decode_loads": decode_loads,
            "prefill_flops": prefill_flops,
            "decode_membw": decode_membw,
            "net_latency": net_latency,
            "net_bandwidth": net_bandwidth,
            "num_candidates": len(pairs),
            "in_warmup": in_warmup,
        }

        self.total_requests += 1
        if self.total_requests % self.config.save_interval == 0:
            self.save_state()

        return prefill_pools[i], decode_pools[j]

    # ---------- 反馈 ----------

    async def receive_reward(self, user_ip: str, ttft: float, tpot: float = 0.0,
                              extra: Optional[Dict] = None):
        if user_ip not in self.pending:
            return

        info = self.pending.pop(user_ip)
        strategy_id = info["strategy_id"]
        state_vec = info["state_vec"]
        bucket = info["bucket"]

        r_base = compute_base_reward(ttft, self.config.ttft_slo)

        self.stats.update(bucket, r_base)

        if self.config.use_bucket_normalization:
            r_used = normalize_reward(
                r_base, bucket, self.stats,
                min_samples=self.config.min_samples_for_stats,
                sigmoid_scale=self.config.sigmoid_scale,
            )
        else:
            r_used = r_base

        if self.use_neural:
            if self.config.online_learning:
                self.ts.update(state_vec, strategy_id, r_used)
            buffer_size = len(self.ts.buffer)
            total_updates = self.ts.total_updates
        else:
            self.ts.update(bucket, strategy_id, r_used)
            buffer_size = 0
            total_updates = 0

        self.steps_since_sync += 1
        synced = self._maybe_sync()

        # 提取客户端 trace
        trace_input_tokens = None
        trace_output_tokens = None
        current_qps = None
        if extra is not None:
            trace_input_tokens = extra.get("trace_input_tokens")
            trace_output_tokens = extra.get("trace_output_tokens")
            current_qps = extra.get("current_qps")

        # 记录 detail
        detail = {
            "task_id": info["task_id"],
            "input_idx": info["input_idx"],
            "output_idx": info["output_idx"],
            "input_tokens": info["input_tokens"],
            "output_tokens": info["output_tokens"],
            "trace_input_tokens": trace_input_tokens,
            "trace_output_tokens": trace_output_tokens,
            "current_qps": current_qps,
            "ttft": ttft,
            "tpot": tpot,
            "chosen_i": info["chosen_i"],
            "chosen_j": info["chosen_j"],
            "prefill_pool_ids": info["prefill_pool_ids"],
            "decode_pool_ids": info["decode_pool_ids"],
            "state_vec": state_vec.tolist(),
            "prefill_loads": info["prefill_loads"],
            "decode_loads": info["decode_loads"],
            "prefill_flops": info["prefill_flops"],
            "decode_membw": info["decode_membw"],
            "net_latency": info["net_latency"],
            "net_bandwidth": info["net_bandwidth"],
            "num_candidates": info["num_candidates"],
            "in_warmup": info.get("in_warmup", False),
        }

        self.reward_step += 1
        self.metrics.record(
            step=self.reward_step,
            bucket=bucket,
            strategy=strategy_id,
            r_base=r_base,
            r_final=r_used,
            buffer_size=buffer_size,
            total_updates=total_updates,
            is_sync=synced,
            detail=detail,
        )