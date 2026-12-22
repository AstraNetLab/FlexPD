import logging

import numpy as np
from typing import Dict, List, Optional, Tuple

from controller.store.pool_info import PoolInfo, PoolType
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask
from common.schemas.identifier import (
    InferenceIdentifier, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS,
)
from models import DEFAULT_OUTPUT_TOKENS, kv_tokens_per_second
from profile import ProfileStore


ABILITY_WEIGHT = 0.8
LOAD_WEIGHT = 0.2


def _clamp(value, lower: float = 0.0, upper: float = 1.0):
    if np.isscalar(value):
        return min(max(float(value), lower), upper)
    else:
        return np.clip(value, lower, upper)


def _capacity_loss(capacity_rank: float, request_rank: float) -> float:
    diff = _clamp(capacity_rank) - _clamp(request_rank)
    if diff >= 0:
        return _clamp(0.5 * diff)
    return _clamp(abs(diff))


class Algorithm:
    def __init__(self):
        self._counter = 0
        # 机器级 profile 预测器；由 SchedulerService 通过 configure 注入，
        # 未配置/未命中时保持 None，select() 自动回退到 flops / mem_bw 静态估算。
        self._profiles: Optional[ProfileStore] = None

    def configure(self, profile_config) -> None:
        """注入 profile 配置（由 SchedulerService 调用）。

        profile_config 为 dict 或带属性的配置对象；为 None 时禁用预测。
        """
        try:
            self._profiles = ProfileStore.from_config(profile_config)
        except Exception as exc:  # noqa: BLE001 - 预测器失败不应影响调度主流程
            logging.warning("pso_direct: 加载 profile 失败，回退静态估算: %s", exc)
            self._profiles = None

    def select(
        self,
        prefill_pools: List[PoolInfo],
        decode_pools: List[PoolInfo],
        network_states: Dict[Tuple[int, int], PoolNetworkState],
        task: SchedulingTask,
    ) -> Tuple[Optional[PoolInfo], Optional[PoolInfo]]:
        if not prefill_pools or not decode_pools:
            return None, None

        M, N = len(prefill_pools), len(decode_pools)
        ident: InferenceIdentifier = task.identifier

        # ===== 1. 提取原始数据 =====
        p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
        # PSO 按 [0,1] 截断负载：gateway 已不截断（保留过载信息），各调度器按需截断
        p_load = np.array(
            [min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32
        )

        d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
        d_load = np.array(
            [min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32
        )

        net_lat = np.full((M, N), np.inf, dtype=np.float32)
        net_bw = np.zeros((M, N), dtype=np.float32)
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns = network_states.get((p.pool_id, d.pool_id))
                if ns:
                    net_lat[i, j] = ns.latency
                    net_bw[i, j] = ns.bandwidth

        # 真实 token 数（v3 标识：input 8 token/档、output 1 token/档）
        # 用户未设定输出长度时，用 models 配置里的默认输出 token 数
        prompt_size = float(ident.decode_input_tokens())                     # 8 ~ 16384
        gen_size = float(ident.effective_output_tokens(DEFAULT_OUTPUT_TOKENS))  # 1 ~ 8192

        prompt_rank = _clamp(prompt_size / MAX_INPUT_TOKENS, 0.01, 0.99)
        decode_rank = _clamp(gen_size / MAX_OUTPUT_TOKENS, 0.01, 0.99)

        # ===== 2. 能力排名（归一化） =====
        p_rank = np.zeros_like(p_flops)
        if p_flops.max() > p_flops.min():
            p_rank = (p_flops - p_flops.min()) / (p_flops.max() - p_flops.min() + 1e-8)
        p_rank = _clamp(p_rank, 0.01, 0.99)

        d_rank = np.zeros_like(d_membw)
        if d_membw.max() > d_membw.min():
            d_rank = (d_membw - d_membw.min()) / (d_membw.max() - d_membw.min() + 1e-8)
        d_rank = _clamp(d_rank, 0.01, 0.99)

        bw_rank = np.zeros_like(net_bw)
        if net_bw.max() > net_bw.min():
            bw_rank = (net_bw - net_bw.min()) / (net_bw.max() - net_bw.min() + 1e-8)
        lat_rank = np.zeros_like(net_lat)
        finite_lat = net_lat[np.isfinite(net_lat)]
        if finite_lat.size > 0:
            lat_min, lat_max = finite_lat.min(), finite_lat.max()
            if lat_max > lat_min:
                lat_rank = 1.0 - (net_lat - lat_min) / (lat_max - lat_min + 1e-8)
            else:
                lat_rank = np.ones_like(net_lat)
        net_rank = _clamp(0.5 * bw_rank + 0.5 * lat_rank, 0.01, 0.99)
        net_rank[~np.isfinite(net_lat)] = 0.01

        # ===== 3. 预估时间比例（Alpha 权重） =====
        # Prefill / Decode 耗时优先用机器级拟合 profile 预测（按 pool.machine_id 定位），
        # 未启用 profile 或该机器无拟合数据时回退到原有 flops / mem_bw 静态估算，
        # 保证行为与改前完全一致。
        p_time = np.zeros(M, dtype=np.float32)
        for i, p in enumerate(prefill_pools):
            prof = self._profiles.get_ttft(p.machine_id) if self._profiles is not None else None
            if prof is not None:
                p_time[i] = prof.predict_ms(prompt_size) / 1000.0
            else:
                p_time[i] = prompt_size / (p_flops[i] + 1e-8)

        d_time = np.zeros(N, dtype=np.float32)
        for j, d in enumerate(decode_pools):
            prof = self._profiles.get_tpot(d.machine_id) if self._profiles is not None else None
            if prof is not None:
                # 单步 TPOT 预测（batch=1）× 生成 token 数，得到 decode 总耗时（秒）
                d_time[j] = gen_size * prof.predict_step_ms(batch_size=1, context_len=int(prompt_size)) / 1000.0
            else:
                d_time[j] = gen_size / (d_membw[j] + 1e-8)
        # 网络时间：带宽(Mbps) 折算成"每秒可传多少 token 的 KV"（models/ 里的 KV 模型），
        # 与 p_time / d_time 同量纲（token / 速率），避免单位不一致导致 alpha 失真
        net_time = np.full((M, N), 1e9, dtype=np.float32)
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                tps = kv_tokens_per_second(p.model_name, float(net_bw[i, j]))
                net_time[i, j] = prompt_size / tps if tps > 0 else 1e9
        net_time[~np.isfinite(net_time)] = 1e9
        total_time = p_time[:, None] + net_time + d_time[None, :]
        alpha_p = p_time[:, None] / (total_time + 1e-8)   # (M, N)
        alpha_d = d_time[None, :] / (total_time + 1e-8)   # (M, N)
        alpha_n = net_time / (total_time + 1e-8)          # (M, N)

        # ===== 4. 能力损失 =====
        p_loss = np.array([_capacity_loss(rank, prompt_rank) for rank in p_rank])  # (M,)
        d_loss = np.array([_capacity_loss(rank, decode_rank) for rank in d_rank])  # (N,)
        n_loss = np.array([[_capacity_loss(net_rank[i, j], prompt_rank) for j in range(N)] for i in range(M)])  # (M, N)

        # 正确广播：alpha_p (M,N) * p_loss[:, None] (M,1) -> (M,N)
        ability_loss = alpha_p * p_loss[:, None] + alpha_n * n_loss + alpha_d * d_loss[None, :]  # (M, N)

        # ===== 5. 负载损失（方差） =====
        p_delta_raw = prompt_size / (p_flops + 1e-8)
        p_delta = _clamp(p_delta_raw / (p_delta_raw.max() + 1e-8), 0.0, 1.0)

        d_delta_raw = gen_size / (d_membw + 1e-8)
        d_delta = _clamp(d_delta_raw / (d_delta_raw.max() + 1e-8), 0.0, 1.0)

        net_delta_raw = net_time.copy()
        net_delta_raw[~np.isfinite(net_delta_raw)] = 1e9
        net_delta = _clamp(net_delta_raw / (net_delta_raw.max() + 1e-8), 0.0, 1.0)
        net_delta[~np.isfinite(net_delta)] = 1.0

        # Prefill 方差
        p_load_sum = p_load.sum()
        p_load_sq_sum = (p_load ** 2).sum()
        p_var_after = np.zeros(M)
        for i in range(M):
            delta = p_delta[i]
            new_sum = p_load_sum + delta
            new_sq_sum = p_load_sq_sum + 2 * delta * p_load[i] + delta ** 2
            p_var_after[i] = new_sq_sum / M - (new_sum / M) ** 2
        p_var_mat = p_var_after[:, None]  # (M, 1)

        # Decode 方差
        d_load_sum = d_load.sum()
        d_load_sq_sum = (d_load ** 2).sum()
        d_var_after = np.zeros(N)
        for j in range(N):
            delta = d_delta[j]
            new_sum = d_load_sum + delta
            new_sq_sum = d_load_sq_sum + 2 * delta * d_load[j] + delta ** 2
            d_var_after[j] = new_sq_sum / N - (new_sum / N) ** 2
        d_var_mat = d_var_after[None, :]  # (1, N)

        # 网络方差
        # 基础负载：优先用注册时上报的"最大带宽"做绝对利用率 1 - bw/max_bw；
        # 若两侧池都未上报最大带宽，则退化为相对最大值的老逻辑
        net_base_load = np.ones((M, N), dtype=np.float32)
        has_max_bw = any(
            network_states.get((p.pool_id, d.pool_id)) is not None
            and network_states[(p.pool_id, d.pool_id)].max_bandwidth > 0
            for p in prefill_pools for d in decode_pools
        )
        if has_max_bw:
            for i, p in enumerate(prefill_pools):
                for j, d in enumerate(decode_pools):
                    ns = network_states.get((p.pool_id, d.pool_id))
                    if ns and ns.max_bandwidth > 0:
                        net_base_load[i, j] = 1.0 - _clamp(net_bw[i, j] / ns.max_bandwidth, 0.0, 1.0)
        else:
            max_bw = net_bw.max() + 1e-8 if net_bw.max() > 0 else 1.0
            net_base_load = 1.0 - _clamp(net_bw / max_bw, 0.0, 1.0)
        net_base_load[~np.isfinite(net_base_load)] = 1.0
        net_flat = net_base_load.flatten()
        L = M * N
        net_sum = net_flat.sum()
        net_sq_sum = (net_flat ** 2).sum()
        net_var_after = np.zeros((M, N))
        for i in range(M):
            for j in range(N):
                delta = net_delta[i, j]
                k = i * N + j
                new_sum = net_sum + delta
                new_sq_sum = net_sq_sum + 2 * delta * net_flat[k] + delta ** 2
                net_var_after[i, j] = new_sq_sum / L - (new_sum / L) ** 2

        load_loss = (p_var_mat + d_var_mat + net_var_after) / 3.0  # (M, N)

        # ===== 6. 总适应度并选择最优 =====
        fitness = ABILITY_WEIGHT * ability_loss + LOAD_WEIGHT * load_loss  # (M, N)

        # 确保 fitness 形状正确
        assert fitness.shape == (M, N), f"fitness shape {fitness.shape} != ({M}, {N})"

        flat_idx = np.argmin(fitness)
        i = flat_idx // N
        j = flat_idx % N

        # 防御性检查
        if i >= M or j >= N:
            raise RuntimeError(f"Index out of range: i={i}, j={j}, M={M}, N={N}")

        return prefill_pools[i], decode_pools[j]