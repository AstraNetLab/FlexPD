"""适应度函数。

普通版 F = w_p·M̂_p + w_d·M̂_d + w_n·M̂_n + w_lb·B̂（max 方向）
strict 版 = 严格复现师兄 pso_direct.py 的 cost（min 方向）
"""
import numpy as np

from common.schemas.identifier import MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from models import DEFAULT_OUTPUT_TOKENS, estimate_kv_transfer_bytes, kv_tokens_per_second

WEIGHT_PRESETS = {
    "uniform":       (0.25, 0.25, 0.25, 0.25),
    "hand_tuned":    (0.35, 0.35, 0.15, 0.15),
    "match_heavy":   (0.40, 0.40, 0.10, 0.10),
    "load_heavy":    (0.10, 0.10, 0.10, 0.70),
    "net_heavy":     (0.10, 0.10, 0.70, 0.10),
    "compute_heavy": (0.10, 0.70, 0.10, 0.10),
}

ABILITY_WEIGHT = 0.8   # 师兄 pso_direct.py 原值
LOAD_WEIGHT = 0.2


# ============================================================
# 普通版：max 加权匹配度
# ============================================================
def compute_subitems(prefill_pools, decode_pools, network_states, task):
    M, N = len(prefill_pools), len(decode_pools)
    # 真实 token 数（output 未设定时用默认值）
    input_tokens = task.identifier.decode_input_tokens()
    output_tokens = task.identifier.effective_output_tokens(DEFAULT_OUTPUT_TOKENS)
    input_rank = input_tokens / MAX_INPUT_TOKENS
    output_rank = output_tokens / MAX_OUTPUT_TOKENS

    flops_max = max(p.flops for p in prefill_pools) + 1e-8
    membw_max = max(d.mem_bw for d in decode_pools) + 1e-8
    p_loads = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools])
    d_loads = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools])

    M_p = np.zeros((M, N))
    M_d = np.zeros((M, N))
    M_n = np.zeros((M, N))
    B_hat = np.zeros((M, N))

    for i in range(M):
        p_cap = prefill_pools[i].flops / flops_max
        M_p[i, :] = 1 - abs(input_rank - p_cap)

    for j in range(N):
        d_cap = decode_pools[j].mem_bw / membw_max
        M_d[:, j] = 1 - abs(output_rank - d_cap)

    for i in range(M):
        for j in range(N):
            ns = network_states.get((prefill_pools[i].pool_id, decode_pools[j].pool_id))
            if ns and ns.latency is not None and np.isfinite(ns.latency) and ns.latency < 1e5:
                bw = (ns.bandwidth or 1.0) * 1e6        # Mbps → bps
                lat = ns.latency / 1000.0               # ms → s
            else:
                bw, lat = 1e6, 0.1
            # KV 传输耗时：字节数由 models/ 的模型参数决定
            kv_bytes = estimate_kv_transfer_bytes(input_tokens, prefill_pools[i].model_name)
            t = (kv_bytes * 8.0) / bw + lat
            M_n[i, j] = 1.0 / (1.0 + t)

    for i in range(M):
        for j in range(N):
            new_p = p_loads.copy(); new_p[i] += 0.05
            new_d = d_loads.copy(); new_d[j] += 0.05
            B_hat[i, j] = 1 - (np.var(new_p) + np.var(new_d)) / 2

    return M_p, M_d, M_n, B_hat


def resolve_weights(mode, preset, task, prefill_pools, decode_pools):
    if mode == "time_based":
        it = task.identifier.decode_input_tokens()
        ot = task.identifier.effective_output_tokens(DEFAULT_OUTPUT_TOKENS)
        pf = sum(p.flops for p in prefill_pools) / max(len(prefill_pools), 1)
        dm = sum(d.mem_bw for d in decode_pools) / max(len(decode_pools), 1)
        t_p = it / (pf + 1e-8)
        t_d = ot / (dm + 1e-8)
        t_n = 0.01
        total = t_p + t_d + t_n + 1e-8
        return (t_p / total, t_d / total, t_n / total, 0.2)
    return WEIGHT_PRESETS.get(preset, WEIGHT_PRESETS["hand_tuned"])


def compute_fitness(prefill_pools, decode_pools, network_states, task,
                    weight_mode="fixed", preset="hand_tuned"):
    M_p, M_d, M_n, B_hat = compute_subitems(
        prefill_pools, decode_pools, network_states, task)
    w = resolve_weights(weight_mode, preset, task, prefill_pools, decode_pools)
    F = w[0] * M_p + w[1] * M_d + w[2] * M_n + w[3] * B_hat
    return F, (M_p, M_d, M_n, B_hat), w


# ============================================================
# strict 版：严格复现师兄 pso_direct.py 的 cost
# ============================================================
def _clamp(value, lower=0.0, upper=1.0):
    return min(max(float(value), lower), upper)


def _clamp_arr(value, lower=0.0, upper=1.0):
    return np.clip(value, lower, upper)


def _capacity_loss(capacity_rank, request_rank):
    """师兄 pso_direct.py 的非对称损失：能力过剩只罚一半，不足全罚。"""
    diff = _clamp(capacity_rank) - _clamp(request_rank)
    if diff >= 0:
        return _clamp(0.5 * diff)
    return _clamp(abs(diff))


def _normalize_to_rank(arr):
    """归一化到 [0.01, 0.99]。"""
    arr = np.asarray(arr, dtype=np.float32)
    mn, mx = arr.min(), arr.max()
    if mx > mn:
        out = (arr - mn) / (mx - mn + 1e-8)
    else:
        out = np.zeros_like(arr)
    return _clamp_arr(out, 0.01, 0.99)


def compute_cost_strict(prefill_pools, decode_pools, network_states, task):
    """严格复现 pso_direct.py 的 cost 计算。返回 (M, N)，越小越好。"""
    M, N = len(prefill_pools), len(decode_pools)

    p_flops = np.array([p.flops for p in prefill_pools], dtype=np.float32)
    p_load = np.array([min(max(p.compute_load, 0.0), 1.0) for p in prefill_pools], dtype=np.float32)
    d_membw = np.array([d.mem_bw for d in decode_pools], dtype=np.float32)
    d_load = np.array([min(max(d.compute_load, 0.0), 1.0) for d in decode_pools], dtype=np.float32)

    net_lat = np.full((M, N), np.inf, dtype=np.float32)
    net_bw = np.zeros((M, N), dtype=np.float32)
    for i, p in enumerate(prefill_pools):
        for j, d in enumerate(decode_pools):
            ns = network_states.get((p.pool_id, d.pool_id))
            if ns and ns.latency is not None and np.isfinite(ns.latency) and ns.latency < 1e5:
                net_lat[i, j] = ns.latency
                net_bw[i, j] = ns.bandwidth if ns.bandwidth else 0.0

    prompt_size = float(task.identifier.decode_input_tokens())
    gen_size = float(task.identifier.effective_output_tokens(DEFAULT_OUTPUT_TOKENS))
    prompt_rank = _clamp(prompt_size / MAX_INPUT_TOKENS, 0.01, 0.99)
    decode_rank = _clamp(gen_size / MAX_OUTPUT_TOKENS, 0.01, 0.99)

    p_rank = _normalize_to_rank(p_flops)
    d_rank = _normalize_to_rank(d_membw)

    # 网络排名：bw + lat 的均值
    bw_rank = _normalize_to_rank(net_bw)
    finite_lat = net_lat[np.isfinite(net_lat)]
    if finite_lat.size > 0 and finite_lat.max() > finite_lat.min():
        lat_rank = 1.0 - (net_lat - finite_lat.min()) / (finite_lat.max() - finite_lat.min() + 1e-8)
    else:
        lat_rank = np.ones_like(net_lat)
    net_rank = _clamp_arr(0.5 * bw_rank + 0.5 * lat_rank, 0.01, 0.99)
    net_rank[~np.isfinite(net_lat)] = 0.01

    # 时间比例 α
    p_time = prompt_size / (p_flops + 1e-8)
    d_time = gen_size / (d_membw + 1e-8)
    net_time = np.full((M, N), 1e9, dtype=np.float32)
    for i, p in enumerate(prefill_pools):
        for j, d in enumerate(decode_pools):
            tps = kv_tokens_per_second(p.model_name, float(net_bw[i, j]))
            net_time[i, j] = prompt_size / tps if tps > 0 else 1e9
    net_time[~np.isfinite(net_time)] = 1e9
    total_time = p_time[:, None] + net_time + d_time[None, :]
    alpha_p = p_time[:, None] / (total_time + 1e-8)
    alpha_d = d_time[None, :] / (total_time + 1e-8)
    alpha_n = net_time / (total_time + 1e-8)

    # 能力损失
    p_loss = np.array([_capacity_loss(r, prompt_rank) for r in p_rank])
    d_loss = np.array([_capacity_loss(r, decode_rank) for r in d_rank])
    n_loss = np.array([[_capacity_loss(net_rank[i, j], prompt_rank) for j in range(N)]
                       for i in range(M)])
    ability_loss = alpha_p * p_loss[:, None] + alpha_n * n_loss + alpha_d * d_loss[None, :]

    # 负载方差
    p_delta_raw = prompt_size / (p_flops + 1e-8)
    p_delta = _clamp_arr(p_delta_raw / (p_delta_raw.max() + 1e-8), 0.0, 1.0)
    d_delta_raw = gen_size / (d_membw + 1e-8)
    d_delta = _clamp_arr(d_delta_raw / (d_delta_raw.max() + 1e-8), 0.0, 1.0)
    net_delta_raw = net_time.copy()
    net_delta_raw[~np.isfinite(net_delta_raw)] = 1e9
    net_delta = _clamp_arr(net_delta_raw / (net_delta_raw.max() + 1e-8), 0.0, 1.0)
    net_delta[~np.isfinite(net_delta)] = 1.0

    p_load_sum = p_load.sum()
    p_load_sq = (p_load ** 2).sum()
    p_var = np.zeros(M)
    for i in range(M):
        delta = p_delta[i]
        new_sum = p_load_sum + delta
        new_sq = p_load_sq + 2 * delta * p_load[i] + delta ** 2
        p_var[i] = new_sq / M - (new_sum / M) ** 2
    p_var_mat = p_var[:, None]

    d_load_sum = d_load.sum()
    d_load_sq = (d_load ** 2).sum()
    d_var = np.zeros(N)
    for j in range(N):
        delta = d_delta[j]
        new_sum = d_load_sum + delta
        new_sq = d_load_sq + 2 * delta * d_load[j] + delta ** 2
        d_var[j] = new_sq / N - (new_sum / N) ** 2
    d_var_mat = d_var[None, :]

    # 网络基础负载：优先用注册时上报的最大带宽做绝对利用率，缺失时退化为相对值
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
                    net_base_load[i, j] = 1.0 - _clamp_arr(
                        net_bw[i, j] / ns.max_bandwidth, 0.0, 1.0)
    else:
        max_bw = net_bw.max() + 1e-8 if net_bw.max() > 0 else 1.0
        net_base_load = 1.0 - _clamp_arr(net_bw / max_bw, 0.0, 1.0)
    net_base_load[~np.isfinite(net_base_load)] = 1.0
    net_flat = net_base_load.flatten()
    L = M * N
    net_sum = net_flat.sum()
    net_sq = (net_flat ** 2).sum()
    net_var_after = np.zeros((M, N))
    for i in range(M):
        for j in range(N):
            delta = net_delta[i, j]
            k = i * N + j
            new_sum = net_sum + delta
            new_sq = net_sq + 2 * delta * net_flat[k] + delta ** 2
            net_var_after[i, j] = new_sq / L - (new_sum / L) ** 2

    load_loss = (p_var_mat + d_var_mat + net_var_after) / 3.0

    cost = ABILITY_WEIGHT * ability_loss + LOAD_WEIGHT * load_loss
    return cost