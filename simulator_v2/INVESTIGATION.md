# 前置调查报告

针对 `rl_env.py` 状态特征计算所需的 3 个前置问题，调查结论如下。

---

## 1. `normalized_prefill_loads` / `normalized_decode_loads` 的定义

**位置**：`simulator/controller/joint_controller_instance_simulation.py` L263-L281

### normalized_prefill_loads

```python
{
    name: sum(
        req.remaining_tokens
        for inst in pool.instances
        for req in inst.queue
    ) / max(1.0, PREFILL_POOLS[name].max_prompt_throughput)
    for name, pool in prefill_pools.items()
}
```

- **分子**：池内所有实例 `queue` 中请求的 `remaining_tokens` 之和（池级队列总 token 量）
- **分母**：`PREFILL_POOLS[name].max_prompt_throughput`（池级最大 prompt 吞吐量，token/s）
- **是否始终 [0,1]**：否。当队列 token 量超过吞吐量时会 >1
- **结论**：这是池级利用率近似值（量纲不完全匹配，是经验值），可直接使用，必要时 clamp

### normalized_decode_loads

```python
{
    name: sum(
        len(inst.active) + len(inst.waiting) + (1 if inst.running_step is not None else 0)
        for inst in pool.instances
    ) / max(1.0, DECODE_POOLS[name].max_decode_req_num)
    for name, pool in decompose.items()
}
```

- **分子**：池内所有实例的 `active + waiting + running_step` 之和（池级请求总量）
- **分母**：`DECODE_POOLS[name].max_decode_req_num`（池级最大请求数）
- **是否始终 [0,1]**：否。积压过多时会 >1
- **结论**：池级利用率，可直接使用

---

## 2. `P_equiv_instances` 的系数

**位置**：`simulator/controller/controller_bandwidth_simulation.py`

项目里唯一可查的相对算力数据是 `PREFILL_RANKS` 和 `DECODE_RANKS`：

```python
PREFILL_RANKS = build_rank_map({name: spec.flops for name, spec in PREFILL_POOLS.items()})
DECODE_RANKS  = build_rank_map({name: spec.mem_bandwidth for name, spec in DECODE_POOLS.items()})
```

实际值：

| Pool | 原始指标 | RANK |
|------|---------|------|
| P1   | flops=209.6    | 0.99   |
| P2   | flops=104.8    | 0.5    |
| P3   | flops=35.58    | 0.1698 |
| D1   | mem_bw=3584.0  | 0.99   |
| D2   | mem_bw=1792.0  | 0.5    |
| D3   | mem_bw=936.0   | 0.2612 |

`instance_count=2`（`build_prefill_pools` / `build_decode_pools` 中固定）。

按文档公式 `P_equiv_instances = 实例数 × 每实例相对算力`，取 `PREFILL_RANKS[name]` 作为每实例相对算力：

| Pool | equiv_instances |
|------|----------------|
| P1   | 2 × 0.99 = 1.98  |
| P2   | 2 × 0.5 = 1.0    |
| P3   | 2 × 0.1698 = 0.3396 |
| D1   | 2 × 0.99 = 1.98  |
| D2   | 2 × 0.5 = 1.0    |
| D3   | 2 × 0.2612 = 0.5224 |

**与文档示例的差异**：文档示例为 P1=4.0, P2=2.0, P3=1.2。该示例假设的每实例相对算力（2.0/1.0/0.6）与项目实际数据不符。此处按项目实际 `PREFILL_RANKS` / `DECODE_RANKS` 计算，计算方式与文档一致，只是系数来源不同。

---

## 3. `kv_bytes` 的计算逻辑

**位置**：`simulator/controller/joint_controller_instance_simulation.py` `schedule_kv_transfer()` L459-L479

```python
bytes_ = prompt_tokens * QWEN25_7B_KV_BYTES_PER_TOKEN * args.compress_factor
```

其中 `QWEN25_7B_KV_BYTES_PER_TOKEN = 57344`（定义在 `controller_bandwidth_simulation.py` L23）。

直接复用，不重新实现。

---

## 4. 关于 `total_P_capacity` / `total_D_capacity`

阶段二定稿已删除这两个维度（全局 state 由 7 维改为 5 维）。原因：

文档公式 `Σ(P_flops × n_instances) / max_over_pools(同式)` 按字面计算恒为 1.67 > 1，
clamp 后恒等于 1.0，对策略没有任何区分度，属于纯常数特征，去掉不影响信息量。

最终全局 state（5 维）：
0. `prompt_norm`
1. `response_norm`
2. `clamp(Σ P_queue_tokens / Σ P_max_throughput, 0, 3.0)`
3. `clamp(Σ (D_active + D_waiting) / Σ D_max_req, 0, 3.0)`
4. `mean(bandwidth_util over all (P,D) links)`
