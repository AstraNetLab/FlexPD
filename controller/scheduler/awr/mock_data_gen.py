"""模拟数据生成脚本。

用途
----
在没有真实采集数据的情况下，生成与真实采集格式一致的模拟数据集，
用于验证离线训练、推理部署等流程。

生成的每条数据包含：
  - 序号 (sample_id, batch_id, task_id, timestamp)
  - 原始采集数据 (identifier, prefill_pools, decode_pools, network_states)
  - 采集器信息 (collector_name)
  - 动作 (action)
  - 计算出的子项 (features: global_state, terms, mask, shape)
  - 奖励 (reward, reward_info, ttft, tpot, input_tokens, output_tokens)
  - 客户端反馈的原始数据集细节 (client_meta)

模拟策略
--------
采用启发式方法选动作（详见 _heuristic_select()）：
  score = 0.8 * ability + 0.2 * load
其中：
  ability = 0.5 * (p_flops / max_flops) + 0.5 * (d_membw / max_membw)
  load    = 1 - 0.5 * (p_load / max_p_load) - 0.5 * (d_load / max_d_load)
这个策略旨在平衡"高算力"和"低负载"。

奖励设计
--------
按照 features.compute_step_reward 的规则：
  reward = w_ttft * r_ttft + w_tpot * r_tpot + w_token * r_token
  r_ttft = 1 if ttft <= ttft_slo else 0
  r_tpot = 1 if tpot <= tpot_slo_ms else 0
  r_token = min(token / token_upper_bound, 1) if ttft 达标 else 0

TTFT 和 TPOT 的模拟：
  ttft = base_ttft * (prompt_size / 20) / flops_norm * (1 + LOAD_FACTOR * p_load) * noise
  tpot = base_tpot * 1000 * (1 + LOAD_FACTOR * d_load) * noise
再加 5% 的随机噪声。

使用
----
直接运行本文件：
  python -m controller.scheduler.awr.mock_data_gen

所有参数在文件顶部的「配置区」用全局变量修改，
不需要命令行输入。
"""
import logging
import os
import pickle
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# 添加项目根到 path
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from controller.scheduler.awr.config import AWRConfig
from controller.scheduler.awr.features import extract_features, compute_step_reward


# ============================================================================
# =========================== 配置区 ==========================================
# ============================================================================
# 所有配置都在这里用全局变量定义。修改后直接运行本文件即可。
# ============================================================================

# ----------------------------------------------------------------------------
# 输出配置
# ----------------------------------------------------------------------------
OUTPUT_DIR = "data/awr"
# 输出目录。会自动创建（如果不存在）。

OUTPUT_BASENAME = "mock"
# 输出文件名前缀。保存时会加上 _0000.pkl 这样的批次序号。

TOTAL_SAMPLES = 20000
# 总共要生成的样本数。推荐 5000 ~ 100000。
# 生成速度约每秒 1000 条（取决于 CPU），2w 条约 20 秒。

BATCH_SIZE = 10000
# 每批保存的样本数。达到这个数量就保存为一个批次文件，然后继续生成。
# 例如 TOTAL_SAMPLES=20000, BATCH_SIZE=10000，会生成 2 个文件：
#   mock_0000.pkl (10000 条)
#   mock_0001.pkl (10000 条)
# 如果 TOTAL_SAMPLES 不是 BATCH_SIZE 的整数倍，最后一批会不足 BATCH_SIZE。

RANDOM_SEED = 42
# 随机种子。相同种子生成的模拟数据完全一样，方便复现。

# ----------------------------------------------------------------------------
# 池规模
# ----------------------------------------------------------------------------
NUM_PREFILL_POOLS = 3
# prefill 池数量。推荐 2 ~ 5。你的场景是 3P×3D。

NUM_DECODE_POOLS = 3
# decode 池数量。推荐 2 ~ 5。

# ----------------------------------------------------------------------------
# Prefill 池参数
# ----------------------------------------------------------------------------
PREFILL_FLOPS_RANGE = (1.0e12, 5.0e12)
# prefill 池算力范围（FLOPS）。
# 推荐 1e12 ~ 5e12。不同池之间的算力差异会影响模型的决策。

PREFILL_LOAD_RANGE = (0.1, 0.8)
# prefill 池 compute_load 范围。推荐 0.1 ~ 0.8。
# 太小（接近 0）数据区分度低；太大（接近 1）大部分请求都会 SLO 崩。

PREFILL_NIC_LOAD_RANGE = (0.1, 0.7)
# prefill 池 nic_load 范围。推荐 0.1 ~ 0.7。

PREFILL_INSTANCE_RANGE = (1, 4)
# prefill 池实例数范围。推荐 1 ~ 4。

# ----------------------------------------------------------------------------
# Decode 池参数
# ----------------------------------------------------------------------------
DECODE_MEMBW_RANGE = (1.0e12, 4.0e12)
# decode 池内存带宽范围（bytes/s）。推荐 1e12 ~ 4e12。

DECODE_LOAD_RANGE = (0.1, 0.8)
# decode 池 compute_load 范围。推荐 0.1 ~ 0.8。

DECODE_NIC_LOAD_RANGE = (0.1, 0.7)
# decode 池 nic_load 范围。推荐 0.1 ~ 0.7。

DECODE_INSTANCE_RANGE = (1, 4)
# decode 池实例数范围。推荐 1 ~ 4。

# ----------------------------------------------------------------------------
# 网络参数
# ----------------------------------------------------------------------------
NETWORK_LATENCY_RANGE = (0.5, 5.0)
# 网络延迟范围（毫秒）。推荐 0.5 ~ 5.0。

NETWORK_BANDWIDTH_RANGE = (1.0e9, 1.0e10)
# 网络带宽范围（bytes/s）。推荐 1e9 ~ 1e10。

NETWORK_VALID_PROB = 0.95
# 网络状态有效的概率。推荐 0.9 ~ 1.0。
# 如果随机数 > 该概率，则该网络对无效（latency 设为 inf）。
# 用来模拟部分池子之间的网络状态缺失。

# ----------------------------------------------------------------------------
# 请求参数
# ----------------------------------------------------------------------------
INPUT_IDX_RANGE = (1, 32)
# 请求输入长度档位范围。对应 prompt_size = input_idx + 1，即 2~33。

OUTPUT_IDX_RANGE = (1, 64)
# 请求输出长度档位范围。对应 gen_size = output_idx + 1，即 2~65。

REGION_RANGE = (0, 10)
# region 范围。

QPS_CHOICES = [1.0, 3.0, 5.0, 7.0, 9.0]
# QPS 候选值。每个样本会随机从这个列表里选一个，模拟不同负载。
# 用于填充 client_meta.current_qps，反映采样时的目标 QPS。

# ----------------------------------------------------------------------------
# 模拟 TTFT / TPOT 的参数
# ----------------------------------------------------------------------------
BASE_TTFT = 0.05
# 基准 TTFT（秒）。推荐 0.02 ~ 0.1。
# 含义：在理想情况（低负载、高算力）下，小请求的 TTFT。

BASE_TPOT = 0.01
# 基准 TPOT（毫秒）。推荐 0.005 ~ 0.02。
# 含义：在理想情况下，每 token 的生成时间。

LOAD_FACTOR = 2.0
# 负载对延迟的影响系数。
# 实际延迟 = 基准 * (1 + LOAD_FACTOR * load)。
# 推荐 1.5 ~ 3.0。
# 越大：负载对延迟的影响越显著。

TTFT_NOISE = 0.05
# TTFT 随机噪声标准差比例。推荐 0.03 ~ 0.1。

TPOT_NOISE = 0.05
# TPOT 随机噪声标准差比例。推荐 0.03 ~ 0.1。

# ----------------------------------------------------------------------------
# 采集器分布
# ----------------------------------------------------------------------------
COLLECTOR_NAMES = [
    "random_round_robin",
    "min_compute_load",
    "min_network_load",
    "strongest_compute",
    "heuristic",
]
# 采集器名称列表。每条样本会随机分配一个名称，
# 模拟真实采集时多策略轮转的效果。

COLLECTOR_WEIGHTS = [3, 2, 2, 2, 1]
# 各采集器的相对权重，和 COLLECTOR_NAMES 一一对应。
# 例如 [3, 2, 2, 2, 1] 表示 random_round_robin 占 3/10，
# heuristic 占 1/10。
# 权重和不需要等于 1，代码会自动归一化。
# 说明：random_round_robin 权重高，因为它的数据多样性最好。

# ============================================================================
# =========================== 配置区结束 ======================================
# ============================================================================


# ============================================================================
# 内部工具
# ============================================================================

def _make_pool_dict(pool_id, pool_type, ip, port, instance_count, flops, mem_bw,
                     compute_load, nic_load, model_name, region, nic_bandwidth):
    """构造符合 PoolInfo 序列化格式的字典。"""
    return {
        "pool_id": int(pool_id),
        "pool_type": pool_type,
        "ip": str(ip),
        "port": int(port),
        "instance_count": int(instance_count),
        "flops": float(flops),
        "mem_bw": float(mem_bw),
        "compute_load": float(compute_load),
        "nic_load": float(nic_load),
        "model_name": str(model_name),
        "region": int(region),
        "nic_bandwidth": float(nic_bandwidth),
    }


def _make_ns_dict(prefill_id, decode_id, latency, bandwidth):
    """构造符合 PoolNetworkState 序列化格式的字典。"""
    return {
        "prefill_pool_id": int(prefill_id),
        "decode_pool_id": int(decode_id),
        "latency": float(latency),
        "bandwidth": float(bandwidth),
    }


class _FakePool:
    """模拟 PoolInfo 对象。

    features.extract_features() 期望接收具有 .flops, .mem_bw, .compute_load,
    .nic_load, .pool_id, .pool_type 等属性的对象。为了不引入真实的
    controller.store.pool_info.PoolInfo 依赖（避免状态耦合），
    这里用一个轻量的 duck-typing 替代类。
    """
    def __init__(self, pool_id, pool_type, flops, mem_bw, compute_load, nic_load,
                 instance_count, region=4):
        self.pool_id = pool_id
        self.pool_type = pool_type
        self.flops = flops
        self.mem_bw = mem_bw
        self.compute_load = compute_load
        self.nic_load = nic_load
        self.instance_count = instance_count
        self.region = region


class _FakeIdentifier:
    """模拟 InferenceIdentifier 对象。

    region 信息在真实标识里编码在 loc1 字段（0~63），
    因此这里暴露 loc1 而不是 region。
    """
    def __init__(self, input_idx, output_idx, region):
        self.input_idx = input_idx
        self.output_idx = output_idx
        self.loc1 = region


class _FakeNS:
    """模拟 PoolNetworkState 对象。"""
    def __init__(self, prefill_pool_id, decode_pool_id, latency, bandwidth):
        self.prefill_pool_id = prefill_pool_id
        self.decode_pool_id = decode_pool_id
        self.latency = latency
        self.bandwidth = bandwidth


# ============================================================================
# 单个样本生成
# ============================================================================

def _generate_pool_state():
    """随机生成一个时刻的池状态。

    Returns:
        (prefill_pools, decode_pools, network_states)
        - prefill_pools: List[_FakePool]
        - decode_pools:  List[_FakePool]
        - network_states: Dict[(p_id, d_id), _FakeNS]
    """
    prefill_pools = []
    for i in range(NUM_PREFILL_POOLS):
        pool = _FakePool(
            pool_id=100 + i,
            pool_type="prefill",
            flops=random.uniform(*PREFILL_FLOPS_RANGE),
            mem_bw=0.0,   # prefill 池不用 mem_bw
            compute_load=random.uniform(*PREFILL_LOAD_RANGE),
            nic_load=random.uniform(*PREFILL_NIC_LOAD_RANGE),
            instance_count=random.randint(*PREFILL_INSTANCE_RANGE),
        )
        prefill_pools.append(pool)

    decode_pools = []
    for j in range(NUM_DECODE_POOLS):
        pool = _FakePool(
            pool_id=200 + j,
            pool_type="decode",
            flops=0.0,    # decode 池不用 flops
            mem_bw=random.uniform(*DECODE_MEMBW_RANGE),
            compute_load=random.uniform(*DECODE_LOAD_RANGE),
            nic_load=random.uniform(*DECODE_NIC_LOAD_RANGE),
            instance_count=random.randint(*DECODE_INSTANCE_RANGE),
        )
        decode_pools.append(pool)

    network_states = {}
    for p in prefill_pools:
        for d in decode_pools:
            if random.random() <= NETWORK_VALID_PROB:
                ns = _FakeNS(
                    prefill_pool_id=p.pool_id,
                    decode_pool_id=d.pool_id,
                    latency=random.uniform(*NETWORK_LATENCY_RANGE),
                    bandwidth=random.uniform(*NETWORK_BANDWIDTH_RANGE),
                )
                network_states[(p.pool_id, d.pool_id)] = ns

    return prefill_pools, decode_pools, network_states


def _heuristic_select(prefill_pools, decode_pools, network_states, identifier):
    """启发式策略：选 score = 0.8 * ability + 0.2 * load 最大的 (i, j)。

    这是用来"模仿"的目标策略。
    注意：这个策略只在模拟数据生成时用，真实采集时会被多种采集器替代。
    """
    M, N = len(prefill_pools), len(decode_pools)

    p_flops = [p.flops for p in prefill_pools]
    p_load = [p.compute_load for p in prefill_pools]
    d_membw = [d.mem_bw for d in decode_pools]
    d_load = [d.compute_load for d in decode_pools]

    max_p_flops = max(p_flops) if p_flops else 1.0
    max_p_load = max(p_load) if p_load else 1.0
    max_d_membw = max(d_membw) if d_membw else 1.0
    max_d_load = max(d_load) if d_load else 1.0

    best_i, best_j = 0, 0
    best_score = -float('inf')
    for i in range(M):
        for j in range(N):
            ability = (
                0.5 * (p_flops[i] / max(max_p_flops, 1e-6))
                + 0.5 * (d_membw[j] / max(max_d_membw, 1e-6))
            )
            load = (
                1.0
                - 0.5 * (p_load[i] / max(max_p_load, 1e-6))
                - 0.5 * (d_load[j] / max(max_d_load, 1e-6))
            )
            score = 0.8 * ability + 0.2 * load
            if score > best_score:
                best_score = score
                best_i, best_j = i, j
    return best_i, best_j


def _simulate_ttft_tpot(prefill_pool, decode_pool, identifier):
    """根据池状态和请求特征模拟 TTFT / TPOT。

    模拟公式：
      ttft = BASE_TTFT * (prompt_size / 20) / flops_norm * (1 + LOAD_FACTOR * p_load) * noise
      tpot = BASE_TPOT * 1000 * (1 + LOAD_FACTOR * d_load) * noise

    其中：
      - prompt_size / 20 反映输入长度的影响（20 是归一化基准）
      - flops_norm 反映算力的影响
      - (1 + LOAD_FACTOR * load) 反映负载对延迟的放大
      - noise 是 5% 标准差的高斯噪声

    Args:
        prefill_pool: 选中的 prefill 池
        decode_pool:  选中的 decode 池
        identifier:   请求标识

    Returns:
        (ttft_seconds, tpot_milliseconds)
    """
    prompt_size = float(identifier.input_idx) + 1.0

    # 归一化算力：flops / 最大值，让算力落在 0.1~1 之间
    flops_norm = prefill_pool.flops / max(PREFILL_FLOPS_RANGE[1], 1.0)
    flops_norm = max(flops_norm, 0.1)

    # TTFT（秒）
    ttft = BASE_TTFT * (prompt_size / 20.0) / flops_norm
    ttft *= (1.0 + LOAD_FACTOR * prefill_pool.compute_load)
    ttft *= (1.0 + random.gauss(0, TTFT_NOISE))
    ttft = max(ttft, 1e-3)

    # TPOT（毫秒）
    tpot = BASE_TPOT * 1000.0  # 转成毫秒
    tpot *= (1.0 + LOAD_FACTOR * decode_pool.compute_load)
    tpot *= (1.0 + random.gauss(0, TPOT_NOISE))
    tpot = max(tpot, 1e-3)

    return ttft, tpot


def _pick_collector_name():
    """按权重随机选一个采集器名称。"""
    return random.choices(COLLECTOR_NAMES, weights=COLLECTOR_WEIGHTS, k=1)[0]


def _generate_one_sample(sample_id, config: AWRConfig):
    """生成单条样本。

    步骤：
      1. 随机池状态
      2. 随机请求参数
      3. 提取特征（复用 features.extract_features）
      4. 启发式选动作
      5. 模拟 TTFT / TPOT
      6. 计算奖励（复用 features.compute_step_reward）
      7. 组装样本 dict

    Args:
        sample_id: 该样本的全局序号（跨批次累计）
        config:    AWRConfig 对象

    Returns:
        dict: 完整样本，格式与真实采集数据一致。
    """
    # 1. 随机池状态
    prefill_pools, decode_pools, network_states = _generate_pool_state()

    # 2. 随机请求
    input_idx = random.randint(*INPUT_IDX_RANGE)
    output_idx = random.randint(*OUTPUT_IDX_RANGE)
    region = random.randint(*REGION_RANGE)
    identifier = _FakeIdentifier(input_idx, output_idx, region)

    # 3. 提取特征
    global_state, terms, mask, shape, _ = extract_features(
        identifier=identifier,
        prefill_pools=prefill_pools,
        decode_pools=decode_pools,
        network_states=network_states,
        config=config,
    )

    # 4. 启发式选动作
    i, j = _heuristic_select(prefill_pools, decode_pools, network_states, identifier)

    # 5. 模拟 TTFT / TPOT
    ttft, tpot = _simulate_ttft_tpot(prefill_pools[i], decode_pools[j], identifier)

    # 6. 计算奖励
    input_tokens = input_idx + 1
    output_tokens = output_idx + 1
    reward, reward_info = compute_step_reward(
        ttft=ttft,
        tpot=tpot,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        config=config,
    )

    # 7. 随机分配采集器名称
    collector_name = _pick_collector_name()

    # 8. 随机分配 QPS（用于 client_meta）
    current_qps = random.choice(QPS_CHOICES)

    # 9. 模拟 trace 原始 token 数（比编码档位更细粒度）
    #    编码档位是 1~32，原始 token 数在每个档位附近抖动
    trace_input_tokens = input_idx * 32 + random.randint(-10, 10)
    trace_output_tokens = output_idx * 32 + random.randint(-10, 10)
    trace_input_tokens = max(1, trace_input_tokens)
    trace_output_tokens = max(1, trace_output_tokens)

    # 10. 组装样本
    sample = {
        # --- 序号 ---
        "sample_id": int(sample_id),
        "batch_id": int(sample_id // BATCH_SIZE),
        "timestamp": time.time(),
        "task_id": int(sample_id),
        "user_ip": "10.{}.0.0".format(sample_id & 0xFF),

        # --- 原始采集数据 ---
        "identifier": {
            "input_idx": int(input_idx),
            "output_idx": int(output_idx),
            "region": int(region),
        },
        "prefill_pools": [
            _make_pool_dict(
                pool_id=p.pool_id, pool_type=p.pool_type,
                ip="10.0.{}.1".format(p.pool_id),
                port=8000 + p.pool_id, instance_count=p.instance_count,
                flops=p.flops, mem_bw=p.mem_bw, compute_load=p.compute_load,
                nic_load=p.nic_load, model_name="mock", region=p.region,
                nic_bandwidth=1e9,
            )
            for p in prefill_pools
        ],
        "decode_pools": [
            _make_pool_dict(
                pool_id=d.pool_id, pool_type=d.pool_type,
                ip="10.0.{}.1".format(d.pool_id),
                port=8000 + d.pool_id, instance_count=d.instance_count,
                flops=d.flops, mem_bw=d.mem_bw, compute_load=d.compute_load,
                nic_load=d.nic_load, model_name="mock", region=d.region,
                nic_bandwidth=1e9,
            )
            for d in decode_pools
        ],
        "network_states": [
            _make_ns_dict(ns.prefill_pool_id, ns.decode_pool_id, ns.latency, ns.bandwidth)
            for ns in network_states.values()
        ],

        # --- 采集器信息 ---
        "collector_name": collector_name,

        # --- 动作 ---
        "action": {
            "i": int(i),
            "j": int(j),
            "prefill_pool_id": int(prefill_pools[i].pool_id),
            "decode_pool_id": int(decode_pools[j].pool_id),
        },

        # --- 计算出的子项 ---
        "features": {
            "global_state": global_state.astype(np.float32),
            "terms": terms.astype(np.float32),
            "mask": mask.astype(bool),
            "shape": tuple(shape),
        },

        # --- 奖励 ---
        "reward": float(reward),
        "reward_info": reward_info,
        "ttft": float(ttft),
        "tpot": float(tpot),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),

        # --- 客户端反馈的原始数据集细节 ---
        "client_meta": {
            "trace_input_tokens": int(trace_input_tokens),
            "trace_output_tokens": int(trace_output_tokens),
            "current_qps": float(current_qps),
            "extra_meta": {
                "region": int(region),
                "mock": True,
            },
        },
    }
    return sample


# ============================================================================
# 保存逻辑
# ============================================================================

def _save_batch(records: List[Dict], batch_id: int, output_dir: str, basename: str):
    """保存一个批次的数据到磁盘。

    文件名格式：{basename}_{batch_id:04d}.pkl
    """
    os.makedirs(output_dir, exist_ok=True)
    filename = "{}_{:04d}.pkl".format(basename, batch_id)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(
        "Saved batch %d: %d samples -> %s",
        batch_id, len(records), filepath
    )
    return filepath


# ============================================================================
# 主函数
# ============================================================================

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(message)s',
    )


def main():
    setup_logging()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logging.info("=" * 70)
    logging.info("AWR Mock Data Generator")
    logging.info("=" * 70)
    logging.info("Output dir:       %s", OUTPUT_DIR)
    logging.info("Basename:         %s", OUTPUT_BASENAME)
    logging.info("Total samples:    %d", TOTAL_SAMPLES)
    logging.info("Batch size:       %d", BATCH_SIZE)
    logging.info("Random seed:      %d", RANDOM_SEED)
    logging.info("Prefill pools:    %d", NUM_PREFILL_POOLS)
    logging.info("Decode pools:     %d", NUM_DECODE_POOLS)
    logging.info("Collector names:  %s", COLLECTOR_NAMES)
    logging.info("Collector wts:    %s", COLLECTOR_WEIGHTS)
    logging.info("")

    config = AWRConfig()

    all_saved_files = []
    batch_records = []
    batch_id = 0
    t0 = time.time()

    logging.info("Generating samples...")

    for sample_id in range(TOTAL_SAMPLES):
        try:
            sample = _generate_one_sample(sample_id, config)
            batch_records.append(sample)
        except Exception as e:
            logging.exception("Failed to generate sample %d: %s", sample_id, e)
            continue

        # 达到 batch_size 就保存
        if len(batch_records) >= BATCH_SIZE:
            filepath = _save_batch(batch_records, batch_id, OUTPUT_DIR, OUTPUT_BASENAME)
            all_saved_files.append(filepath)
            batch_records = []
            batch_id += 1

        # 进度
        if (sample_id + 1) % max(1, TOTAL_SAMPLES // 10) == 0:
            elapsed = time.time() - t0
            speed = (sample_id + 1) / max(elapsed, 1e-6)
            logging.info(
                "  Progress: %d/%d (%.1fs, %.0f samples/s)",
                sample_id + 1, TOTAL_SAMPLES, elapsed, speed
            )

    # 保存最后一批（如果不满 BATCH_SIZE）
    if batch_records:
        filepath = _save_batch(batch_records, batch_id, OUTPUT_DIR, OUTPUT_BASENAME)
        all_saved_files.append(filepath)
        batch_id += 1
        batch_records = []

    elapsed = time.time() - t0
    logging.info("")
    logging.info("All batches saved in %.1fs. Files: %d", elapsed, len(all_saved_files))
    for f in all_saved_files:
        logging.info("  %s", f)

    # ========================================================================
    # 统计
    # ========================================================================
    logging.info("")
    logging.info("=" * 70)
    logging.info("Statistics")
    logging.info("=" * 70)

    # 加载所有批次统计
    all_records = []
    for f in all_saved_files:
        with open(f, "rb") as fp:
            all_records.extend(pickle.load(fp))

    if all_records:
        rewards = [r["reward"] for r in all_records]
        ttfts = [r["ttft"] for r in all_records]
        tpots = [r["tpot"] for r in all_records]

        logging.info("Total records: %d", len(all_records))
        logging.info(
            "Reward: mean=%.4f std=%.4f min=%.4f max=%.4f",
            float(np.mean(rewards)), float(np.std(rewards)),
            float(np.min(rewards)), float(np.max(rewards))
        )
        logging.info(
            "TTFT:   mean=%.4fs p50=%.4fs p90=%.4fs",
            float(np.mean(ttfts)),
            float(np.percentile(ttfts, 50)),
            float(np.percentile(ttfts, 90))
        )
        logging.info(
            "TPOT:   mean=%.2fms p50=%.2fms p90=%.2fms",
            float(np.mean(tpots)),
            float(np.percentile(tpots, 50)),
            float(np.percentile(tpots, 90))
        )

        # SLO 通过率
        slo_ttft = sum(1 for t in ttfts if t <= config.ttft_slo) / len(ttfts)
        slo_tpot = sum(1 for t in tpots if t <= config.tpot_slo_ms) / len(tpots)
        slo_both = sum(
            1 for i in range(len(all_records))
            if ttfts[i] <= config.ttft_slo and tpots[i] <= config.tpot_slo_ms
        ) / len(all_records)
        logging.info("SLO pass rate (TTFT):   %.1f%%", slo_ttft * 100)
        logging.info("SLO pass rate (TPOT):   %.1f%%", slo_tpot * 100)
        logging.info("SLO pass rate (both):   %.1f%%", slo_both * 100)

        # 采集器分布
        c = Counter(r["collector_name"] for r in all_records)
        logging.info("Collector breakdown: %s", dict(c))

        # QPS 分布
        qps_counter = Counter(r["client_meta"]["current_qps"] for r in all_records)
        logging.info("QPS breakdown: %s", dict(qps_counter))

    # ========================================================================
    # 后续步骤提示
    # ========================================================================
    logging.info("")
    logging.info("=" * 70)
    logging.info("Next steps")
    logging.info("=" * 70)
    logging.info("")
    logging.info("Train the AWR model on these mock data:")
    logging.info("")
    logging.info("  1) 打开 offline_train.py，把顶部配置区改为：")
    logging.info("       DATA_PATH   = \"%s/%s.pkl\"  (自动合并 %s_0000.pkl 等分片)",
                 OUTPUT_DIR, OUTPUT_BASENAME, OUTPUT_BASENAME)
    logging.info("       OUTPUT_PATH = \"checkpoints/awr/mock_model.pt\"")
    logging.info("  2) 在项目根目录运行（不需要任何命令行参数）：")
    logging.info("       python -m controller.scheduler.awr.offline_train")
    logging.info("")


if __name__ == "__main__":
    main()