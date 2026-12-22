"""多种采集策略。

采集器接口：
    select(prefill_pools, decode_pools, network_states, task) -> (i, j)

注册表：
    COLLECTOR_REGISTRY: name -> class

构建：
    build_collectors(config) 按配置顺序构建采集器列表。
"""
import logging
import random
from typing import List, Dict, Tuple

import numpy as np

from controller.store.pool_info import PoolInfo
from controller.store.network_state import PoolNetworkState
from controller.store.task import SchedulingTask


class BaseCollector:
    name = "base"

    def __init__(self, config=None):
        # 基于 term 打分的采集器需要用 config 调 extract_features；
        # 其它不依赖 config 的采集器忽略该参数即可。
        self.config = config

    def select(self, prefill_pools, decode_pools, network_states, task):
        raise NotImplementedError


# 并列判定容差：term 值域为 [0,1]，浮点运算噪声在 1e-16 量级，
# 不同池的真实差距通常在 0.01 量级，1e-6 既能容纳浮点噪声又不会误判并列。
_TIE_EPS = 1e-6


def _argmax_random(scores: np.ndarray, eps: float = _TIE_EPS) -> int:
    """在最大值（容差 eps 内视为并列）的下标中均匀随机选一个。"""
    best = scores.max()
    tied = np.flatnonzero(scores >= best - eps).tolist()
    return int(random.choice(tied))


class RandomRoundRobinCollector(BaseCollector):
    """随机轮询：随机选一个 (i, j)。"""
    name = "random_round_robin"

    def select(self, prefill_pools, decode_pools, network_states, task):
        M, N = len(prefill_pools), len(decode_pools)
        return random.randint(0, M - 1), random.randint(0, N - 1)


class MinComputeLoadCollector(BaseCollector):
    """最小算力池负载：分别选 compute_load 最小的 prefill 和 decode（容差内并列随机）。"""
    name = "min_compute_load"

    def select(self, prefill_pools, decode_pools, network_states, task):
        loads_p = np.array([-p.compute_load for p in prefill_pools])
        loads_d = np.array([-d.compute_load for d in decode_pools])
        i = _argmax_random(loads_p)
        j = _argmax_random(loads_d)
        return i, j


class MinNetworkLoadCollector(BaseCollector):
    """最小网络负载：latency/bandwidth 最小的 (i, j)（容差内并列随机）。"""
    name = "min_network_load"

    def select(self, prefill_pools, decode_pools, network_states, task):
        best_score = float('inf')
        tied = []
        for i, p in enumerate(prefill_pools):
            for j, d in enumerate(decode_pools):
                ns = network_states.get((p.pool_id, d.pool_id))
                if ns is None or ns.bandwidth <= 0:
                    continue
                score = ns.latency / max(ns.bandwidth, 1e-6)
                if score < best_score - _TIE_EPS:
                    best_score = score
                    tied = [(i, j)]
                elif score <= best_score + _TIE_EPS:
                    tied.append((i, j))
        return random.choice(tied) if tied else (0, 0)


class StrongestComputeCollector(BaseCollector):
    """最强算力：prefill 选 flops 最高，decode 选 mem_bw 最高。

    多个池并列最高时，在并列者之间均匀随机选一个，
    避免请求永远压到列表中排最前的那一个池上。
    """
    name = "strongest_compute"

    def select(self, prefill_pools, decode_pools, network_states, task):
        # prefill：所有 flops 并列最高（容差内）的下标中随机挑一个
        flops = np.array([p.flops for p in prefill_pools])
        i = _argmax_random(flops)

        # decode：所有 mem_bw 并列最高（容差内）的下标中随机挑一个
        membw = np.array([d.mem_bw for d in decode_pools])
        j = _argmax_random(membw)

        return i, j


# =========================================================================
# Heuristic 采集器（pso_direct 移植档）
# -------------------------------------------------------------------------
# 说明：本采集器直接委托给 controller/scheduler/pso_direct.py 的 Algorithm，
#       行为与 pso_direct 调度算法完全一致（同一份实现，不存在抄写偏差）。
#       采集的样本动作分布即 pso_direct 的决策分布。
#       如不需要该档位，在 controller.yaml 的 collectors 段把 enabled 设为 false
#       （或删除本类并移除 COLLECTOR_REGISTRY 中的 "heuristic" 键）。
# =========================================================================
class HeuristicCollector(BaseCollector):
    """pso_direct 移植：能力损失 + 负载方差的加权打分（argmin）。

    与 pso_direct 完全一致的行为要点：
      1. 请求感知：从 identifier 取 input_idx/output_idx 得到 prompt_size(1~32)、
         gen_size(1~64)，归一化为 prompt_rank/decode_rank；
      2. 能力项：按预估时间占比 alpha_p/alpha_d/alpha_n 加权三处 capacity loss
         （池能力 rank 与请求 rank 比较，过配罚 0.5 倍、欠配全罚）；
      3. 负载项：加入该请求后的 prefill/decode/网络方差，三者取平均；
      4. fitness = 0.8 * ability_loss + 0.2 * load_loss，取最小值对应的 (i, j)。
    """

    name = "heuristic"

    def __init__(self, config=None):
        super().__init__(config)
        # 每个采集器实例持有独立的 pso_direct 算法对象
        # （pso_direct 内部只有 _counter 一个状态，select 不依赖它）
        from controller.scheduler.pso_direct import Algorithm as PsoDirectAlgorithm
        self._algo = PsoDirectAlgorithm()

    def select(self, prefill_pools, decode_pools, network_states, task):
        # 直接调用 pso_direct 的完整决策逻辑，返回 (PoolInfo, PoolInfo)
        p, d = self._algo.select(prefill_pools, decode_pools, network_states, task)

        if p is None or d is None:
            # pso_direct 只在空池时返回 None；AWR 上层已拦截空池，
            # 这里兜底返回 (0, 0)，保证采集流程不中断
            return 0, 0

        # 把返回的池对象映射回下标。pool_id 全局唯一，用 id->下标 查表最稳妥
        p_idx = {pool.pool_id: k for k, pool in enumerate(prefill_pools)}
        d_idx = {pool.pool_id: k for k, pool in enumerate(decode_pools)}
        return p_idx[p.pool_id], d_idx[d.pool_id]
# =========================================================================
# Heuristic 采集器结束
# =========================================================================


# =========================================================================
# term 偏好采集器（新）
# -------------------------------------------------------------------------
# 模型给每个候选对 (i,j) 打的分本质是 7 个原子 term 的线性组合：
#   term 0: alpha_p * p_match   prefill 能力匹配
#   term 1: alpha_d * d_match   decode 能力匹配
#   term 2: alpha_n * n_match   网络能力匹配
#   term 3: p_balance           prefill 负载均衡度
#   term 4: d_balance           decode 负载均衡度
#   term 5: n_lat               网络延迟质量
#   term 6: n_bw                网络带宽质量
#
# 这几个采集器用于"优先其中部分子项"的偏好数据采集。统一按
# **完全分开选** 语义实现：不算 alpha 加权，P 侧只用 P 单侧项打分 argmax，
# D 侧只用 D 单侧项打分 argmax，两侧独立选出后合并成 (i, j)。
#   - 单侧项定义：P 侧 = p_match / p_balance；D 侧 = d_match / d_balance
#     （terms 里沿另一维广播为常数，取任一列/行即得）
#   - 多个池并列最优时，在并列者之间均匀随机
#   - match_net 例外：alpha_n*n_match 是纯配对项无法拆开，
#     保持全配对枚举 argmax（受网络有效性 mask 约束）
# 所有 term 均为越大越好。
# =========================================================================
class SeparateTermCollector(BaseCollector):
    """分开选的 term 偏好基类：P 侧 p_terms、D 侧 d_terms 各自打分 argmax。

    子类通过类属性 p_terms / d_terms 指定各侧优先的 term 下标（等权求和）。
    不涉及网络项，故不套网络有效性 mask。
    """

    p_terms: Tuple[int, ...] = ()
    d_terms: Tuple[int, ...] = ()

    def select(self, prefill_pools, decode_pools, network_states, task):
        from .features import extract_features

        M, N = len(prefill_pools), len(decode_pools)

        # 与训练/推理同一份特征计算；terms (M*N,7) 中单侧量沿另一维广播为常数
        _, terms, _, _, _ = extract_features(
            task.identifier, prefill_pools, decode_pools, network_states, self.config
        )
        terms3 = terms.reshape(M, N, 7)

        # P 侧打分：只用 P 单侧项（取第 0 列，所有 j 相同）
        p_score = terms3[:, 0, list(self.p_terms)].sum(axis=1) if self.p_terms \
            else np.zeros(M, dtype=np.float32)
        # D 侧打分：只用 D 单侧项（取第 0 行，所有 i 相同）
        d_score = terms3[0, :, list(self.d_terms)].sum(axis=1) if self.d_terms \
            else np.zeros(N, dtype=np.float32)

        # 各自 argmax，容差内并列随机，独立选出后合并
        i = _argmax_random(p_score)
        j = _argmax_random(d_score)
        return i, j


class MatchPdCollector(SeparateTermCollector):
    """优先能力匹配（不算 alpha）：P 侧 p_match、D 侧 d_match，分开选。"""
    name = "match_pd"
    p_terms = (0,)
    d_terms = (1,)


class PmatchDbalanceCollector(SeparateTermCollector):
    """优先 p_match + d_balance（不算 alpha），分开选。"""
    name = "pmatch_dbalance"
    p_terms = (0,)
    d_terms = (4,)


class DmatchPbalanceCollector(SeparateTermCollector):
    """优先 d_match + p_balance（不算 alpha），分开选。"""
    name = "dmatch_pbalance"
    p_terms = (3,)
    d_terms = (1,)


class BalancePdCollector(SeparateTermCollector):
    """优先 p_balance + d_balance（双侧负载均衡），分开选。"""
    name = "balance_pd"
    p_terms = (3,)
    d_terms = (4,)


class MatchNetCollector(BaseCollector):
    """优先 alpha_n*n_match（网络能力匹配）。

    纯配对项无法拆开，保持全配对枚举 argmax：
      - score(i,j) = alpha_n(i,j) * n_match(i,j)（terms 第 2 项）
      - 只在 mask=True（有有效网络测量）的候选对之间取最大；
        网络测量全部缺失时 extract_features 会把 mask 全置 True 兜底；
      - 并列时均匀随机。
    """
    name = "match_net"

    def select(self, prefill_pools, decode_pools, network_states, task):
        from .features import extract_features

        M, N = len(prefill_pools), len(decode_pools)
        _, terms, mask, _, _ = extract_features(
            task.identifier, prefill_pools, decode_pools, network_states, self.config
        )

        scores = terms[:, 2].copy()
        scores = np.where(mask, scores, -np.inf)

        k = _argmax_random(scores)
        return k // N, k % N
# =========================================================================
# term 偏好采集器结束
# =========================================================================


COLLECTOR_REGISTRY = {
    "random_round_robin": RandomRoundRobinCollector,
    "min_compute_load": MinComputeLoadCollector,
    "min_network_load": MinNetworkLoadCollector,
    "strongest_compute": StrongestComputeCollector,
    "heuristic": HeuristicCollector,
    # 新增的 term 偏好采集器
    "match_pd": MatchPdCollector,
    "pmatch_dbalance": PmatchDbalanceCollector,
    "dmatch_pbalance": DmatchPbalanceCollector,
    "balance_pd": BalancePdCollector,
    "match_net": MatchNetCollector,
}


def build_collectors(config) -> List[BaseCollector]:
    """按配置顺序构建采集器列表。

    每个采集器按 repeat 重复加入列表，形成轮转序列。
    """
    collectors = []
    for c_cfg in config.collectors:
        name = c_cfg.get("name")
        enabled = c_cfg.get("enabled", True)
        repeat = int(c_cfg.get("repeat", 1))

        if not enabled:
            continue

        cls = COLLECTOR_REGISTRY.get(name)
        if cls is None:
            logging.warning(f"[AWR] Unknown collector: {name}, skipping")
            continue

        for _ in range(repeat):
            collectors.append(cls(config))

    if not collectors:
        logging.warning("[AWR] No collectors enabled, defaulting to random_round_robin")
        collectors.append(RandomRoundRobinCollector(config))

    return collectors