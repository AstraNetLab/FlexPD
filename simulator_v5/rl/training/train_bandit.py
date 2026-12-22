"""Contextual Bandit 点式打分器训练（单步 REINFORCE + 反事实全候选奖励）。

建模
----
每个 arrival 是一个单步 bandit 决策点。``PointwiseBanditScorer`` 对当前请求的
所有有效候选逐对打分，softmax 只在**有效候选内**归一化后采样一个配对执行。
仿真器作为「特权环境」给出同一请求下**全部候选**的反事实奖励（克隆环境逐候选
滚到该请求完成），用「同请求全候选奖励均值」作 baseline 做 centering，再做
策略梯度更新。

一级的职责边界
--------------
一级不做 SLO 感知的差异化路由，只做「拓扑亲和 + 负载均衡」的粗粒度配对，外加
可行性判断（用 feat12/13 排除明显不够快的池）；SLO 保障由二级 slo_aware 在池内
（选实例、组 batch）完成。

反事实续推策略（π_ref）
-----------------------
一级固定为 round-robin（mask 感知：按当前**有效候选列表**取模，不是按固定
9 槽取模），二级固定为 slo_aware。RR 指针存放在 env 上（``_bandit_rr_index``），
随 ``deepcopy`` 带入每个候选副本，不用模块级全局变量，保证 N 个副本互不串指针。
π_ref 训练全程不变，因此不同训练阶段的反事实估值可比（CRN 前提）。

失败语义
--------
env 不丢包，不存在真实超时：反事实 rollout 若把事件堆耗尽仍未等到该请求完成，
记为 ``timeout=True``，奖励取下限 0.01，并计入统计。没有「1e6 秒」兜底，也没有
"步数上限 → None" 的分支。

核心约束（务必遵守，已在代码中标注）
------------------------------------
- 训练信号是同一请求内全候选均值做 baseline 的相对优势，不是绝对奖励。
- softmax 只在当前有效候选内归一化，禁止对全局候选或 padding 位归一化
  （无效位在 log_softmax 前被 mask 成 -inf）。
- advantage = r_train(a) - mean(r_train[valid])，r 全部来自仿真反事实（常数），
  必须 .detach()；禁止直接用 r(a) 做权重。
- baseline = mean(r_valid) 不携带任何梯度（反事实奖励与策略参数无关），因此
  E[∇logp · b] = b · E[∇logp] = 0，估计无偏。
- baseline 不做任何排除：timeout 候选按 0.01 参与均值，全部有效候选一律进均值。

为什么 centering（供代码注释引用）
----------------------------------
QPS 变化、候选集规模变化都会造成与动作无关的整体奖励偏移（时变基线）。减去
同一请求内全候选均值后，该偏移被抵消，梯度只反映动作的相对优劣，且估计无偏。

评估分两层（不要混）
--------------------
- 训练内监控（随机场景，每 episode）：regret / regret_ttft / regret_tpot / hit，
  regret 用**未裁剪**的原始奖励算（裁剪会掩盖最优与次优的真实差距）。
- 逐 step 日志（训练内诊断的唯一数据源）：每步落盘 n_valid、全部候选的 r_raw 原值、
  全部候选的 advantage 原值、timeout 标记，用于三张分布图。
- 固定探针（冻结请求集 + 标准 3P3D×2 拓扑，每 eval_every episode）：贪心无采样，
  QPS = 4（低载外推）/ 5 / 7.5 / 10，记 SLO 双达标率、TTFT/TPOT P50/P90/P99、
  吞吐、PCIe 本地候选比例。绝对数值可比，是横向对比 baseline 的数据来源。

用法
----
    # 从仓库根目录运行
    python -m simulator_v5.rl.training.train_bandit --episodes 5 --limit 30 --seeds 0

    # 只画图（训练日志已存在时）
    python -m simulator_v5.rl.training.train_bandit --mode plot
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 允许直接运行脚本
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from simulator_v5.env.simulator import BanditEnv, PAIRS  # type: ignore
    from simulator_v5.env.pools import DECODE_POOLS, PREFILL_POOLS  # type: ignore
    from simulator_v5.env.topology import DEFAULT_DATASET, is_local_pair  # type: ignore
    from simulator_v5.rl.bandit_features import (  # type: ignore
        BANDIT_FEATURE_DIM, REF_TOKENS,
        build_bandit_features, quality_components,
        compose_quality, token_weight, structural_mask, _q,
        REWARD_SLO_TTFT_MS,
    )
    from simulator_v5.rl.training.train_pairwise import make_env_args  # type: ignore
else:
    from ...env.simulator import BanditEnv, PAIRS
    from ...env.pools import DECODE_POOLS, PREFILL_POOLS
    from ...env.topology import DEFAULT_DATASET, is_local_pair
    from ..bandit_features import (
        BANDIT_FEATURE_DIM, REF_TOKENS,
        build_bandit_features, quality_components,
        compose_quality, token_weight, structural_mask, _q,
        REWARD_SLO_TTFT_MS,
    )
    from .train_pairwise import make_env_args

import json

try:                                    # 进程 RSS 埋点（B2 图）；缺失时降级为 -1
    import psutil
    _PROC = psutil.Process()
except Exception:                       # pragma: no cover
    _PROC = None


def _rss_mb() -> float:
    if _PROC is None:
        return -1.0
    try:
        return float(_PROC.memory_info().rss) / (1024.0 * 1024.0)
    except Exception:                   # pragma: no cover
        return -1.0


_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "checkpoints_bandit"

CONFIG = {
    # ---- 训练规模 ----
    "episodes": 200,
    "limit": 1000,
    # QPS 在 episode 级采样：choice=离散均匀抽（推荐），uniform=区间连续均匀，cycle=轮换
    "train_qps": [5.0, 6.0, 7.0, 8.0],
    "qps_sample": "choice",
    # ---- 反事实成本控制 ----
    # 每多少步采一次反事实并更新；1 = 每步都算（最准但最慢）。非采样步只推进仿真。
    "cf_every": 1,
    # ---- 优化 ----
    # lr 由 3e-4 降到 1e-4：3e-4 下策略熵在一个 episode 内就从 2.19 崩到 0.71，
    # 强负信号步一次把策略推到局部最优（probe 在 ep5 见顶后回落）。
    "lr": 1e-4,
    "hidden": 128,
    "tau": 1.0,                          # softmax 温度（训练采样）
    # 熵正则：loss = -adv·logp[a] - entropy_coef·H(π(·|s))，H 在当前有效候选上算。
    # 作用：抵住策略过早坍缩，维持探索。0 = 关闭（旧行为）。
    # ★ 系数与 advantage 的量级绑定。adv 标准化到 std=1 后实测（4 ep × 200 步）：
    #   0.05 → 归一化熵已跌到 0.50（不够）
    #   0.30 → 0.57~0.85
    #   0.70 → 0.73~0.79，token goodput 510→556，SLO 0.86→0.88（最优，取此值）
    # 注：判据不能看 loss 值占比——熵项 value 小不代表梯度弱，二者量纲不同。
    "entropy_coef": 0.7,
    # advantage 跨步 z-score 标准化：每步只有 1 个被选动作，step 内 std=0，
    # 因此用「最近 N 个有效 step 的 adv」做滑动窗口统计（streaming 版 batch 标准化）。
    # 目的：把 PG 项量级锁在 ~1，使 entropy_coef 与 reward 尺度解耦。
    "adv_normalize": True,
    "adv_norm_window": 512,
    "adv_norm_min_samples": 8,
    # 所有被采样候选都命中 horizon 截断时，该步没有可用梯度信号 → 跳过更新。
    # pilot 实测这类步占 13%，跳过可省算力且不改变学习结果。
    "skip_all_truncated": True,
    # ---- 特征 ----（14 维：请求级3 + 绝对能力3 + 匹配度3 + 负载健康度3 + SLO可行性2；
    #       能力项不含实例数乘子，实例规模只通过负载健康度的分母表达）
    # ---- 探针（固定、冻结）----
    # 4 为低于训练区间的低载外推；5 / 7.5 / 10 覆盖训练区间 QPS 5~10
    "eval_qps": [4.0, 5.0, 7.5, 10.0],
    "eval_low_extrap_qps": [4.0],
    "eval_every": 10,
    "eval_limit": 1000,
    "eval_seed": 1234,                   # 探针请求集固定，整个训练不许变
    # ---- 拓扑随机化（基础仍是 3P3D 每池 2 实例）----
    # v3：拓扑变化 = 变池数量 + 变实例数 + 变机型组合（机型从固定表枚举），
    # 不做连续容量缩放，也不单设掉线概率（掉线即"池数量减少"）。
    "topo_pool_counts": [2, 3],
    # 固定拓扑轮转：按 episode 顺序循环使用，不做随机抽样（三 seed 完全一致）。
    # pools=(prefill 池数, decode 池数)，instances=每池实例数。
    "topo_rotation": [
        {"name": "A", "pools": (2, 2), "instances": 2},   # n_v=4 小候选集
        {"name": "B", "pools": (2, 3), "instances": 2},   # n_v=6 非方阵
        {"name": "C", "pools": (3, 3), "instances": 2},   # n_v=9 大候选集
        {"name": "D", "pools": (3, 3), "instances": 1},   # n_v=9 机内饱和
    ],
    # ---- 网络条件也纳入拓扑轮转（v7）----
    # 机内（PCIe）/机间（网卡）带宽作为独立一维与池拓扑交叉轮转：每 len(topo_rotation)
    # 个 episode 换一档网络，16 episode = 4 拓扑 × 4 网络。
    # 目的：让策略学到「网络变慢时该不该 spill 到跨机」，而不是记住单一 750Mbps 的偏好；
    # 特征 4（链路标称带宽）与 10（net_health 的分母）会自动跟着变，无需改特征定义。
    # 探针仍固定在 CONFIG 的 cross/local（750/20000）上，保证跨实验绝对数值可比。
    "net_rotation": [
        {"name": "N750",  "cross": 750.0,  "local": 20000.0},   # 参考口径（历史 750Mbps）
        {"name": "N300",  "cross": 300.0,  "local": 20000.0},   # 机间拥塞 → 应更偏本地
        {"name": "N1500", "cross": 1500.0, "local": 20000.0},   # 机间富余 → 可更多跨机
        {"name": "Npcie5", "cross": 750.0, "local": 5000.0},    # 机内 PCIe 弱 → 应更多跨机
    ],
    # ---- episode 内带宽抖动（None=关闭）----
    # 每 period 个决策步在区间内均匀重采样机间/机内带宽，模拟网络条件在 episode
    # 运行期间缓慢漂移（而不是每 episode 换一档）。单位都是 Mbps：
    #   机间 300~1000 Mbps；机内 5000~20000 Mbps（=5~20 Gbps PCIe）。
    # 生效方式：env._link_bandwidth_mbps / _schedule_kv_transfer / net_health 都
    # 每次现读 args，因此改 args 立即对未来 KV 传输与特征生效（在途传输保持原排期）。
    # 开启后覆盖 net_rotation 的档位取值（jitter 区间就是绝对带宽）。
    "net_jitter": None,      # 例：{"cross": [600.0, 900.0], "local": [15000.0, 20000.0], "period": 50}
    # 1/2/3 实例：含单实例档，制造"机内池容量不足"场景，检验策略是否主动 spill
    "topo_instance_choices": [1, 2, 3],
    "max_pools_per_side": 3,             # 锁定 3×3=9 槽位，特征形状固定
    # ---- SLO / 数据集 ----
    "per_request_slo": "fixed",
    # (ttft_ms, tpot_ms, e2e_ms)；e2e 用 1e9 占位（本 bandit 不优化 E2E）
    # ★ 训练期 SLO 固定为单一档 (6000, 20)：三档 SLO（2000/4000/6000）留给
    #   之后的二级调度实验单独测，训练期不让请求严格度变化。
    "slo_tiers_3tier": [(2000.0, 10.0, 1e9), (4000.0, 15.0, 1e9), (6000.0, 20.0, 1e9)],
    "fixed_tiers": [(6000.0, 20.0, 1e9)],
    "dataset": str(Path(str(DEFAULT_DATASET)).parent / "AzureLLMInferenceTrace_conv_1000_real.csv"),
    "dataset_pool_limit": 1000,
    # 本轮改用 Azure conv 前 1000 条（顺序读取，不做片段采样、不打乱）
    "dataset_segments": None,
    "shuffle_seed": None,
    # 机器级网卡共享（与现有 conv 实验口径一致）
    "enable_nic_sharing": True,
    "nic_queue": "ps",
    # 带宽 / RTT（沿用 train_pairwise 默认）
    # ★ 跨机带宽唯一配置项：cross_bandwidth_mbps 同时驱动
    #   ① KV 传输/排队的实际速率（nic_bandwidth_mbps，见 make_bandit_env_args）
    #   ② 特征 5/7/12 的标称带宽与网卡利用率分母
    #   改这一个值即可，不要再单独设 nic_bandwidth_mbps。
    "local_bandwidth_mbps": 20000.0,
    "cross_bandwidth_mbps": 750.0,
    "local_rtt_ms": 0.05,
    "cross_rtt_ms": 0.2,
    # ---- 并行 ----
    # 反事实 rollout 进程数。1=串行（与历史结果逐位一致），>=2 用进程池。
    # 本机实测（limit=500/QPS=10）：串行 1344ms/步，8 进程 344ms/步 ≈ 3.9x。
    "workers": 1,

    # ---- 反事实成本控制（加速，全部仅作用于反事实 clone，主环境永不截断）----
    # horizon_ms: 反事实 rollout 的仿真时间预算（ms），从目标请求到达算起。
    #   None / -1 = 跑满到请求完成（默认，与历史逐位一致）；设 8000 可砍掉满载时的
    #   重尾（ttft P99 可达 124s）。命中截止仍未完成的候选用保守估计奖励
    #   （ttft 取合法下界 T_now-arrival → 奖励悲观；tpot 方差极小取 SLO 中性），
    #   见 _estimate_truncated_reward。探针验证 H=8000 时秩相关 P50≈1.0、mean≈0.85。
    "horizon_ms": None,
    # cf_sample_k: 每步只对 K 个候选跑反事实（必须含动作 a，其余随机），-1=全量。
    #   与 horizon 正交叠加，进一步按比例减少 rollout 数。
    "cf_sample_k": -1,
    # cf_decode_steps: 反事实 rollout 目标请求每产出 K 个 decode token 即停止，
    #   用「前 K 步的平均单步耗时」估 tpot（ttft 用首 token 时刻算，是精确值）。
    #   -1 / 0 = 跑满到请求完成（历史口径）。K 越小越快，但 tpot 只覆盖前缀。
    #   注意：不能改 tpot_ms 的定义（tpot_sum_ms / tpot_steps），这里只是提前刹车。
    "cf_decode_steps": 10,
    # warmup_steps: 前 N 步跳过反事实（adv=0、不更新），但环境照常推进。
    "warmup_steps": 0,
    # baseline_mode: centering=全（采样）候选均值含 a（默认，与历史一致）；
    #   loo=均值排除 a（K 小时减小 O(1/K) 偏差）。
    "baseline_mode": "centering",

    # r_raw = w_ttft·(SLO_ttft/ttft) + w_tpot·(SLO_tpot/tpot)，分开算再加权
    "reward_w_ttft": 0.7,
    "reward_w_tpot": 0.3,
    # 奖励 v5：r = quality × token_weight ∈ [-3, 3]，不做软饱和（有界来源于 token 上限 3）
    # ---- 运行 ----
    "device": "cuda",
    "seed": 0,
    "seeds": [0],
    "checkpoint_dir": str(_DEFAULT_DIR),
    "mode": "train",
}


# ============================================================================
# 环境参数
# ============================================================================

def make_bandit_env_args(
    limit: int, qps: float, config: dict, seed: int = 0,
    topo: Optional[dict] = None, frozen: bool = False,
):
    """构造 BanditEnv 的 args。

    ``frozen=True`` 时拓扑锁定为标准 3P3D×2（探针用）；否则用 ``topo`` 覆盖
    随机化参数（训练用）。
    """
    args = make_env_args(limit, qps, config)
    args.dataset = config["dataset"]
    args.dataset_pool_limit = config.get("dataset_pool_limit")
    args.shuffle_seed = config.get("shuffle_seed", 42)
    # 片段采样（None=关闭，退回原有"前 N 行 + 打乱"口径）
    args.dataset_segments = config.get("dataset_segments")
    args.seed = seed
    # SLO 分档
    args.per_request_slo = config.get("per_request_slo")
    if config.get("per_request_slo") == "fixed" and config.get("fixed_tiers"):
        args.per_request_tiers = list(config["fixed_tiers"])
    # 网卡共享：跨机带宽只有一个真源（cross_bandwidth_mbps），
    # 传输排队用的 nic_bandwidth_mbps 必须与它同值，禁止再另设 750 之类的旧口径。
    args.enable_nic_sharing = config.get("enable_nic_sharing", False)
    args.cross_bandwidth_mbps = float(config.get("cross_bandwidth_mbps", 1000.0))
    args.local_bandwidth_mbps = float(config.get("local_bandwidth_mbps", 20000.0))
    args.nic_bandwidth_mbps = args.cross_bandwidth_mbps
    args.nic_queue = config.get("nic_queue", "ps")
    # 二级调度沿用 learned_scorer 的 slo_aware（与 DDQN 实验口径一致）
    args.policy = "learned_scorer"

    if frozen:
        args.pool_dropout_prob = 0.0
        args.pool_expand_prob = 0.0
        args.instances_per_pool = 2
        args.max_pools_per_side = 3
        args.topology_instance_choices = None
        args.topology_cap_scale_range = None
        args.topology_pool_counts = None
        args.prefill_pools = None
        args.decode_pools = None
    else:
        topo = topo or {}
        # v3：池数量随机增减（不单设掉线概率）、实例数 1/2/4、机型从固定表枚举
        args.pool_dropout_prob = 0.0
        args.pool_expand_prob = 0.0
        args.instances_per_pool = topo.get("instances_per_pool", 2)
        args.max_pools_per_side = topo.get("max_pools_per_side", 3)
        args.topology_instance_choices = topo.get("instance_choices")
        args.topology_cap_scale_range = None
        args.topology_pool_counts = topo.get("pool_counts")
        # 显式活跃池集合：用于按 episode 轮转 n_v，避免随机抽样造成覆盖不均
        args.prefill_pools = topo.get("prefill_pools")
        args.decode_pools = topo.get("decode_pools")
        # 网络条件随拓扑轮转（机内/机间带宽）；缺省沿用 CONFIG 的参考值。
        # 跨机带宽改值时 nic_bandwidth_mbps 必须同步（唯一真源，见上）。
        if topo.get("cross_bandwidth_mbps") is not None:
            args.cross_bandwidth_mbps = float(topo["cross_bandwidth_mbps"])
            args.nic_bandwidth_mbps = args.cross_bandwidth_mbps
        if topo.get("local_bandwidth_mbps") is not None:
            args.local_bandwidth_mbps = float(topo["local_bandwidth_mbps"])
    return args


def sample_topo(config: dict, rng: np.random.Generator) -> dict:
    """每 episode 随机采样一组拓扑参数（基础 3P3D×2）。

    v3 口径：只随机 池数量 / 实例数 / 机型组合；算力与负载不随机。
    """
    return {
        "pool_counts": list(config.get("topo_pool_counts", [2, 3])),
        "instance_choices": list(config.get("topo_instance_choices", [1, 2, 3])),
        "instances_per_pool": 2,
        "max_pools_per_side": config.get("max_pools_per_side", 3),
    }


# ============================================================================
# 反事实：同一请求下全部候选的奖励
# ============================================================================

def _find_record(records, request_id):
    for rec in records:
        if rec.request_id == request_id:
            return rec
    return None


def rr_continuation_action(env, obs) -> int:
    """π_ref 的一级策略：mask 感知的 round-robin。

    只在**当前有效候选**里轮询（``valid_idx[idx % len(valid_idx)]``），因此池掉线
    时候选集缩小时不会空转。指针存在 env 上（``_bandit_rr_index``），clone 时随
    ``deepcopy`` 一起带走，不依赖模块级全局变量。
    """
    valid_idx = np.flatnonzero(obs.mask)
    if len(valid_idx) == 0:
        return 0
    idx = int(getattr(env, "_bandit_rr_index", 0)) % len(valid_idx)
    env._bandit_rr_index = idx + 1
    return int(valid_idx[idx])


class _PartialRecord:
    """反事实提前停止（只跑了前 K 个 decode token）得到的不完整记录。

    ``quality_components`` 只读 ``ttft_ms`` / ``tpot_ms``；其余字段仅供诊断
    （``partial=True`` 用于和跑满的 CompletedRecord 区分）。
    """

    __slots__ = ("ttft_ms", "tpot_ms", "generated_tokens", "partial")

    def __init__(self, ttft_ms: float, tpot_ms: float, generated_tokens: int):
        self.ttft_ms = float(ttft_ms)
        self.tpot_ms = float(tpot_ms)
        self.generated_tokens = int(generated_tokens)
        self.partial = True


def _locate_decode_request(env, request_id: str):
    """在全部 decode 实例的 active/waiting 里找目标请求的在途对象（找不到返回 None）。

    该对象在 ``complete_running_step`` 里被原地累加 ``generated_tokens`` /
    ``tpot_sum_ms`` / ``tpot_steps``，因此拿到引用后可以 O(1) 轮询进度，不必每次
    重新遍历实例。
    """
    pools = getattr(env, "decode_pools", None) or {}
    for pool in pools.values():
        for inst in getattr(pool, "instances", ()):
            for req in inst.active:
                if req.request_id == request_id:
                    return req
            for req in inst.waiting:
                if req.request_id == request_id:
                    return req
    return None


def _partial_record(env, request_id: str, req) -> _PartialRecord:
    """用已产出的前 K 个 token 构造部分记录（与 ``_make_completed_record`` 同口径）。

    - ttft：与跑满时完全一致（``max(prefill_ttft, first_token - arrival)``），
      因为 K≥1 时首 token 必然已经产出；
    - tpot：``tpot_sum_ms / tpot_steps``，只是分子分母都截断到前 K 步
      （定义本身不变，改的只是统计窗口）。
    """
    arrival_ms = float(env.request_by_id[request_id][0])
    prefill = env.prefill_completions.get(request_id)
    ttft_prefill = float(getattr(prefill, "ttft_ms", 0.0) or 0.0)
    first_token_ms = float(getattr(req, "first_token_ms", 0.0) or 0.0)
    if first_token_ms > 0.0:
        ttft_ms = max(ttft_prefill, first_token_ms - arrival_ms)
    else:
        ttft_ms = ttft_prefill
    tpot_ms = float(req.tpot_sum_ms) / max(1, int(req.tpot_steps))
    return _PartialRecord(ttft_ms, tpot_ms, int(req.generated_tokens))


def _rollout_inline(env, action: int, request_id: str, horizon_ms=None, decode_steps=None):
    """在**给定环境实例**上执行 action 并滚到该请求完成（不克隆）。

    ``horizon_ms`` 不为 None 时，仿真时间超过 ``arrival + horizon_ms`` 即提前停止
    （截断，仅用于加速反事实；主环境永不传此参数）。

    ``decode_steps`` > 0 时，目标请求每产出 K 个 decode token 就停止，返回部分
    记录（ttft 精确、tpot 为前 K 步均值）。conv trace 的 response 中位数仅 ~40
    token，而单次 rollout 的大头是后续每个 token 的 decode 事件，K=10 可砍掉
    大部分 rollout 事件；-1 / 0 表示跑满（历史口径）。

    返回 ``(record, timed_out, truncated)``：
    - ``record``: CompletedRecord、``_PartialRecord``（提前停止）或 None；
    - ``timed_out``: 事件堆耗尽（死锁语义，与"步数上限"无关）；
    - ``truncated``: 命中 horizon 提前停止（此时 record 必为 None）。
    """
    result = env.step(action)
    record = _find_record(result.completed, request_id)
    deadline = None
    if horizon_ms is not None:
        t_arrival = env.request_by_id[request_id][0]
        deadline = t_arrival + float(horizon_ms)
    k_stop = int(decode_steps) if decode_steps is not None else -1
    prog = None                 # 目标请求的 DecodeRuntimeRequest（在途对象，找到后缓存）
    while record is None and not env.done:
        if k_stop > 0:
            if prog is None and request_id in env.prefill_completions:
                # prefill 完成后才可能出现在 decode 实例里（O(1) 先挡住 prefill 阶段）。
                # 注意：step() 内部会把两次 arrival 之间的 decode 事件全部消化，
                # 所以这里的检查粒度是「每个 arrival」，K 只能近似到 ~一个间隔的 token 数。
                prog = _locate_decode_request(env, request_id)
            if prog is not None and int(prog.generated_tokens) >= k_stop:
                return _partial_record(env, request_id, prog), False, False
        if deadline is not None and env.events:
            if env.events[0][0] > deadline:
                return None, False, True
        next_obs = env.peek_observation()
        if next_obs is None:
            # 堆顶不是 arrival（例如 KV 完成事件）：消费事件推进，可能顺带完成该请求
            result = env.step(0)
            record = _find_record(result.completed, request_id)
            continue
        next_action = rr_continuation_action(env, next_obs)
        result = env.step(next_action)
        record = _find_record(result.completed, request_id)
    return record, (record is None and env.done), False


def _estimate_truncated_reward(env, request_id, horizon_ms):
    """命中 horizon 仍未完成时的保守奖励估计（仅用于反事实 baseline，不进主环境）。

    - ttft: 用 ``T_now - arrival`` 作合法下界——请求未完成 ⇒ 首 token 未产出
      ⇒ 真实 ttft > 该值，据此算出的 r_ttft 是真实值的上界（偏保守，不会把差候选
      看成好候选）。探针验证此估计与真实奖励的秩相关 P50≈1.0。
    - tpot: 方差极小（实测 P99≈22ms，远小于 ttft 的排队方差），用 SLO_tpot 作
      中性估计（r_tpot≈1.0），不引入方向性偏差。
    """
    t_arrival = env.request_by_id[request_id][0]
    T_now = env.events[0][0] if env.events else (t_arrival + float(horizon_ms))
    ttft_est = max(T_now - t_arrival, 1e-6)
    # v6：奖励参考改为固定常量（6000ms / 20ms），不再读 env.request_slo。
    # ttft_est 是真实 ttft 的下界 ⇒ x 偏大 ⇒ q 偏小（保守）。
    return _q(ttft_est / REWARD_SLO_TTFT_MS), _q(1.0)


def _rollout_one(env, action, request_id, horizon_ms=None, clone_env=True,
                 decode_steps=None):
    """单候选反事实：可选克隆 → 滚到完成（或命中 horizon / 前 K 个 decode token）。

    返回 ``(r_ttft, r_tpot, timeout, truncated)``。串行路径 ``clone_env=True``，
    并行 worker 已反序列化好 env，传 ``clone_env=False`` 避免二次拷贝。
    """
    sub = env.clone() if clone_env else env
    record, timed_out, truncated = _rollout_inline(
        sub, int(action), request_id, horizon_ms=horizon_ms, decode_steps=decode_steps,
    )
    if record is not None and not timed_out:
        a, b = quality_components(record)
        return float(a), float(b), False, False
    if truncated:
        a, b = _estimate_truncated_reward(sub, request_id, horizon_ms)
        return float(a), float(b), False, True
    return 0.0, 0.0, True, False


def rollout_candidate(env, action: int, request_id: str, horizon_ms=None):
    """克隆环境并执行 action，滚到该请求完成（兼容旧调用，默认跑满）。"""
    sub = env.clone()
    return _rollout_inline(sub, action, request_id, horizon_ms=horizon_ms)


def _rollout_task(payload):
    """进程池入口：反序列化环境快照 → 单候选反事实 → 返回标量。

    只回传 ``(r_ttft, r_tpot, timeout, truncated)`` 四个标量，不把 CompletedRecord
    / 整棵环境搬回主进程。反序列化（pickle.loads）实测 ~1ms。
    """
    blob, action, request_id, horizon_ms, decode_steps = payload
    try:
        env = pickle.loads(blob)
        return _rollout_one(env, int(action), request_id,
                            horizon_ms=horizon_ms, clone_env=False,
                            decode_steps=decode_steps)
    except Exception:  # 子进程异常不应该毁掉整轮训练，按 rollout 失败处理
        return 0.0, 0.0, True, False


# 由 main() 在启用 --workers 时设置；None 表示全程串行。
_EXECUTOR: Optional[ProcessPoolExecutor] = None


def _select_cf_indices(mask, cf_sample_k, rng, action):
    """决定本步对哪些候选跑反事实。cf_sample_k<=0 或 >=n_valid 时全量。

    采样时必须包含动作 ``action``（否则 advantage 无法计算），其余从有效候选中
    均匀随机抽取（不是 top-k，避免 baseline 系统性偏高）。
    """
    idxs_all = [int(i) for i in range(len(mask)) if mask[i]]
    k = int(cf_sample_k) if cf_sample_k is not None else -1
    if k <= 0 or k >= len(idxs_all):
        return idxs_all
    anchor = int(action) if (action is not None and mask[int(action)]) else idxs_all[0]
    others = [i for i in idxs_all if i != anchor]
    n_others = min(k - 1, len(others))
    if rng is not None and n_others > 0:
        chosen = [int(x) for x in rng.choice(others, size=n_others, replace=False)]
    else:
        chosen = others[:n_others]
    return [anchor] + chosen


def counterfactual_all(env, obs, request_id: str, mask=None, w_ttft=None, w_tpot=None,
                       horizon_ms=None, cf_sample_k=None, rng=None, action=None,
                       cf_decode_steps=None):
    """返回 ``(r_raw, r_ttft, r_tpot, timeout, truncated)``，各为 [N] 数组。

    r_raw 是 TTFT/TPOT 分别算完再按权重相加的加权奖励（不再取 min）。
    只对 ``mask=True``（缺省用 obs.mask）且被选中（见 ``cf_sample_k``）的候选做
    反事实；无效槽位 / 未采样槽位记 nan（不进 baseline）。
    - rollout 失败（事件堆耗尽）→ timeout=True、奖励 0.0（以 0.01 进 baseline）；
    - 命中 horizon 未完成 → truncated=True、奖励用保守估计（进 baseline）；
    - ``cf_decode_steps`` > 0 → 目标请求只跑前 K 个 decode token 即停，ttft 精确、
      tpot 取前 K 步均值（不算 truncated，按实测奖励进 baseline）。
    """
    if mask is None:
        mask = np.asarray(obs.mask, dtype=bool)
    if w_ttft is None:
        w_ttft = float(CONFIG.get("reward_w_ttft", 0.7))
    if w_tpot is None:
        w_tpot = float(CONFIG.get("reward_w_tpot", 0.3))
    n = len(mask)
    r_raw = np.full(n, np.nan, dtype=np.float32)
    r_ttft = np.full(n, np.nan, dtype=np.float32)
    r_tpot = np.full(n, np.nan, dtype=np.float32)
    timeout = np.zeros(n, dtype=bool)
    truncated = np.zeros(n, dtype=bool)

    idxs = _select_cf_indices(mask, cf_sample_k, rng, action)

    def _fill(i, a, b, to, tr):
        if to:
            timeout[i] = True
            r_raw[i] = 0.0
            r_ttft[i] = 0.0
            r_tpot[i] = 0.0
        else:
            r_ttft[i] = a
            r_tpot[i] = b
            r_raw[i] = w_ttft * a + w_tpot * b
        truncated[i] = tr

    # 并行路径：同一份环境快照序列化一次，分发给多个 worker；每个 worker 只回传
    # 标量。实测 8 worker 在长 episode 上约 3.9x（受本机有效核数限制）。
    if _EXECUTOR is not None:
        if idxs:
            blob = pickle.dumps(env)
            outs = list(_EXECUTOR.map(
                _rollout_task,
                [(blob, i, request_id, horizon_ms, cf_decode_steps) for i in idxs],
            ))
            for i, (a, b, to, tr) in zip(idxs, outs):
                _fill(i, a, b, to, tr)
        return r_raw, r_ttft, r_tpot, timeout, truncated

    for i in idxs:
        a, b, to, tr = _rollout_one(env, i, request_id, horizon_ms=horizon_ms,
                                    clone_env=True, decode_steps=cf_decode_steps)
        _fill(i, a, b, to, tr)
    return r_raw, r_ttft, r_tpot, timeout, truncated


# ============================================================================
# 探针评估（固定、冻结、贪心无采样）
# ============================================================================

def _greedy_bandit_action(model, env, obs) -> int:
    feats = build_bandit_features(env, obs)
    return model.act(feats, structural_mask(env, obs))


def _percentile(values, p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
    return ordered[idx]


def probe_run(model, config: dict, qps: float, seed: int, device: str) -> dict:
    """在冻结探针上贪心跑一轮，返回指标 dict。"""
    args = make_bandit_env_args(config["eval_limit"], qps, config, seed=seed, frozen=True)
    env = BanditEnv()
    env.reset(seed=seed, args=args)
    while not env.done:
        obs = env.peek_observation()
        if obs is None:
            env.step(0)
            continue
        a = _greedy_bandit_action(model, env, obs)
        env.step(a)
    result = env.get_result()
    records = result.get("request_records", [])
    n = len(records)
    double_pass = (
        sum(1 for r in records if r.get("ttft_met") and r.get("tpot_met")) / max(1, n)
    )
    ttft_vals = [r["ttft_ms"] for r in records]
    tpot_vals = [r["tpot_ms"] for r in records]
    # PCIe 本地候选比例
    pair_counts = result.get("pair_counts", {})
    total_pairs = sum(pair_counts.values())
    local_pairs = 0
    for key, cnt in pair_counts.items():
        parts = key.split("->")
        if len(parts) == 2 and is_local_pair(parts[0], parts[1]):
            local_pairs += cnt
    pcie_ratio = local_pairs / max(1, total_pairs)
    return {
        "qps": float(qps),
        "low_extrap": float(qps) in set(config.get("eval_low_extrap_qps", [])),
        "double_pass": float(double_pass),
        "ttft_p50": _percentile(ttft_vals, 0.50),
        "ttft_p90": _percentile(ttft_vals, 0.90),
        "ttft_p99": _percentile(ttft_vals, 0.99),
        "tpot_p50": _percentile(tpot_vals, 0.50),
        "tpot_p90": _percentile(tpot_vals, 0.90),
        "tpot_p99": _percentile(tpot_vals, 0.99),
        "goodput_req_s": float(result.get("goodput_requests_per_second", 0.0)),
        # 主口径：decode 输出 token/s（SLO 达标请求）。decode 是瓶颈。
        "goodput_tok_s": float(result.get("goodput_decode_tokens_per_second", 0.0)),
        "pcie_ratio": float(pcie_ratio),
        "requests": int(n),
    }


def probe_evaluate(model, config: dict, seed: int, device: str) -> List[dict]:
    return [probe_run(model, config, q, seed, device) for q in config["eval_qps"]]


# ============================================================================
# 训练
# ============================================================================

def feat_dim_of(config: dict) -> int:
    return BANDIT_FEATURE_DIM


def train_one_seed(config: dict, seed: int, device: str) -> Path:
    import torch
    import torch.nn.functional as F
    from ..agents.pointwise_bandit import PointwiseBanditScorer, save_checkpoint

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    save_every = int(config.get("save_every", 0) or 0)

    model = PointwiseBanditScorer(feat_dim=feat_dim_of(config), hidden=config["hidden"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    tau = float(config["tau"])
    cf_every = max(1, int(config["cf_every"]))
    # ---- 加速开关（全部仅作用于反事实 clone）----
    _hm = config.get("horizon_ms")
    horizon_ms = float(_hm) if (_hm is not None and float(_hm) > 0) else None
    cf_sample_k = int(config.get("cf_sample_k", -1))
    _cds = config.get("cf_decode_steps", -1)
    cf_decode_steps = int(_cds) if (_cds is not None and int(_cds) > 0) else None
    # episode 内带宽抖动（可选）：区间单位 Mbps，period 单位=决策步
    _jt = config.get("net_jitter") or None
    jitter = _jt if _jt else None
    jitter_cross = (float(_jt["cross"][0]), float(_jt["cross"][1])) if _jt else (0.0, 0.0)
    jitter_local = (float(_jt["local"][0]), float(_jt["local"][1])) if _jt else (0.0, 0.0)
    jitter_period = int(_jt.get("period", 50)) if _jt else 1
    warmup_steps = max(0, int(config.get("warmup_steps", 0)))
    baseline_mode = str(config.get("baseline_mode", "centering"))

    ckpt_dir = Path(config["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ckpt_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    train_csv = log_dir / f"train_seed{seed}.csv"
    probe_csv = log_dir / f"probe_seed{seed}.csv"
    step_csv = log_dir / f"step_seed{seed}.csv"
    train_f = train_csv.open("w", newline="", encoding="utf-8")
    train_writer = csv.writer(train_f)
    train_writer.writerow([
        "episode", "qps", "n_pairs", "n_steps", "n_updates",
        "mean_regret", "mean_regret_ttft", "mean_regret_tpot",
        "hit_rate_roll100", "mean_loss", "mean_adv", "timeout_rate",
        "mean_reward", "mean_reward_rr", "reward_rel", "grad_norm",
        "feat_ttft_std", "feat_tpot_std", "ep_sec",
        "mean_wall_ms", "mean_entropy", "cf_k", "trunc_rate",
        "skipped_ratio", "entropy_coef", "mean_norm_entropy",
    ])
    probe_f = probe_csv.open("w", newline="", encoding="utf-8")
    probe_writer = csv.writer(probe_f)
    probe_writer.writerow([
        "episode", "qps", "low_extrap", "double_pass",
        "ttft_p50", "ttft_p90", "ttft_p99",
        "tpot_p50", "tpot_p90", "tpot_p99",
        "goodput_req_s", "goodput_tok_s", "pcie_ratio", "requests",
    ])
    # 逐 step 诊断日志：每行一个有效候选槽位，供 n_valid / r_raw / advantage 三张图。
    # wall_ms/entropy/cf_count/horizon_ms/n_trunc 是本步标量（同行重复），truncated 是槽位级。
    step_f = step_csv.open("w", newline="", encoding="utf-8")
    step_writer = csv.writer(step_f)
    step_writer.writerow([
        "episode", "step", "n_valid", "slot", "pair",
        "r_raw", "r_train", "adv", "timeout",
        "wall_ms", "entropy", "cf_count", "horizon_ms", "n_trunc", "truncated",
    ])
    # 逐步（每步一行）诊断日志：论文图 F1/F2/F3b/F5/F6/F7/F9 的数据源。
    # r_star_sampled 是"本步实际跑过的候选"里的 max；cf_sample_k=-1 时即全量 max。
    diag_csv = log_dir / f"step_diag_seed{seed}.csv"
    diag_f = diag_csv.open("w", newline="", encoding="utf-8")
    diag_writer = csv.writer(diag_f)
    diag_writer.writerow([
        "episode", "step", "global_step",
        "r_raw", "r_star_sampled", "r_star_true", "r_min",
        "regret_sampled", "regret_true",
        "entropy", "norm_entropy", "advantage", "n_valid_cand", "action_pair", "action_link",
        "queue_depth_local", "wall_ms", "truncated_all", "skipped",
        "cf_k", "n_trunc", "entropy_coef",
    ])

    # 逐 step JSONL：论文图专用（含 chosen_truncated / goodput / SLO 命中 / 决策延迟）
    jsonl_path = log_dir / f"run_seed{seed}.jsonl"
    jsonl_f = jsonl_path.open("w", encoding="utf-8")

    def _jsonl_write(rec):
        jsonl_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # 评估日志（每个 episode 一行，跨评估 QPS 取均值）：论文图 F4 的数据源
    eval_csv = log_dir / f"eval_seed{seed}.csv"
    eval_f = eval_csv.open("w", newline="", encoding="utf-8")
    eval_writer = csv.writer(eval_f)
    eval_writer.writerow([
        "episode", "goodput", "slo_rate", "ttft_p50", "tpot_p50",
        "goodput_high_qps", "slo_high_qps", "goodput_req",
    ])

    # 跨 episode 的滚动窗口（命中窗口 100），用于 hit rate 曲线
    hit_window: deque = deque(maxlen=100)
    best_probe = -1.0  # 跟踪探针平均双达标率

    entropy_coef = float(config.get("entropy_coef", 0.0))
    adv_normalize = bool(config.get("adv_normalize", True))
    adv_norm_min = int(config.get("adv_norm_min_samples", 8))
    adv_stat_hist: deque = deque(maxlen=int(config.get("adv_norm_window", 512)))
    skip_all_truncated = bool(config.get("skip_all_truncated", True))
    global_step = 0
    n_skipped_total = 0

    print(f"[seed {seed}] device={device} episodes={config['episodes']} "
          f"limit={config['limit']} qps={config['train_qps']} "
          f"feat_dim={feat_dim_of(config)} cf_every={cf_every} "
          f"lr={config['lr']} entropy_coef={entropy_coef}")
    # 跑前打印 QPS 采样方式（choice/uniform 的序列在运行中逐 episode 打印，cycle 可预告）
    if config["qps_sample"] == "uniform":
        print(f"[seed {seed}] qps 采样=uniform{tuple(config['train_qps'])}")
    elif config["qps_sample"] == "choice":
        print(f"[seed {seed}] qps 采样=choice{tuple(config['train_qps'])}（每 episode 离散均匀抽）")
    else:
        seq = [config["train_qps"][i % len(config["train_qps"])]
               for i in range(config["episodes"])]
        print(f"[seed {seed}] qps 序列(cycle)={seq}")

    for ep in range(config["episodes"]):
        ep_t0 = time.perf_counter()
        # QPS 采样
        if config["qps_sample"] == "uniform":
            qps = float(rng.uniform(min(config["train_qps"]), max(config["train_qps"])))
        elif config["qps_sample"] == "choice":
            # episode 级离散均匀采样（步级抖动会把 reward 噪声放大）
            qps = float(rng.choice(list(config["train_qps"])))
        else:
            qps = float(config["train_qps"][ep % len(config["train_qps"])])
        topo = sample_topo(config, rng)
        # 固定拓扑轮转：按 episode 顺序取一套拓扑，指定活跃池集合与实例数
        _rot = config.get("topo_rotation")
        topo_id = ""
        if _rot:
            _spec = _rot[ep % len(_rot)]
            _kp, _kd = _spec["pools"]
            topo["prefill_pools"] = list(PREFILL_POOLS)[:_kp]
            topo["decode_pools"] = list(DECODE_POOLS)[:_kd]
            topo["instance_choices"] = [int(_spec["instances"])]
            topo_id = str(_spec.get("name", ""))
        # 网络档位与池拓扑交叉轮转：同一套池拓扑在 4 档网络下各跑一遍
        net_id = ""
        _nets = config.get("net_rotation")
        if _nets:
            _nspec = _nets[(ep // max(1, len(_rot or [1]))) % len(_nets)]
            topo["cross_bandwidth_mbps"] = float(_nspec["cross"])
            topo["local_bandwidth_mbps"] = float(_nspec["local"])
            net_id = str(_nspec.get("name", ""))
        env = BanditEnv()
        obs = env.reset(seed=config["seed"] + ep, args=make_bandit_env_args(
            config["limit"], qps, config, seed=config["seed"] + ep, topo=topo,
        ))

        regrets, regrets_ttft, regrets_tpot = [], [], []
        losses, advs = [], []
        policy_rewards, rr_rewards, grad_norms = [], [], []
        feat14_stds, feat15_stds = [], []
        wall_ms_list, entropies, cf_counts = [], [], []
        norm_entropies = []
        rr_shadow = 0                      # 本 episode 的 RR 影子指针（只用于对照奖励）
        n_updates = 0
        n_steps = 0
        step_idx = 0
        n_pairs = 0
        n_valid_total = 0
        n_timeout_total = 0
        n_trunc_total = 0
        ep_skipped = 0
        # 当前生效带宽（抖动开启时逐段更新，关闭时=本 episode 的档位值）
        cur_cross = float(getattr(env.args, "cross_bandwidth_mbps", 0.0))
        cur_local = float(getattr(env.args, "local_bandwidth_mbps", 0.0))

        while not env.done and obs is not None:
            # ---- episode 内带宽抖动：按 period 重采样，直接改 args（env 每次现读）----
            if jitter is not None and step_idx % jitter_period == 0:
                jc = float(rng.uniform(jitter_cross[0], jitter_cross[1]))
                jl = float(rng.uniform(jitter_local[0], jitter_local[1]))
                env.args.cross_bandwidth_mbps = jc
                env.args.nic_bandwidth_mbps = jc        # 跨机带宽唯一真源，必须同步
                env.args.local_bandwidth_mbps = jl
                cur_cross, cur_local = jc, jl
            # 只过滤结构性不可用（池不存在 / 实例数 0 / 并发上限 0），过载不过滤
            mask = structural_mask(env, obs)
            if step_idx == 0:
                # 拓扑在 episode 内固定，首个决策点的有效候选数即本 episode 的配对规模
                n_pairs = int(mask.sum())
            valid_idx = np.flatnonzero(mask)
            if len(valid_idx) < 2:
                # 候选不足 2 个：跳过该步更新（防 nan / 单候选优势恒为 0），仍推进仿真
                result = env.step(int(valid_idx[0]) if len(valid_idx) else 0)
                obs = result.observation
                n_steps += 1
                step_idx += 1
                continue

            # ---- 前向：logits → mask → log_softmax（仅有效候选内归一化）----
            step_t0 = time.perf_counter()
            feats = build_bandit_features(env, obs)
            # 验收：12/13（TTFT/TPOT 可行性）必须在候选间有区分度
            # v6：原 12/13 维（TTFT/TPOT 可行性）已删除，这里改为校验
            # 链路带宽(4) 与 网络健康度(10) 在候选间的区分度（同样用途：确认该维不是常数）。
            feat14_stds.append(float(np.std(feats[valid_idx, 4])))
            feat15_stds.append(float(np.std(feats[valid_idx, 10])))
            feats_t = torch.from_numpy(feats).to(device)
            mask_t = torch.from_numpy(mask).to(device)
            # running mean/std 只用有效候选行更新；统计量随 checkpoint 落到部署端
            model.update_feature_stats(feats_t[mask_t])
            logits = model(feats_t)                                  # [N]
            logits = logits.masked_fill(~mask_t, float("-inf"))      # ★ softmax 前 mask
            logp = F.log_softmax(logits / max(tau, 1e-6), dim=-1)    # ★ 只在当前有效候选内归一化
            probs = logp.exp()
            a = int(torch.multinomial(probs, 1, generator=gen).item())
            # 策略熵（仅有效候选）：ent_t 可反传用于熵正则，entropy 为日志标量
            logp_v = logp[mask_t]
            probs_v = probs[mask_t]
            ent_t = -(probs_v * logp_v).sum()
            entropy = float(ent_t.item())
            decide_ms = (time.perf_counter() - step_t0) * 1000.0   # 仅前向+采样，不含仿真

            # ---- 反事实奖励（仿真特权；warmup / horizon / 采样 控制成本）----
            # ★ 主环境永不截断：horizon 只传给反事实 clone
            do_cf = (step_idx >= warmup_steps) and (step_idx % cf_every == 0)
            step_cf_count = 0
            step_n_trunc = 0
            step_wall_ms = 0.0
            skipped = 0
            chosen_r = float("nan")
            chosen_adv = float("nan")
            r_star_sampled = float("nan")
            r_star_true = float("nan")
            r_min = float("nan")
            n_valid = int(mask.sum())
            w_token = float("nan")
            if do_cf:
                rid = obs.current_request.get("request_id") if obs.current_request else None
                # token 权重：同一请求的全部候选共享该常量（只影响整体尺度，不改候选排序）
                _cr = obs.current_request or {}
                _served = float(_cr.get("prompt_tokens", 0)) + float(_cr.get("response_tokens", 0))
                w_token = token_weight(_served if _served > 0 else REF_TOKENS, REF_TOKENS)
                r_raw, r_ttft, r_tpot, timeout, truncated = counterfactual_all(
                    env, obs, rid, mask,
                    w_ttft=float(CONFIG.get("reward_w_ttft", 0.7)),
                    w_tpot=float(CONFIG.get("reward_w_tpot", 0.3)),
                    horizon_ms=horizon_ms, cf_sample_k=cf_sample_k,
                    rng=rng, action=a, cf_decode_steps=cf_decode_steps,
                )
                base_mask = mask & np.isfinite(r_raw)      # 有效且被采样/估出奖励
                n_valid_total += int(base_mask.sum())
                n_timeout_total += int(timeout[base_mask].sum())
                step_n_trunc = int(truncated[base_mask].sum())
                step_cf_count = int(base_mask.sum())
                n_trunc_total += step_n_trunc
                # 本步被采样的候选「全部」命中截断 → 奖励全是悲观估计、梯度≈0，跳过更新
                all_trunc = bool(step_cf_count > 0 and step_n_trunc >= step_cf_count)
                skipped = int(skip_all_truncated and all_trunc)
                if skipped:
                    n_skipped_total += 1
                    ep_skipped += 1
                if base_mask.any():
                    chosen_r = float(r_raw[a]) if np.isfinite(r_raw[a]) else float("nan")
                    r_star_sampled = float(np.max(r_raw[base_mask]))
                    r_min = float(np.min(r_raw[base_mask]))
                    if step_cf_count == n_valid:       # 全量采样：采样集 max 即真 max
                        r_star_true = r_star_sampled

                # baseline：centering=采样集含 a 取均值；loo=排除 a（K 小时减 O(1/K) 偏差）
                bm = base_mask.copy()
                if baseline_mode == "loo":
                    bm[a] = False
                can_update = bool(bm.sum() >= 1) and bool(base_mask[a]) and not skipped
                if can_update:
                    base_vals = np.where(
                        base_mask, np.nan_to_num(r_raw, nan=0.0), 0.0,
                    ).astype(np.float32)
                    # v5：r = quality × token_weight，不做任何饱和。
                    # token_weight 是 per-request 常量（同一请求的全部候选共享），
                    # 因此可直接与 quality 相乘而不改变候选间的排序。
                    r_train = (base_vals * w_token).astype(np.float32)
                    r_train[~base_mask] = np.nan
                    b = float(r_train[bm].mean())
                    adv_vec = r_train - b
                    adv_vec[~base_mask] = np.nan

                    # ---- advantage 跨步 z-score 标准化 ----
                    # 每步只有 1 个被选动作，step 内 std=0 会炸，故用"最近 N 步有效 adv"
                    # 的滑动窗口统计（streaming 版 batch 标准化），把 PG 项量级锁在 ~1。
                    # 注：LOO 的 (n-1)/n 缩放并非去偏——E[r_a - mean(r_others)] 已无偏，
                    #     该因子只会把优势整体压向 0；标准化后尺度问题也一并消失，故不采用。
                    adv_raw = float(adv_vec[a])
                    if np.isfinite(adv_raw):
                        adv_stat_hist.append(adv_raw)      # 窗口存原始量级
                    if adv_normalize and len(adv_stat_hist) >= adv_norm_min:
                        _h = np.fromiter(adv_stat_hist, dtype=np.float64,
                                         count=len(adv_stat_hist))
                        _mu = float(_h.mean())
                        _sd = float(_h.std()) + 1e-8
                        adv_vec = (adv_vec - _mu) / _sd
                    adv = float(adv_vec[a])
                    chosen_adv = adv
                    adv_t = torch.tensor(adv, device=device, dtype=torch.float32).detach()
                    # ★ advantage 必须 detach；loss 只通过 logp[a] 与熵项反传。
                    # loss = -(adv·logp[a]) - entropy_coef·H(π(·|s))，H 仅在有效候选上算
                    loss = -(adv_t * logp[a]) - entropy_coef * ent_t
                    opt.zero_grad()
                    loss.backward()
                    grad_sq = sum(
                        float(param.grad.pow(2).sum())
                        for param in model.parameters() if param.grad is not None
                    )
                    grad_norms.append(grad_sq ** 0.5)
                    opt.step()
                    losses.append(float(loss.item()))
                    advs.append(adv)
                    n_updates += 1

                    # 同状态 RR 对照奖励：RR 槽位若被采样则零额外 rollout
                    rr_slot = int(valid_idx[rr_shadow % len(valid_idx)])
                    rr_shadow += 1
                    policy_rewards.append(float(r_raw[a]))
                    if np.isfinite(r_raw[rr_slot]):
                        rr_rewards.append(float(r_raw[rr_slot]))

                    step_wall_ms = (time.perf_counter() - step_t0) * 1000.0
                    # ---- 逐 step 诊断日志：n_valid / r_raw 原值 / advantage 原值 ----
                    pairs_here = getattr(env, "pairs", [])
                    h_log = horizon_ms if horizon_ms is not None else -1
                    for slot in valid_idx:
                        p_name, d_name = (
                            pairs_here[int(slot)] if int(slot) < len(pairs_here) else ("", "")
                        )
                        step_writer.writerow([
                            ep, step_idx, n_valid, int(slot),
                            f"{p_name or ''}->{d_name or ''}",
                            f"{float(r_raw[slot]):.6f}", f"{float(r_train[slot]):.6f}",
                            f"{float(adv_vec[slot]):.6f}", int(timeout[slot]),
                            f"{step_wall_ms:.2f}", f"{entropy:.4f}",
                            step_cf_count, h_log, step_n_trunc, int(truncated[slot]),
                        ])

                    # ---- 训练内监控：用未裁剪的原始 r 算 regret（仅采样集）----
                    sampled_r = r_raw[base_mask]
                    if sampled_r.size:
                        best_r = float(np.max(sampled_r))
                        regrets.append(best_r - float(r_raw[a]))
                        best_ttft = float(np.max(r_ttft[base_mask]))
                        regrets_ttft.append(best_ttft - float(r_ttft[a]))
                        best_tpot = float(np.max(r_tpot[base_mask]))
                        regrets_tpot.append(best_tpot - float(r_tpot[a]))
                        # base_mask 压缩下标映射回原始槽位，才能与采样动作 a 比较
                        oracle = int(np.flatnonzero(base_mask)[int(np.argmax(sampled_r))])
                        hit_window.append(1.0 if a == oracle else 0.0)
                else:
                    step_wall_ms = (time.perf_counter() - step_t0) * 1000.0
            else:
                step_wall_ms = (time.perf_counter() - step_t0) * 1000.0

            wall_ms_list.append(step_wall_ms)
            entropies.append(entropy)
            cf_counts.append(step_cf_count)

            # ---- 逐步诊断行（每步一行）：论文图的数据源 ----
            pairs_here = getattr(env, "pairs", [])
            a_pair = pairs_here[a] if a < len(pairs_here) else ("", "")
            a_p, a_d = a_pair if a_pair else ("", "")
            action_link = "local" if (a_p and a_d and is_local_pair(a_p, a_d)) else "cross"
            # 归一化熵：绝对熵在 n_valid=4/6/9 间不可比（理论上限分别是 1.386/1.792/2.197）
            norm_entropy = entropy / max(float(np.log(max(n_valid, 2))), 1e-9)
            norm_entropies.append(norm_entropy)
            try:
                dec_loads = env._normalized_decode_loads()
                q_local = float(np.mean(list(dec_loads.values()))) if dec_loads else float("nan")
            except Exception:
                q_local = float("nan")
            diag_writer.writerow([
                ep, step_idx, global_step,
                f"{chosen_r:.6f}", f"{r_star_sampled:.6f}", f"{r_star_true:.6f}", f"{r_min:.6f}",
                f"{r_star_sampled - chosen_r:.6f}", f"{r_star_true - chosen_r:.6f}",
                f"{entropy:.4f}", f"{norm_entropy:.4f}", f"{chosen_adv:.6f}", n_valid,
                f"{a_p or ''}->{a_d or ''}", action_link,
                f"{q_local:.4f}", f"{step_wall_ms:.2f}",
                int(skipped or (do_cf and step_cf_count > 0 and step_n_trunc >= step_cf_count)),
                skipped, step_cf_count, step_n_trunc, f"{entropy_coef:.4f}",
            ])
            global_step += 1

            # ---- 推进真实轨迹（用采样动作；主环境永不截断）----
            result = env.step(a)
            # ---- JSONL 记录（本步主环境实际完成的请求 → goodput / SLO 命中）----
            _comp = getattr(result, "completed", None) or []
            if _comp:
                # CompletedRecord 无 ttft_met 字段，直接按 SLO 阈值判定
                _ok = [
                    c for c in _comp
                    if float(c.ttft_ms) <= float(c.slo_ttft_ms)
                    and float(c.tpot_ms) <= float(c.slo_tpot_ms)
                ]
                _gp_tok = float(sum(int(c.prompt_tokens) + int(c.response_tokens) for c in _ok))
                _slo_hit = float(len(_ok)) / float(len(_comp))
            else:
                _gp_tok, _slo_hit = 0.0, float("nan")
            _h = np.fromiter(adv_stat_hist, dtype=np.float64,
                             count=len(adv_stat_hist)) if adv_stat_hist else None
            _jsonl_write({
                "ep": ep + 1, "step": step_idx,
                "qps": float(qps), "topo_id": topo_id, "net_id": net_id,
                # 本步实际生效带宽（抖动开启时逐段变化）
                "cross_bw": float(cur_cross), "local_bw": float(cur_local),
                # n_cand 取本步可选候选数（pairs 数组是定宽 9，其中有 None 占位，不能用长度）
                "n_cand": int(n_valid), "n_valid": int(n_valid),
                "chosen_idx": int(a),
                "chosen_truncated": int(truncated[a]) if do_cf else -1,
                "regret": (float(r_star_sampled - chosen_r)
                           if np.isfinite(r_star_sampled) and np.isfinite(chosen_r) else float("nan")),
                "reward": float(chosen_r * w_token) if np.isfinite(chosen_r) else float("nan"),
                "q_ttft": float(r_ttft[a]) if do_cf and np.isfinite(r_ttft[a]) else float("nan"),
                "q_tpot": float(r_tpot[a]) if do_cf and np.isfinite(r_tpot[a]) else float("nan"),
                "quality": float(chosen_r) if np.isfinite(chosen_r) else float("nan"),
                "w_token": float(w_token),
                "entropy": float(entropy), "ent_norm": float(norm_entropy),
                "adv": float(chosen_adv) if np.isfinite(chosen_adv) else float("nan"),
                "adv_std": float(_h.std()) if _h is not None and _h.size > 1 else float("nan"),
                "goodput_tokens": float(_gp_tok), "slo_hit": float(_slo_hit),
                "action_link": action_link,
                "feats": [round(float(v), 6) for v in feats[a]],
                "decide_latency_ms": float(decide_ms), "mem_mb": _rss_mb(),
            })
            obs = result.observation
            n_steps += 1
            step_idx += 1

        ep_sec = time.perf_counter() - ep_t0
        mean_regret = float(np.mean(regrets)) if regrets else float("nan")
        mean_regret_ttft = float(np.mean(regrets_ttft)) if regrets_ttft else float("nan")
        mean_regret_tpot = float(np.mean(regrets_tpot)) if regrets_tpot else float("nan")
        hit_roll = float(np.mean(hit_window)) if hit_window else float("nan")
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        mean_adv = float(np.mean(advs)) if advs else float("nan")
        timeout_rate = n_timeout_total / max(1, n_valid_total)
        mean_reward = float(np.mean(policy_rewards)) if policy_rewards else float("nan")
        mean_reward_rr = float(np.mean(rr_rewards)) if rr_rewards else float("nan")
        reward_rel = (
            mean_reward / mean_reward_rr
            if mean_reward_rr and np.isfinite(mean_reward_rr) and mean_reward_rr > 0
            else float("nan")
        )
        mean_grad_norm = float(np.mean(grad_norms)) if grad_norms else float("nan")
        feat14_std = float(np.mean(feat14_stds)) if feat14_stds else float("nan")
        feat15_std = float(np.mean(feat15_stds)) if feat15_stds else float("nan")
        mean_wall_ms = float(np.mean(wall_ms_list)) if wall_ms_list else float("nan")
        mean_entropy = float(np.mean(entropies)) if entropies else float("nan")
        mean_norm_entropy = float(np.mean(norm_entropies)) if norm_entropies else float("nan")
        cf_k = int(np.mean(cf_counts)) if cf_counts else 0
        trunc_rate = n_trunc_total / max(1, n_valid_total)
        skipped_ratio = ep_skipped / max(1, n_steps)
        train_writer.writerow([
            ep, f"{qps:.2f}", n_pairs, n_steps, n_updates,
            f"{mean_regret:.5f}", f"{mean_regret_ttft:.5f}", f"{mean_regret_tpot:.5f}",
            f"{hit_roll:.5f}", f"{mean_loss:.5f}", f"{mean_adv:.5f}",
            f"{timeout_rate:.5f}", f"{mean_reward:.5f}", f"{mean_reward_rr:.5f}",
            f"{reward_rel:.5f}", f"{mean_grad_norm:.5f}",
            f"{feat14_std:.5f}", f"{feat15_std:.5f}", f"{ep_sec:.2f}",
            f"{mean_wall_ms:.2f}", f"{mean_entropy:.4f}", cf_k, f"{trunc_rate:.4f}",
            f"{skipped_ratio:.4f}", f"{entropy_coef:.4f}", f"{mean_norm_entropy:.4f}",
        ])
        train_f.flush()
        step_f.flush()
        diag_f.flush()

        # 评估调度：前密后疏（ep<20 每 2 个；之后每 eval_every 个）。
        # 论文门禁点 ep5/10/15 必须评估（它们是奇数，仅靠 %2 会漏掉 ep5/ep15）。
        eval_gap = 2 if ep < 20 else max(1, int(config["eval_every"]))
        gate_eps = {5, 10, 15}
        do_eval = (ep % eval_gap == 0) or (ep in gate_eps) or (ep == config["episodes"] - 1)
        # 日志用的网络标签：抖动开启时显示抖动区间（档位已被覆盖）
        _net_tag = (f"jit[{jitter_cross[0]:.0f}-{jitter_cross[1]:.0f}/"
                    f"{jitter_local[0]:.0f}-{jitter_local[1]:.0f}]"
                    if jitter else (net_id or "-"))
        if do_eval:
            model.eval()
            probe_metrics = probe_evaluate(model, config, config["eval_seed"], device)
            model.train()
            for m in probe_metrics:
                probe_writer.writerow([
                    ep, f"{m['qps']:.2f}", int(m["low_extrap"]), f"{m['double_pass']:.5f}",
                    f"{m['ttft_p50']:.2f}", f"{m['ttft_p90']:.2f}", f"{m['ttft_p99']:.2f}",
                    f"{m['tpot_p50']:.2f}", f"{m['tpot_p90']:.2f}", f"{m['tpot_p99']:.2f}",
                    f"{m['goodput_req_s']:.2f}", f"{m['goodput_tok_s']:.2f}",
                    f"{m['pcie_ratio']:.5f}", m["requests"],
                ])
            probe_f.flush()
            avg_double = float(np.mean([m["double_pass"] for m in probe_metrics]))
            avg_goodput = float(np.mean([m["goodput_tok_s"] for m in probe_metrics]))
            avg_goodput_req = float(np.mean([m["goodput_req_s"] for m in probe_metrics]))
            # 高 QPS 档（训练区间上沿）单独记录：早熟时这里最先退化
            high = [m for m in probe_metrics if float(m["qps"]) >= max(config["eval_qps"])]
            eval_writer.writerow([
                ep, f"{avg_goodput:.4f}", f"{avg_double:.5f}",
                f"{float(np.mean([m['ttft_p50'] for m in probe_metrics])):.2f}",
                f"{float(np.mean([m['tpot_p50'] for m in probe_metrics])):.2f}",
                f"{float(np.mean([m['goodput_tok_s'] for m in high])) if high else float('nan'):.4f}",
                f"{float(np.mean([m['double_pass'] for m in high])) if high else float('nan'):.5f}",
                f"{avg_goodput_req:.4f}",
            ])
            eval_f.flush()
            qps_pass = "/".join(
                "{:.4g}:{:.3f}".format(m["qps"], m["double_pass"]) for m in probe_metrics
            )
            avg_pcie = float(np.mean([m["pcie_ratio"] for m in probe_metrics]))
            print(
                f"[seed {seed} ep {ep:03d}] qps={qps:.1f} pairs={n_pairs} "
                f"topo={topo_id or '-'} net={_net_tag} "
                f"steps={n_steps} upd={n_updates} "
                f"regret={mean_regret:.4f} ttft={mean_regret_ttft:.4f} "
                f"tpot={mean_regret_tpot:.4f} hit100={hit_roll:.3f} "
                f"loss={mean_loss:.4f} timeout={timeout_rate:.3%} "
                f"wall={mean_wall_ms:.0f}ms ent={mean_entropy:.2f} "
                f"cfk={cf_k} trunc={trunc_rate:.2f} skip={skipped_ratio:.2f} | "
                f"probe双达标@avg={avg_double:.4f} goodput={avg_goodput:.2f} "
                f"({qps_pass}) pcie={avg_pcie:.3f} | {ep_sec:.1f}s"
            )
            if avg_double > best_probe:
                best_probe = avg_double
                save_checkpoint(model, ckpt_dir / "best.pt")
        else:
            print(f"[seed {seed} ep {ep:03d}] qps={qps:.1f} pairs={n_pairs} "
                  f"topo={topo_id or '-'} net={_net_tag} "
                  f"steps={n_steps} upd={n_updates} "
                  f"regret={mean_regret:.4f} hit100={hit_roll:.3f} "
                  f"timeout={timeout_rate:.3%} wall={mean_wall_ms:.0f}ms "
                  f"ent={mean_entropy:.2f} cfk={cf_k} trunc={trunc_rate:.2f} "
                  f"skip={skipped_ratio:.2f} | {ep_sec:.1f}s")

        save_checkpoint(model, ckpt_dir / f"latest_seed{seed}.pt")
        # 定期存快照：训练时不必跑探针（省时间），事后可对任意探针口径离线评估
        if save_every and (ep + 1) % save_every == 0:
            save_checkpoint(model, ckpt_dir / f"ep{ep:03d}_seed{seed}.pt")

    train_f.close()
    probe_f.close()
    step_f.close()
    diag_f.close()
    jsonl_f.close()
    eval_f.close()
    save_checkpoint(model, ckpt_dir / "latest.pt")
    return ckpt_dir


# ============================================================================
# 入口
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Contextual Bandit 点式打分器训练")
    parser.add_argument("--mode", choices=["train", "plot"], default=CONFIG["mode"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="逗号分隔，如 0,1,2")
    parser.add_argument("--train-qps", type=str, default=None, help="逗号分隔 QPS")
    parser.add_argument("--qps-sample", type=str, default=None,
                        choices=["choice", "uniform", "cycle"],
                        help="episode 级 QPS 采样方式：choice=离散均匀抽（默认）")
    parser.add_argument("--eval-qps", type=str, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--cf-every", type=int, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--no-instance-count", action="store_true",
                        help="（已废弃，保留兼容）实例数维度已从特征中移除，无作用")
    parser.add_argument("--no-nic-sharing", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help="反事实 rollout 进程数；1=串行（默认），8 在本机约 3.9x")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    # ---- 反事实成本控制（加速）----
    parser.add_argument("--horizon-ms", type=float, default=None,
                        help="反事实 rollout 仿真时间预算(ms)，从请求到达算；-1/不传=跑满。"
                             "命中截止未完成者用保守估计奖励。仅作用于反事实 clone。")
    parser.add_argument("--cf-sample-k", type=int, default=None,
                        help="每步只对 K 个候选跑反事实（必含动作 a），-1=全量。与 horizon 正交叠加。")
    parser.add_argument("--cf-decode-steps", type=int, default=None,
                        help="反事实 rollout 目标请求只跑 K 个 decode token 即停（tpot 取前 K 步均值），"
                             "默认 10；-1=跑满。")
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="前 N 步跳过反事实（不更新），环境照常推进。")
    parser.add_argument("--baseline-mode", choices=["centering", "loo"], default=None,
                        help="baseline：centering=含 a 均值（默认，与历史一致）；loo=排除 a。")
    parser.add_argument("--entropy-coef", type=float, default=None,
                        help="熵正则系数，loss -= coef·H(π)；0=关闭。默认 0.02。")
    parser.add_argument("--instance-choices", type=str, default=None,
                        help="每池实例数候选，逗号分隔，如 1,2,3（含单实例档）")
    parser.add_argument("--segments", type=str, default=None,
                        help="数据集片段采样 seg_len,n_seg[,seed]，如 50,20,42；覆盖整条 trace")
    parser.add_argument("--no-segments", action="store_true",
                        help="关闭片段采样，退回『前 N 行 + 打乱』口径")
    parser.add_argument("--no-skip-all-truncated", action="store_true",
                        help="关闭『全候选被截断则跳过该步』的优化")
    parser.add_argument("--no-net-rotation", action="store_true",
                        help="关闭网络档位轮转（消融对照：全程固定在 CONFIG 的 750/20000）")
    parser.add_argument("--net-jitter-cross", default=None,
                        help='episode 内机间带宽抖动区间（Mbps），如 "600,900"；给值即开启抖动')
    parser.add_argument("--net-jitter-local", default=None,
                        help='episode 内机内带宽抖动区间（Mbps），如 "15000,20000"（=15~20 Gbps）')
    parser.add_argument("--net-jitter-period", type=int, default=50,
                        help="每隔多少个决策步重采样一次带宽（默认 50）")
    parser.add_argument("--fixed-topo", default=None,
                        help='锁定单一拓扑，可选 A/B/C/D（论文收敛图用；不给则按 topo_rotation 轮转）')
    parser.add_argument("--save-every", type=int, default=0,
                        help="每 N 轮存一次快照 epNNN_seedX.pt（0=不存），供事后离线评估")
    args = parser.parse_args()

    if args.device:
        CONFIG["device"] = args.device
    if args.episodes is not None:
        CONFIG["episodes"] = args.episodes
    if args.limit is not None:
        CONFIG["limit"] = args.limit
    if args.eval_limit is not None:
        CONFIG["eval_limit"] = args.eval_limit
    if args.eval_every is not None:
        CONFIG["eval_every"] = args.eval_every
    save_every = int(getattr(args, "save_every", 0) or 0)
    CONFIG["save_every"] = save_every
    if args.cf_every is not None:
        CONFIG["cf_every"] = args.cf_every
    if args.tau is not None:
        CONFIG["tau"] = args.tau
    if args.lr is not None:
        CONFIG["lr"] = args.lr
    if args.hidden is not None:
        CONFIG["hidden"] = args.hidden
    if args.train_qps is not None:
        CONFIG["train_qps"] = [float(x) for x in args.train_qps.split(",") if x.strip()]
    if getattr(args, "qps_sample", None) is not None:
        CONFIG["qps_sample"] = args.qps_sample
    if args.eval_qps is not None:
        CONFIG["eval_qps"] = [float(x) for x in args.eval_qps.split(",") if x.strip()]
    if args.no_nic_sharing:
        CONFIG["enable_nic_sharing"] = False
    if args.seeds is not None:
        CONFIG["seeds"] = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.checkpoint_dir:
        CONFIG["checkpoint_dir"] = args.checkpoint_dir
    if args.horizon_ms is not None:
        CONFIG["horizon_ms"] = args.horizon_ms if args.horizon_ms > 0 else None
    if args.cf_sample_k is not None:
        CONFIG["cf_sample_k"] = args.cf_sample_k
    if args.cf_decode_steps is not None:
        CONFIG["cf_decode_steps"] = args.cf_decode_steps
    if args.warmup_steps is not None:
        CONFIG["warmup_steps"] = args.warmup_steps
    if args.baseline_mode is not None:
        CONFIG["baseline_mode"] = args.baseline_mode
    if args.entropy_coef is not None:
        CONFIG["entropy_coef"] = float(args.entropy_coef)
    if args.instance_choices:
        CONFIG["topo_instance_choices"] = [
            int(x) for x in args.instance_choices.split(",") if x.strip()
        ]
    if args.segments:
        parts = [p for p in args.segments.split(",") if p.strip()]
        seg = {"seg_len": int(parts[0]), "n_seg": int(parts[1]) if len(parts) > 1 else 20}
        if len(parts) > 2:
            seg["seed"] = int(parts[2])
        prev = CONFIG.get("dataset_segments") or {}
        seg.setdefault("seed", prev.get("seed", 42))
        CONFIG["dataset_segments"] = seg
    if args.no_segments:
        CONFIG["dataset_segments"] = None
    if args.no_skip_all_truncated:
        CONFIG["skip_all_truncated"] = False
    if args.no_net_rotation:
        CONFIG["net_rotation"] = []
    if args.fixed_topo:
        _want = str(args.fixed_topo).strip().upper()
        _hit = [t for t in CONFIG["topo_rotation"] if t["name"] == _want]
        if not _hit:
            raise SystemExit(f"--fixed-topo {_want} 不在 topo_rotation 里 "
                             f"(可选 {[t['name'] for t in CONFIG['topo_rotation']]})")
        CONFIG["topo_rotation"] = _hit
        # 锁定拓扑后，档位若仍轮转会让"同一拓扑"跨档位混合；论文收敛图默认单档 750
        if not args.net_jitter_cross and CONFIG.get("net_rotation"):
            CONFIG["net_rotation"] = [CONFIG["net_rotation"][0]]
    if args.net_jitter_cross:
        _c = [float(x) for x in args.net_jitter_cross.split(",") if x.strip()]
        _l = ([float(x) for x in args.net_jitter_local.split(",") if x.strip()]
              if args.net_jitter_local else
              [float(CONFIG.get("local_bandwidth_mbps", 20000.0))] * 2)
        CONFIG["net_jitter"] = {"cross": _c[:2], "local": _l[:2],
                                "period": int(args.net_jitter_period)}

    # 反事实 rollout 进程池：>=2 才启用，1 保持串行（默认，行为与改动前完全一致）
    global _EXECUTOR
    workers = int(args.workers if args.workers is not None else CONFIG.get("workers", 1))
    if workers >= 2:
        _EXECUTOR = ProcessPoolExecutor(max_workers=workers)
        print(f"反事实 rollout 并行：{workers} 进程")
    _hm = CONFIG.get("horizon_ms")
    _nj = CONFIG.get("net_jitter")
    print(
        f"网络配置：net_rotation={[n['name'] for n in (CONFIG.get('net_rotation') or [])]}"
        f" net_jitter={_nj if _nj else 'off'}"
    )
    print(
        f"加速配置：horizon_ms={_hm if _hm is not None else 'full'}"
        f" cf_sample_k={CONFIG.get('cf_sample_k', -1)}"
        f" cf_decode_steps={CONFIG.get('cf_decode_steps', -1)}"
        f" warmup_steps={CONFIG.get('warmup_steps', 0)}"
        f" baseline={CONFIG.get('baseline_mode', 'centering')}"
        f" entropy_coef={CONFIG.get('entropy_coef', 0.0)}"
        f" skip_all_trunc={CONFIG.get('skip_all_truncated', True)}"
        f" instances={CONFIG.get('topo_instance_choices')}"
        f" segments={CONFIG.get('dataset_segments')}"
    )

    # 设备可用性兜底
    if CONFIG["device"] == "cuda":
        import torch
        if not torch.cuda.is_available():
            print("CUDA 不可用，回退到 CPU")
            CONFIG["device"] = "cpu"

    if args.mode == "plot":
        from .bandit_plots import plot_all
        plot_all(Path(CONFIG["checkpoint_dir"]))
        return

    try:
        for seed in CONFIG["seeds"]:
            train_one_seed(CONFIG, int(seed), CONFIG["device"])
    finally:
        if _EXECUTOR is not None:
            _EXECUTOR.shutdown()
            _EXECUTOR = None

    # 全部 seed 跑完后画图
    try:
        from .bandit_plots import plot_all
        plot_all(Path(CONFIG["checkpoint_dir"]))
    except Exception as exc:
        print(f"画图跳过: {exc}")


if __name__ == "__main__":
    main()
