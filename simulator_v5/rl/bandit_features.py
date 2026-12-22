"""Contextual Bandit 点式打分器的特征与奖励（v5，14 维）。

特征口径（每个候选配对一行，共 14 维，按类别连续排列）：
    请求级（3 维，9 候选共享同一值，靠 MLP 交互生效）
        0  log1p(prompt_tokens)                       # 输入长度
        1  log1p(response_tokens)                     # 输出长度
        2  log1p(QPS)                                 # 全局负载
    绝对能力（3 维，同类：都是"这一侧有多强"，不含实例数乘子）
        3  log1p(P 池 FLOPS)                          # 输入侧算力 TFLOPS
        4  log1p(D 池 MEM_BW)                         # 输出侧显存带宽 GB/s
        5  log1p(链路标称带宽 Mbps)                    # 连接两侧的传输能力
    匹配度（3 维，能力/链路的量级是否匹配当前请求）
        6  p_match  (输入侧)                          # 1 - PSO 非对称容量损失
        7  n_match  (网络侧)                          #
        8  d_match  (输出侧)                          #
    负载健康度（3 维，越大越空闲）
        9  p_health                                   # 1 - s(负载)，s(x)=x/(1+x)
       10  d_health                                   # 1 - s(负载)
       11  net_health                                 # 1/(1+链路占用率)
    SLO 可行性（2 维，这个请求对这条链路够不够）
       12  log((t_pre + t_kv) / (SLO_TTFT/1000))      # TTFT 余量（含传输）
       13  log(t_dec / (SLO_TPOT/1000))               # TPOT 余量（不含传输）

物理量（全部由仿真机器参数与请求规模算出，忽略排队）：
    t_pre = TTFTProfile.predict_ms(prompt_tokens) / speed_factor
    t_kv  = KV_bytes × 8 / (标称带宽 Mbps × 1000)          [ms]
    t_dec = KV_bytes / (MEM_BW GB/s × 1e6)                  [ms]
    KV_bytes = prompt_tokens × kv_per_token × compress_factor

设计说明：
- 能力三项（3/4/5）同属"表达力"：P 侧算力、D 侧显存带宽、中间链路带宽。它们
  只描述硬件标称值，**不乘实例数**——实例数已由负载健康度的分母表达，重复相乘
  会让同一台机器在不同池规模下出现两套"能力"读数。
- 6/7/8 与 12/13 的区别：匹配度看"量级是否配得上"，SLO 可行性看"这个具体请求
  能否按时完成"。同样能力的池，服务轻请求绰绰有余、服务重请求直接崩。
- 12/13 必须是**候选级**比值：只加 log1p(SLO) 的话 SLO 是请求级常数，softmax
  平移不变会被直接消掉，等于没加。
- 传输只进 12，不进 13：TTFT 含 KV 传输，TPOT 不含。
- net_health 按**候选实际所走链路**计算窗口占用率：
    本地候选 (P_i,D_i)：该机 PCIe 专用链路，窗口 1000ms，分母 local_bandwidth_mbps
    跨机候选 (P_i,D_j)：P 出向 + D 入向两端网卡取较大值，窗口 3000ms，
                        分母 cross_bandwidth_mbps
  健康度 = 1/(1+占用率)，占用率 0→1.0、0.5→0.67、1.0→0.5，永不塌缩为 0。
- 0/1/2 是请求级上下文，广播到所有候选，只能通过 MLP 非线性交互影响排序。
- 归一化（running mean/std）在模型内部完成，见 ``PointwiseBanditScorer``。

奖励（v5：分开算再加权，不再用 min/max 统合）：
    r_ttft = SLO_TTFT / ttft
    r_tpot = SLO_TPOT / tpot
    r_raw   = w_ttft × r_ttft + w_tpot × r_tpot      # 0.7 / 0.3，权重可配置
    r_train = R × r_raw / (r_raw + R)                # 软饱和，R=3.0，值域 (0, R)
分开加权的好处：一项严重违例时不会被另一项的富余完全掩盖，梯度能同时看到两侧。
软饱和的好处：严格单调、处处有梯度、无截断点，P90 不贴顶，advantage 不因压平趋零。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

# v5：重排为「请求级 / 绝对能力 / 匹配度 / 负载 / SLO」五段，能力项去掉实例数乘子，
# 奖励改为 TTFT/TPOT 加权和。版本号提升以拒绝旧权重（旧顺序不兼容）。
BANDIT_FEATURE_VERSION = 6
BANDIT_FEATURE_DIM = 11

# 奖励权重（TTFT 更靠近用户体感，权重大一些）
REWARD_W_TTFT = 0.7
REWARD_W_TPOT = 0.3


def _log1p(x: float) -> float:
    return float(np.log1p(max(0.0, float(x))))


def _log_ratio(numerator: float, denominator: float) -> float:
    """log(分子/分母)，≈0 表示刚好卡线，>0 会超，<0 有余量。"""
    ratio = max(float(numerator), 0.0) / max(float(denominator), 1e-9)
    return float(np.log(max(ratio, 1e-6)))


def _kv_bytes_per_token(env) -> float:
    from ..env.pools import QWEN25_7B_KV_BYTES_PER_TOKEN

    compress = float(getattr(env.args, "compress_factor", 1.0) or 1.0)
    return float(QWEN25_7B_KV_BYTES_PER_TOKEN) * compress


def _request_slo(env, obs):
    """读取当前请求的 (ttft_ms, tpot_ms)。

    注意：obs 对应的是「尚未被 _handle_arrival 处理的下一请求」，此时
    ``env.request_slo`` 里还没有它，所以不能只查字典，必须用确定性分档函数
    ``_request_slo_for`` 现算，否则会静默回退到全局默认 SLO。
    """
    payload = obs.current_request or {}
    rid = payload.get("request_id")
    slo = getattr(env, "request_slo", {}).get(rid)
    if not (isinstance(slo, (tuple, list)) and len(slo) >= 2):
        fn = getattr(env, "_request_slo_for", None)
        if fn is not None and rid is not None:
            slo = fn(
                rid,
                int(payload.get("prompt_tokens", 0)),
                int(payload.get("response_tokens", 0)),
            )
    if isinstance(slo, (tuple, list)) and len(slo) >= 2:
        return float(slo[0]), float(slo[1])
    return float(getattr(env.args, "slo_ttft_ms", 1000.0)), float(
        getattr(env.args, "slo_tpot_ms", 50.0)
    )


def structural_mask(env, obs) -> np.ndarray:
    """只过滤**结构性不可用**：池不存在 / 实例数 0 / 并发上限 0。

    临时过载不过滤——过载正是策略该学会规避的，提前过滤等于把答案喂给它。
    """
    mask = np.asarray(obs.mask, dtype=bool).copy()
    pair_names = getattr(obs, "pair_names", None) or list(env.pairs)
    for slot, (p_name, d_name) in enumerate(pair_names):
        if not mask[slot] or not p_name or not d_name:
            mask[slot] = False
            continue
        p_spec = env.prefill_specs.get(p_name)
        d_spec = env.decode_specs.get(d_name)
        if p_spec is None or d_spec is None:
            mask[slot] = False
        elif int(getattr(p_spec, "instances", 0)) <= 0:
            mask[slot] = False
        elif int(getattr(d_spec, "instances", 0)) <= 0:
            mask[slot] = False
        elif float(getattr(d_spec, "max_decode_req_num", 0.0)) <= 0:
            mask[slot] = False
    return mask


def build_bandit_features(env, obs) -> np.ndarray:
    """根据当前观察构造 [N, 14] 的候选特征矩阵（列顺序见模块 docstring）。

    无效槽位（mask=False）填 0，由调用方在 softmax 前 mask 掉，不参与归一化。
    """
    pair_feats = np.asarray(obs.pair_feats, dtype=np.float32)   # (N, 6)
    mask = np.asarray(obs.mask, dtype=bool)                     # (N,)
    n = pair_feats.shape[0]
    dim = BANDIT_FEATURE_DIM
    feats = np.zeros((n, dim), dtype=np.float32)

    payload = obs.current_request or {}
    prompt_tokens = int(payload.get("prompt_tokens", 0))
    response_tokens = int(payload.get("response_tokens", 0))
    qps = float(getattr(env.args, "qps", 0.0) or 0.0)
    log_prompt = _log1p(prompt_tokens)
    log_response = _log1p(response_tokens)
    # v6：QPS 与 SLO 都不再进入 state。
    #   - 训练时 QPS 固定 ⇒ QPS 维是常量（死维）；
    #   - SLO 参考固定且全局调度只需"选最快" ⇒ 请求严格度由奖励函数承担，
    #     不需要策略感知，删掉也避免了预测器估计值进入 state。

    slo_ttft_ms, slo_tpot_ms = 0.0, 0.0   # 保留变量名以便下方兼容，不再使用
    kv_bytes = 0.0

    # pair_names 与 obs.pairs / mask 同序，空串表示该槽位不活跃
    pair_names = getattr(obs, "pair_names", None)
    if pair_names is None:
        pair_names = [(p or "", d or "") for p, d in env.pairs]

    for slot in range(n):
        if not mask[slot]:
            continue
        p_name, d_name = pair_names[slot]
        if not p_name or not d_name:
            continue
        # 0-1 请求级（广播）
        feats[slot, 0] = log_prompt
        feats[slot, 1] = log_response

        p_spec = env.prefill_specs.get(p_name)
        d_spec = env.decode_specs.get(d_name)

        # 2-4 绝对能力：P 算力 / D 显存带宽 / 链路带宽（不乘实例数）
        feats[slot, 2] = _log1p(float(getattr(p_spec, "flops", 0.0) or 0.0))
        feats[slot, 3] = _log1p(float(getattr(d_spec, "mem_bandwidth", 0.0) or 0.0))
        bandwidth_mbps = float(env._link_bandwidth_mbps(p_name, d_name))
        feats[slot, 4] = _log1p(bandwidth_mbps)

        # 5-10 匹配度(3) + 负载健康度(3)，顺序与 pair_feats 一致；
        # 实例数体现在 health 的分母里（effective_capacity × instances）
        feats[slot, 5:11] = pair_feats[slot]
    return feats


# ---------------------------------------------------------------------------
# 奖励：TTFT / TPOT 分别算再加权，不再用 min/max 统合
# ---------------------------------------------------------------------------
#   r_ttft = SLO_TTFT / ttft      r_tpot = SLO_TPOT / tpot
#   r_raw  = w_ttft × r_ttft + w_tpot × r_tpot   # 未裁剪，评估 / regret 用
#   r_train = clip(r_raw, 0.01, 3.0)             # 训练 advantage 用，全正值
# 说明：分开加权后，一项严重违例不会被另一项的富余掩盖；权重默认 0.7 / 0.3，
# 由 CONFIG["reward_w_ttft"] / ["reward_w_tpot"] 传入，全程训练保证一致。


# ===========================================================================
# 奖励 v5：quality × token_weight（S1 第 5 轮）
# ===========================================================================
# 设计要点：
#   1. TTFT / TPOT 分别算质量再加权（0.7 / 0.3），保留归因，不像 legacy 的 max
#      那样只看最差项、丢掉 prefill/decode 谁先炸的信息。
#   2. 去掉 e2e 项：e2e ≈ ttft + tpot·n_out，与 token_weight 重复计罚。
#   3. 不给软饱和：r 本身有界 [-3, 3]（quality∈[-1,1] × w∈[0,3]），
#      再加饱和只会让曲线过早变平。
#   4. Σr 是 token goodput 的软化版（quality≤1 是"达标折扣"），量纲天然对齐。
#
# 注意：reward 绝对值跨 episode 不可比（QPS 与候选数会改变量纲），
#      训练效果的主证据是 per-step regret，不是 reward 绝对值。
REF_TOKENS = 1268.5   # 训练集（50×20 片段采样）prompt+response 的中位数

# 奖励参考 SLO（固定常量，不随请求变化、不随 episode 变化）
REWARD_SLO_TTFT_MS = 6000.0
REWARD_SLO_TPOT_MS = 20.0

# QPS 维度的固定归一化区间（= 训练时 episode 级采样集合的上下界）。
# 换训练 QPS 集合时必须同步修改，并 bump BANDIT_FEATURE_VERSION。
QPS_NORM_LO = 5.0
QPS_NORM_HI = 8.0
QPS_Z_MU = 0.5 * (_log1p(QPS_NORM_LO) + _log1p(QPS_NORM_HI))
QPS_Z_SD = max(0.5 * (_log1p(QPS_NORM_HI) - _log1p(QPS_NORM_LO)), 1e-6)


def _q(x: float) -> float:
    """分段线性质量因子。x = actual / slo。

    x <= 1 : 1 - 0.5x      -> [0.5, 1.0]   达标段，斜率 -0.5
    x >  1 : 0.5 - (x-1)   -> (-1.0, 0.5)  超时段，斜率 -1.0（尾部厌恶，2 倍于达标段）
    """
    x = float(x)
    if x <= 1.0:
        return 1.0 - 0.5 * x
    return max(-1.0, 0.5 - (x - 1.0))


def quality_components(record) -> Tuple[float, float]:
    """返回 (q_ttft, q_tpot)，按**固定奖励参考 SLO** 归一化到 [-1, 1]。

    v6：奖励参考从"每请求的真实 SLO"改成全局常量 (6000ms, 20ms)。
    理由：全局调度的目标就是"在候选里挑最快的"，请求严格度不该改变排序；
    而 env 侧的真实 SLO（3 档）仍照旧驱动二级调度器与评估指标。
    """
    ttft = max(float(record.ttft_ms), 0.0)
    tpot = max(float(record.tpot_ms), 0.0)
    return (
        _q(ttft / REWARD_SLO_TTFT_MS),
        _q(tpot / REWARD_SLO_TPOT_MS),
    )


def compose_quality(q_ttft: float, q_tpot: float,
                    w_ttft: float = REWARD_W_TTFT, w_tpot: float = REWARD_W_TPOT) -> float:
    """quality = w_ttft·q_ttft + w_tpot·q_tpot ∈ [-1, 1]。"""
    return float(w_ttft * q_ttft + w_tpot * q_tpot)


def token_weight(served_tokens: float, ref_tokens: float = REF_TOKENS) -> float:
    """token 权重 = min(3, served/ref) ∈ [0, 3]。"""
    return float(min(3.0, max(float(served_tokens), 0.0) / max(float(ref_tokens), 1e-9)))


def compute_train_reward(record, ref_tokens: float = REF_TOKENS,
                         w_ttft: float = REWARD_W_TTFT,
                         w_tpot: float = REWARD_W_TPOT):
    """v5 训练奖励：r = quality × token_weight ∈ [-3, 3]。

    返回 (r, aux)，aux 含 q_ttft / q_tpot / quality / w_token，供日志与分量图使用。
    """
    q_ttft, q_tpot = quality_components(record)
    quality = compose_quality(q_ttft, q_tpot, w_ttft, w_tpot)
    served = float(record.prompt_tokens) + float(record.response_tokens)
    w_token = token_weight(served, ref_tokens)
    r = float(quality * w_token)
    aux = {
        "q_ttft": float(q_ttft),
        "q_tpot": float(q_tpot),
        "quality": float(quality),
        "w_token": float(w_token),
    }
    return r, aux


__all__ = [
    "BANDIT_FEATURE_VERSION",
    "BANDIT_FEATURE_DIM",
    "REWARD_W_TTFT",
    "REWARD_W_TPOT",
    "REF_TOKENS",
    "build_bandit_features",
    "structural_mask",
    "_q",
    "quality_components",
    "compose_quality",
    "token_weight",
    "compute_train_reward",
]
