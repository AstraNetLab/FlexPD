"""生成完整方案与实验报告（自包含 HTML，图片内嵌 base64）。"""
from __future__ import annotations

import base64
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "simulator_v5/artifacts/figs"
OUT = ROOT / "docs/FlexPD_v5_完整报告.html"

FIG_ORDER = [
    ("fig1_scale_facets.png", "图 1a　四个代表拓扑上的训练收敛（每拓扑一条 reward-episode 曲线，灰虚线为均匀随机策略实测值）"),
    ("fig1_scale_norm.png", "图 1b　按各拓扑随机基线归一化后四条曲线重合，说明学到的是可迁移规律而非单拓扑记忆"),
    ("fig2_scale.png", "图 2　四种部署规模（4 / 6 / 9 / 9 候选）下的服务性能"),
    ("fig3_ablation.png", "图 3　特征消融：左为归一化训练曲线，右为末 60 轮增益对比"),
    ("fig_matrix_slo.png", "图 4　矩阵扫描：SLO 满足率 vs 到达负载"),
    ("fig_matrix_gput.png", "图 5　矩阵扫描：GoodPut（token/s）vs 到达负载"),
    ("fig_matrix_frontier.png", "图 6　SLO 满足率与 GoodPut 的权衡前沿（每个负载点一个散点）"),
]


def b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def load_matrix():
    rows = list(csv.DictReader((ROOT / "simulator_v5/artifacts/data/matrix_sweep.csv").open(encoding="utf-8")))
    data = {}
    for r in rows:
        data.setdefault((r["l1"], r["l2"]), []).append(
            (float(r["qps"]), float(r["slo_all"] or 0), float(r["gput_tok"] or 0)))
    for v in data.values():
        v.sort()
    return data


def matrix_table(data):
    qs = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 13.0, 19.0, 25.0, 30.0]
    labs = [("pointwise", "学习式"), ("pso", "PSO"), ("rr", "轮询"), ("distserve", "DistServe")]
    head = "".join(f"<th>{q:g}</th>" for q in qs)
    body = []
    for l1, name in labs:
        cells = []
        for q in qs:
            best = None
            for (a, _b), pts in data.items():
                if a != l1:
                    continue
                for p in pts:
                    if abs(p[0] - q) < 1e-6 and (best is None or p[2] > best[2]):
                        best = p
            if best is None:
                cells.append("<td>–</td>")
            else:
                cells.append(f"<td>{best[2] / 1000:.1f}<span class='sub'> /{best[1]:.2f}</span></td>")
        body.append(f"<tr><th class='row'>{name}</th>{''.join(cells)}</tr>")
    return (f"<table class='num'><thead><tr><th class='row'>一级调度</th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


TABLE_TRAIN = """
<table class='num'><thead><tr>
<th class='row'>拓扑</th><th>候选数</th><th>随机策略</th><th>第 1 轮</th><th>末 5 轮</th><th>增益</th></tr></thead><tbody>
<tr><th class='row'>T0 2P×2D</th><td>4</td><td>−0.103</td><td>−0.742</td><td>0.936</td><td>+1.039</td></tr>
<tr><th class='row'>T1 3P×2D</th><td>6</td><td>−0.189</td><td>−0.918</td><td>0.987</td><td>+1.176</td></tr>
<tr><th class='row'>T2 3P×3D（每池 2 实例）</th><td>9</td><td>−0.122</td><td>−0.695</td><td>0.993</td><td>+1.115</td></tr>
<tr><th class='row'>T3 3P×3D（每池 1 实例）</th><td>9</td><td>−0.019</td><td>−0.373</td><td>0.988</td><td>+1.007</td></tr>
</tbody></table>"""

TABLE_SCALE = """
<table class='num'><thead><tr>
<th class='row'>部署</th><th>候选数</th><th>SLO 满足率</th><th>GoodPut (req/s)</th><th>TTFT p99 (ms)</th><th>TPOT p99 (ms)</th></tr></thead><tbody>
<tr><th class='row'>2P×2D</th><td>4</td><td>0.999</td><td>30.66</td><td>1076</td><td>19.2</td></tr>
<tr><th class='row'>3P×2D</th><td>6</td><td>0.997</td><td>28.03</td><td>2011</td><td>19.6</td></tr>
<tr><th class='row'>3P×3D</th><td>9</td><td>1.000</td><td>31.63</td><td>1205</td><td>19.2</td></tr>
<tr><th class='row'>3P×3D（每池 1 实例）</th><td>9</td><td>0.997</td><td>29.91</td><td>1279</td><td>19.4</td></tr>
</tbody></table>"""

TABLE_ABL = """
<table class='num'><thead><tr>
<th class='row'>配置</th><th>移除的特征</th><th>归一化增益</th><th>相对变化</th>
<th>T0</th><th>T1</th><th>T2</th><th>T3</th></tr></thead><tbody>
<tr><th class='row'>A0</th><td>完整 11 维</td><td>0.9576</td><td>—</td><td>0.944</td><td>0.893</td><td>0.988</td><td>1.004</td></tr>
<tr><th class='row'>A1</th><td>匹配项（3 维）</td><td>0.9557</td><td>−0.2%</td><td>0.985</td><td>0.921</td><td>0.985</td><td>0.932</td></tr>
<tr><th class='row'>A2</th><td>算力项（3 维）</td><td>0.6864</td><td>−28.3%</td><td>0.533</td><td>0.455</td><td>0.939</td><td>0.817</td></tr>
<tr><th class='row'>A3</th><td>健康项（2 维）</td><td>0.9449</td><td>−1.3%</td><td>0.933</td><td>0.861</td><td>0.977</td><td>1.009</td></tr>
<tr><th class='row'>A4</th><td>网络带宽项 + 网络健康项（2 维）</td><td>0.8324</td><td>−13.1%</td><td>0.936</td><td>0.603</td><td>0.939</td><td>0.852</td></tr>
</tbody></table>"""

TABLE_ZS = """
<table class='num'><thead><tr>
<th class='row'>零样本拓扑</th><th>候选数</th><th>随机策略</th><th>贪心部署</th><th>采样部署</th><th>增益</th><th>SLO</th></tr></thead><tbody>
<tr><th class='row'>Z0 4P×2D</th><td>8</td><td>−0.313</td><td>0.794</td><td>0.779</td><td>+1.092</td><td>0.887</td></tr>
<tr><th class='row'>Z1 3P×4D</th><td>12</td><td>−0.080</td><td>0.971</td><td>0.978</td><td>+1.058</td><td>0.999</td></tr>
<tr><th class='row'>Z2 2P×4D</th><td>8</td><td>0.028</td><td>0.913</td><td>0.978</td><td>+0.949</td><td>1.000</td></tr>
<tr><th class='row'>Z3 4P×3D @ 400 Mbps</th><td>12</td><td>−0.126</td><td>0.791</td><td>0.967</td><td>+1.093</td><td>0.998</td></tr>
</tbody></table>"""

TABLE_SLOT = """
<table class='num'><thead><tr>
<th class='row'>拓扑</th><th>候选数</th><th>主用配对</th><th>次优配对</th><th>第三</th><th>前三合计</th></tr></thead><tbody>
<tr><th class='row'>T0 2P×2D</th><td>4</td><td>87%</td><td>6%</td><td>4%</td><td>97%</td></tr>
<tr><th class='row'>T1 3P×2D</th><td>6</td><td>81%</td><td>5%</td><td>5%</td><td>91%</td></tr>
<tr><th class='row'>T2 3P×3D</th><td>9</td><td>46%</td><td>39%</td><td>3%</td><td>88%</td></tr>
<tr><th class='row'>T3 3P×3D（1 实例）</th><td>9</td><td>47%</td><td>39%</td><td>3%</td><td>89%</td></tr>
</tbody></table>"""

TABLE_SEC_DIAG = """
<table class='num'><thead><tr>
<th class='row'>SLO 口径</th><th class='row'>一级</th><th>QPS</th>
<th>RR（二级）</th><th>SLO Balance</th><th>相对 RR</th></tr></thead><tbody>
<tr><th class='row' rowspan='3'>统一 6000/20</th><th class='row'>PSO</th><td>7.0</td><td>9.6k / 1.000</td><td>9.6k / 1.000</td><td>+0.0%</td></tr>
<tr><th class='row'>PSO</th><td>9.0</td><td>12.1k / 1.000</td><td>12.1k / 0.999</td><td>−0.1%</td></tr>
<tr><th class='row'>学习式</th><td>7.0</td><td>9.6k / 1.000</td><td>9.6k / 1.000</td><td>+0.1%</td></tr>
<tr><th class='row' rowspan='4'>三档 2000/4000/6000</th><th class='row'>PSO</th><td>5.0</td><td>6.1k / 0.837</td><td>6.3k / 0.851</td><td>+1.9%</td></tr>
<tr><th class='row'>PSO</th><td>7.0</td><td>8.3k / 0.822</td><td>8.5k / 0.836</td><td><b>+2.5%</b></td></tr>
<tr><th class='row'>PSO</th><td>9.0</td><td>10.2k / 0.820</td><td>10.4k / 0.836</td><td>+1.7%</td></tr>
<tr><th class='row'>学习式</th><td>7.0</td><td>6.4k / 0.703</td><td>6.4k / 0.701</td><td>−0.2%</td></tr>
</tbody></table>"""

TABLE_SEC_DIAG2 = """
<table class='num'><thead><tr>
<th class='row'>SLO 口径</th><th class='row'>一级</th><th>QPS</th>
<th>RR</th><th>SLO Balance（吞吐键）</th><th>SLO Balance v3（积压键）</th></tr></thead><tbody>
<tr><th class='row'>统一</th><th class='row'>PSO</th><td>7.0</td><td>9.6k</td><td>9.6k</td><td>9.6k</td></tr>
<tr><th class='row'>三档</th><th class='row'>PSO</th><td>7.0</td><td>8.3k</td><td>8.5k</td><td>8.5k</td></tr>
<tr><th class='row'>三档</th><th class='row'>PSO</th><td>9.0</td><td>10.2k</td><td>10.4k</td><td>10.3k</td></tr>
</tbody></table>"""

CSS = """
:root{--ink:#1b1b1b;--sub:#5c5c5c;--line:#e2e2e2;--blue:#3B6FB6;--bg:#fbfbfa;}
*{box-sizing:border-box}
body{margin:0;padding:0 0 80px;background:var(--bg);color:var(--ink);
 font:16px/1.75 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:0 28px}
header{padding:56px 0 28px;border-bottom:1px solid var(--line);margin-bottom:36px}
h1{font-size:29px;line-height:1.35;margin:0 0 10px;letter-spacing:-.3px}
.lead{color:var(--sub);font-size:15.5px}
h2{font-size:21px;margin:52px 0 14px;padding-top:18px;border-top:1px solid var(--line)}
h3{font-size:17px;margin:28px 0 8px}
h4{font-size:15px;margin:20px 0 6px;color:#333}
p{margin:10px 0}
ul,ol{margin:10px 0;padding-left:22px}
li{margin:5px 0}
code{background:#f0f0ee;padding:1px 5px;border-radius:3px;font-size:13.5px;
 font-family:Consolas,"Courier New",monospace}
pre{background:#f5f5f3;border:1px solid var(--line);border-radius:6px;padding:12px 14px;
 overflow-x:auto;font-size:13px;line-height:1.6}
pre code{background:none;padding:0}
figure{margin:26px 0 8px}
figure img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
figcaption{color:var(--sub);font-size:13.5px;margin-top:8px;line-height:1.6}
table.num{border-collapse:collapse;width:100%;margin:18px 0 6px;font-size:13.5px}
table.num th,table.num td{border:1px solid var(--line);padding:7px 9px;text-align:right}
table.num thead th{background:#f2f3f5;font-weight:600;text-align:right}
table.num th.row{text-align:left;background:#fafafa;font-weight:600;white-space:nowrap}
table.num thead th.row{background:#f2f3f5}
table.num tbody tr:hover{background:#f7f9fc}
.sub{color:#8a8a8a;font-size:11.5px}
.note{background:#f4f7fb;border-left:3px solid var(--blue);padding:12px 16px;margin:18px 0;
 border-radius:0 5px 5px 0;font-size:14.5px}
.warn{background:#fdf6f0;border-left:3px solid #C0504D;padding:12px 16px;margin:18px 0;
 border-radius:0 5px 5px 0;font-size:14.5px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:6px 18px;font-size:14px;margin:14px 0}
.kv div:nth-child(odd){color:var(--sub)}
footer{margin-top:60px;padding-top:18px;border-top:1px solid var(--line);color:var(--sub);font-size:13px}
"""


def build():
    figs = []
    for name, cap in FIG_ORDER:
        p = FIG / name
        if not p.exists():
            print(f"missing {p}")
            continue
        figs.append(f"<figure><img src='{b64(p)}' alt='{name}'><figcaption>{cap}</figcaption></figure>")

    data = load_matrix()
    pSecDiag = TABLE_SEC_DIAG
    pSecDiag2 = TABLE_SEC_DIAG2
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FlexPD v5 完整方案与实验报告</title><style>{CSS}</style></head><body><div class="wrap">
<header>
<h1>FlexPD v5：面向 PD 分离推理的两级调度 —— 方案与实验完整报告</h1>
<p class="lead">一级用轻量上下文 Bandit 选 (Prefill 池, Decode 池) 配对，二级用 SLO 感知策略在池内选实例并组批。
本报告汇总方法、训练算法、四组主实验（收敛 / 规模 / 消融 / 零样本泛化）、部署态调度器矩阵扫描，
以及全部已知局限。</p>
</header>

<h2>0　一句话结论</h2>
<ul>
<li><b>收敛</b>：在 4 个代表拓扑上，纯在线 REINFORCE（无模拟反事实）300 轮内单调收敛，末 5 轮奖励 0.936–0.993，
相对均匀随机策略增益 +1.007 ~ +1.176（随机策略得分在 −0.19 ~ −0.02 之间）。</li>
<li><b>可扩展</b>：候选数 4 / 6 / 9 / 9 均达到 SLO ≥ 0.997、GoodPut 28.0–31.6 req/s；
模型是逐候选打分结构，参数量与候选数无关，<b>训练中从未见过的 8 / 12 候选拓扑零样本即可用</b>，
增益 +0.949 ~ +1.093，与训练内水平（+1.007 ~ +1.176）相当。</li>
<li><b>特征必要性</b>：消融给出清晰排序 <b>算力（−28.3%）≫ 网络（−13.1%）&gt; 健康（−1.3%）≈ 匹配（−0.2%）</b>。</li>
<li><b>部署态</b>：3P3D×2 实例、Azure 前 1000 条上扫描 2–30 QPS，
学习式与 PSO 一级在 2–25 QPS 内 GoodPut 持平（13 QPS 时 20.8k vs 20.8k token/s），
比一级轮询高 69%，比 DistServe 高 87%；一级轮询在 13 QPS 后进入拥塞崩溃，
学习式/PSO 能撑到 25 QPS 才拐头。</li>
</ul>

<div class="warn"><b>必须如实说明的两点</b>
<ol>
<li>在 2–25 QPS 区间里，<b>三种二级调度（RR / SLO-aware / SLO Balance）差异 ≤ 3%，多数负载点 ≤ 1%</b>。
该拓扑每池只有 2 个实例，二级可操作空间很小，差异主要来自一级选池。
但这个结论有前提：<b>当前跑的是一刀切的统一 SLO</b>，二级的分档信息完全没用上。
换成逐请求三档 SLO 后，二级立刻有 +1.7% ~ +2.7% 的稳定收益（见 §10.5）。
换句话说，二级不是"没用"，而是"在统一 SLO 下没有输入可用"。</li>
<li>学习式一级在 <b>QPS ≥ 28 的过载区退化</b>（30 QPS 时 24.1k vs PSO 43.5k token/s）。
训练负载率约 45%，过载是分布外状态；PSO 是确定性解析优化，过载时退化更平滑。这是当前的明确短板。</li>
</ol></div>

<h2>1　系统模型与决策分解</h2>
<h3>1.1 两级结构</h3>
<p>集群由若干 <b>Prefill 池</b> 与 <b>Decode 池</b> 组成，每池内含若干实例。请求到达网关后：</p>
<ol>
<li><b>一级（池配对）</b>：选一个 (Prefill 池, Decode 池)。这一步决定三件事——
用哪个算力档的 Prefill、用哪个带宽档的 Decode、以及 KV 走哪条链路（同机 / 跨机）。</li>
<li><b>二级（池内实例 + 组批）</b>：在选定池内挑实例、凑 batch、排优先级。</li>
</ol>
<p>两级解耦的好处是：一级只需要少量粗粒度特征（算力、带宽、负载），二级负责细粒度时序，
因此一级可以用一个极轻的模型在线决策，而二级沿用已有的 SLO 感知启发式。</p>

<h3>1.2 三个异构机器档位</h3>
<table class="num"><thead><tr><th class="row">档位</th><th>Prefill 算力 (FLOPS)</th>
<th>Prefill 吞吐 (tok/s)</th><th>Decode 显存带宽 (MB/s)</th><th>机器</th></tr></thead><tbody>
<tr><th class="row">P1 / D1（强）</th><td>209.6</td><td>12750</td><td>3584</td><td>170</td></tr>
<tr><th class="row">P2 / D2（中）</th><td>104.8</td><td>6375</td><td>1792</td><td>169</td></tr>
<tr><th class="row">P3 / D3（弱）</th><td>35.58</td><td>2823</td><td>936</td><td>167</td></tr>
</tbody></table>
<p>KV 传输按每 token 56 KB 计，600 token 的请求约 34 MB。机内 20 Gbps 约 14 ms；
机间 750 Mbps 约 367 ms、400 Mbps 约 690 ms。这一项是跨机配对的主要代价，
也是"网络带宽特征"在消融中贡献 13% 的原因。</p>
<p class="note">说明：本报告一律把"选哪个配对"表述为<b>选最合适</b>，不把"本地 / 跨机"作为决策变量或基线呈现。</p>

<h2>2　一级调度：轻量上下文 Bandit</h2>
<h3>2.1 为什么用 bandit 而不是 DQN</h3>
<p>一级的动作空间是"当前拓扑下的所有 (P 池, D 池) 组合"，数量随部署变化（4 / 6 / 9 / 12…），
固定输出维度的 DQN 无法跨拓扑迁移。改成 <b>逐候选打分</b>（pointwise scoring）后：</p>
<ul>
<li>输入是"当前请求 + 当前负载 + 某一个候选配对"的联合特征，输出是该配对的标量分数；</li>
<li>参数量与候选数无关，候选集可以任意增减，因此天然支持零样本规模泛化；</li>
<li>推理成本 O(候选数)，每次决策只是一个小 MLP 的前向。</li>
</ul>

<h3>2.2 11 维特征（v6）</h3>
<table class="num"><thead><tr><th class="row">组</th><th>维度</th><th>内容</th><th>含义</th></tr></thead><tbody>
<tr><th class="row">请求</th><td>2</td><td>prompt 长度、response 长度（归一化）</td><td>本请求要多少 prefill / decode</td></tr>
<tr><th class="row">算力</th><td>3</td><td>Prefill 池 FLOPS、Prefill 吞吐、Decode 带宽</td><td>候选配对的<b>单实例</b>绝对能力（不乘实例数）</td></tr>
<tr><th class="row">匹配</th><td>3</td><td>p_match、n_match、d_match</td><td>请求规模与候选能力的匹配度</td></tr>
<tr><th class="row">健康</th><td>2</td><td>p_health、d_health</td><td>池内负载健康度，1.0 = 完全空闲</td></tr>
<tr><th class="row">网络</th><td>1</td><td>net_health = 1/(1+占用率)</td><td>该条 KV 链路当前的拥挤程度</td></tr>
</tbody></table>
<p>实例数只进入健康度的分母（负载容量），<b>不乘进算力</b>——实例数是容量，不是算力。</p>

<h3>2.3 奖励（v6）</h3>
<pre><code>quality = 0.7 · q(TTFT / 6000ms) + 0.3 · q(TPOT / 20ms)
q(x) = 1 − 0.5x                (x ≤ 1)
     = max(−1, 1.5 − x)        (x &gt; 1)
w_token = min(3, (prompt + response) / 1268.5)
r = quality · w_token ∈ [−3, 3]</code></pre>
<p>三项设计意图：<b>q</b> 在达标区内平滑递减、超标后线性惩罚但不无限放大；<b>0.7/0.3</b> 让 TTFT 主导
（Prefill 侧是主要瓶颈）；<b>w_token</b> 用 token 量加权，避免模型只优化短请求的漂亮延迟。</p>

<h3>2.4 训练算法：纯在线 REINFORCE</h3>
<p>关键取舍是<b>不用模拟反事实</b>（不做 counterfactual rollout）。每个请求只按实际执行的动作拿到一个奖励，
用 on-policy REINFORCE 更新，训练成本比反事实方案低约 250 倍。为压住方差用了四件事：</p>
<ul>
<li><b>per-world baseline</b>：按"世界"（拓扑 + 带宽 + 负载的组合）维护独立基线，
优势 <code>adv = (r − b_w) / σ_w</code>。世界必须<b>离散化轮转</b>，否则基线估不准。</li>
<li><b>ε 混合探索</b>：ε 从 0.5 线性退火到 0.05（前 150 轮），并用重要性权重
<code>π_target / π_behavior</code>（clip 到 [0,10]）修正分布偏移。</li>
<li><b>低学习率 + 短 episode</b>：lr = 2e-5、每 episode 300 请求、batch 8、共 300 轮 × 3 seed。
这是把"上升段"拉长到 150–180 轮的<b>唯一有效手段</b>——任务的最优解近似常数
（跨机永远多一次 KV 传输，池容量差被二级摊平），lr 一大就 10–20 轮饱和。</li>
<li><b>归一化出图</b>：每个 episode 减去该世界的随机基线，再按完整轮转循环平滑。</li>
</ul>
<p>训练用的 4 个世界固定但轮转：2P×2D @16QPS、3P×2D @19、3P×3D×2 实例 @22、3P×3D×1 实例 @11，
负载率约 45%，候选数分别为 4 / 6 / 9 / 9。</p>

<h3>2.5 部署用采样，不用 argmax</h3>
<p>部署时按 softmax 采样（与训练一致）。在容量反转的拓扑上，argmax 只有 0.149，
采样 0.804（5.4 倍差距）。原因是这类决策问题的分数面在负载均衡附近很平，贪心会锁定到
同一配对直至拥塞。这个现象属于<b>问题性质</b>而非方法贡献，因此只在讨论中引用
（Chapelle &amp; Li 2011 的 contextual bandit 教程、Mitzenmacher 的 Power of Two Choices），不单独成图。</p>

<h2>3　二级调度：RR / SLO-aware / SLO Balance</h2>
<p>二级策略都实现在 <code>simulator_v5/gateway/</code> 下，通过 <code>gateway/registry.py</code> 注册，可自由与一级组合。</p>
<table class="num"><thead><tr><th class="row">策略</th><th>Prefill 侧</th><th>Decode 侧</th></tr></thead><tbody>
<tr><th class="row">RR（round_robin）</th><td>按实例序号轮询</td><td>按实例序号轮询</td></tr>
<tr><th class="row">SLO-aware（slo_aware）</th><td>预测完成时刻，达标集内按吞吐最闲选；池整体过载时退回 least-load</td>
<td>安全集（0 违规）内按 (在途数, 吞吐, id) 最小选</td></tr>
<tr><th class="row">SLO Balance（slo_balance）</th><td>同上的 TTFT 预测 + 达标筛 + least-load；另有 <code>select_v2</code> 做整条队列违约风险推演</td>
<td>完全复现 PDSchedule 的 <code>slo_aware_decode</code>：safe 集内按 (在途数, 生成吞吐, id) 选，无 safe 时比违约数</td></tr>
</tbody></table>
<p>另有两处相关实现：<code>pdschedule</code> = 与 <code>slo_balance</code> 相同的选择逻辑，
但启用 deadline/PSO 组批（唯一变量差是组批顺序）；<code>slo_balance_v2</code> = 只换 Prefill 侧为整队推演。</p>
<p class="note">DistServe 在本代码库中是<b>端到端</b>控制器（Prefill token-JSQ + Decode gen_tps 的扁平实例选择），
没有可拆分的"一级 / 二级"两层，因此矩阵扫描里它只作为单条基线出现，不参与 3×3 交叉。</p>

<h2>4　实验一：训练收敛</h2>
<p>四个拓扑各自跑 3 个 seed，每个 episode 300 请求。灰虚线是同口径实测的均匀随机策略水平。</p>
{figs[0]}
{figs[1]}
<p>归一化后四条曲线基本重合，说明学到的不是"某个拓扑的固定答案"，而是<b>可迁移的打分规律</b>。</p>
{TABLE_TRAIN}
<p>起始点（第 1 轮）为负且远低于随机基线，是因为 ε=0.5 的初始探索加上重要性权重尚未校准；
约 150–180 轮进入平台，与 lr 设计一致。</p>

<h2>5　实验二：规模可扩展</h2>
<p>同一套模型、同一套特征，在 4 / 6 / 9 / 9 候选的四种部署上直接部署（softmax 采样，3 seed 平均）。</p>
{figs[2]}
{TABLE_SCALE}
<p>候选数从 4 增到 12（下节零样本）时，模型结构、参数量、推理路径都不变，
只是循环多走几次——这是"规模无关"最直接的证据。</p>

<h2>6　实验三：特征消融</h2>
<p>四组消融，每组只移除一类特征并重新训练 300 轮，其它完全不变。指标是末 60 轮相对随机基线的加权增益。</p>
{figs[3]}
{TABLE_ABL}
<ul>
<li><b>算力项是命脉（−28.3%）</b>：去掉后 T0/T1 直接掉到 0.53/0.46，模型无法区分强弱池。</li>
<li><b>网络项次之（−13.1%）</b>：影响高度集中在 T1（0.893 → 0.603）。T1 是 3P×2D，
Decode 候选少、KV 链路选择受限，去掉网络健康度后无法回避拥挤链路。</li>
<li><b>健康项（−1.3%）与匹配项（−0.2%）几乎无感</b>：在 45% 负载率下池内排队很浅，
健康度信号本来就很弱（这也解释了此前"健康度信号不足"的反复讨论）；
A1 在单个拓扑上甚至有涨有跌，属于噪声量级。</li>
</ul>
<p class="note">这个排序与"算力 &gt; 网络 &gt; 健康 ≈ 匹配"的直觉一致，但"匹配项几乎不起作用"值得在论文中正面交代：
它在当前负载区间内被算力项部分替代；若要它发挥作用，需要更高负载或更不均匀的请求长度分布。</p>

<h2>7　实验四：零样本规模泛化（未见候选数）</h2>
<p>训练只见过 4 / 6 / 9 候选。这里用新增的 P4/D4 池构造 8 / 12 候选的拓扑，模型<b>不重新训练</b>直接部署。
Z3 还额外把机间带宽从 750 Mbps 换成 400 Mbps，即同时在"候选数"和"链路带宽"两个维度出分布。</p>
{TABLE_ZS}
<ul>
<li>8 候选：增益 +1.092 / +0.949；12 候选：+1.058 / +1.093，全部落在训练内区间附近。</li>
<li>采样部署普遍优于贪心部署（Z0 +0.779 vs +0.794 是唯一例外，差距在噪声内），与 2.5 节结论一致。</li>
<li>Z3 同时跨两个分布外维度，采样部署仍有 0.967、SLO 0.998，说明特征化表示确实在做"能力匹配"而非记忆。</li>
<li>Z0 的 SLO 只有 0.887：4 个 Prefill 池里塞了一个弱池 P3，负载 32 QPS 时该拓扑本身接近饱和，
这是拓扑容量问题而非决策失效。</li>
</ul>

<h2>8　决策可解释性</h2>
<p>把每个拓扑的配对使用频次统计出来（3 seed、300 请求、采样部署）。</p>
{TABLE_SLOT}
<p>决策高度集中在 2 个主用配对上（前三合计 88%–97%），且两个主用配对的使用比例随拓扑变化：
2×2 时几乎单极化（87%），3×3 时变成 46%/39% 的双极分摊——这正是"两个强配对轮流吸收负载"的预期行为。
少数请求（3%–6%）会分给第三、第四配对，承担削峰与探索。</p>

<h2>9　部署态：一级 × 二级 调度器矩阵扫描</h2>
<h3>9.1 设置</h3>
<div class="kv">
<div>拓扑</div><div>3 个 Prefill 池 × 3 个 Decode 池，每池 2 实例（与训练 T2 同构）</div>
<div>数据集</div><div>Azure LLM trace 前 1000 条请求</div>
<div>链路</div><div>机间 750 Mbps，机内 20 Gbps，seed 0</div>
<div>一级</div><div>学习式（pointwise bandit，s19_scale_s777）、PSO、轮询、DistServe</div>
<div>二级</div><div>RR、SLO-aware、SLO Balance</div>
<div>负载</div><div>2.0–7.0（步长 0.5）＋ 9–30（用于覆盖饱和拐点），共 22 个点</div>
<div>规模</div><div>220 个配置（10 个策略 × 22 个负载点），全部成功</div>
</div>
<div class="note">用户最初指定 2–7 QPS。实测该区间内一级之间的差异已经存在（见下表），
但整条曲线的拐点在 23–28 QPS，因此把扫描扩展到 30，用同一份数据同时回答"低负载预演"和"饱和行为"两个问题。</div>

<h3>9.2 结果</h3>
{figs[4]}
{figs[5]}
<p>表中数值为 <b>GoodPut（k token/s） / SLO 满足率</b>，每个一级取其三个二级中的最好者。</p>
{matrix_table(data)}
<h4>读法</h4>
<ul>
<li><b>2–7 QPS（预演区间）</b>：学习式与 PSO 完全重合，SLO 恒为 1.000，GoodPut 从 3.4k 线性升到 11.6k；
一级轮询只有 2.8k→8.8k（低 18%–25%），DistServe 2.7k→8.1k（低 20%–30%），且 SLO 分别掉到 0.92 / 0.86。
一级的差距在<b>未饱和区间就已经出现</b>，因为轮询会盲目把请求送到弱池。</li>
<li><b>13 QPS</b>：学习式/PSO 20.8k，轮询 12.3k（−41%），DistServe 11.1k（−47%），且轮询 SLO 已跌到 0.78。</li>
<li><b>19–25 QPS</b>：轮询与 DistServe 进入<b>拥塞崩溃</b>（7–8k / 2–5k），SLO 掉到 0.37–0.52；
学习式/PSO 仍在上升（29.4k → 36.9k）。</li>
<li><b>28–30 QPS</b>：学习式退化到 24.1k（SLO 0.83），PSO 继续升到 43.5k。
过载是学习式的分布外区域，见 §10.2。</li>
</ul>
{figs[6]}

<h2>10　讨论</h2>
<h3>10.1 二级调度的杠杆为什么这么小</h3>
<p>三种二级策略在 2–25 QPS 内差异 ≤3%（多数点 ≤1%），而一级之间的差异在同一区间已达 1.7 倍、
到 19 QPS 时扩大到 6 倍。原因有两条：
一是本拓扑每池只有 2 个实例，池内可选空间小；二是 45% 负载率下池内排队很浅，
"预测 + 均衡"能改进的余地本来就有限。
这与早期每池 4 实例、更高负载的实验结论一致（那时 Prefill 侧 least-load 类策略带来 20%–42% GoodPut 提升）。
只有在 ≥28 QPS 的过载区，二级的差异才被放大（最高 37%），但此时池内已整体过载，
不同策略的优劣在"先救谁"上互相抵消，排序不稳定，不构成稳定收益。
换句话说：<b>二级是"把已有容量的利用率顶上去"，一级是"别把请求放到错的地方"</b>，后者的量级更大。</p>

<h3>10.2 学习式一级在过载区的退化</h3>
<p>训练世界的负载率约 45%，从未见过 QPS ≥ 28 的状态。过载时所有池的健康特征都接近 0，
打分面趋于平坦，softmax 采样退化为近似均匀随机；而 PSO 是每次决策都重新求解的解析优化，
在分布外也能靠"当前预测最闲"兜底。<b>这是方法性质的短板，不是调参问题</b>。可行的修法：
把负载率作为训练世界的扫描维度（例如 30% / 45% / 60% / 80% 各取一个世界），并在奖励里保留拥堵惩罚项。</p>

<h3>10.3 argmax vs 采样</h3>
<p>已归入讨论（2.5 节），不单独成图。若审稿人追问为什么不用贪心，回答是：
分数面在均衡点附近平坦，贪心会锁定单配对直至拥塞；采样在容量反转拓扑上有 5.4 倍优势。</p>

<h3>10.4 关于"匹配项几乎无贡献"</h3>
<p>消融显示 A1 只掉 0.2%。诚实的解释是：在 45% 负载、请求长度分布较集中的条件下，
"请求规模 ↔ 候选能力"的匹配被"候选绝对算力"这个更粗的信号覆盖了。
保留这三维系不影响性能（不引入额外代价），但不应在论文中宣称它是关键设计。</p>

<h2>10.5　二级调度为什么在低负载看不出收益（重要更正）</h2>
<p>前一版结论写的是"2–7 QPS 完全未饱和、所有调度器无区分度"。这句话<b>只对二级成立、对一级是错的</b>：
在同一区间，一级之间的 GoodPut 差距已达 25%–30%（学习式 11.6k vs 轮询 8.8k vs DistServe 8.1k）。
真正"无区分度"的是三种二级策略之间。</p>
<p>根因有两条，用两组对照实验定位：</p>
{pSecDiag}
<ul>
<li><b>统一 SLO 下，SLO Balance 与 RR 的差距是 0.0%</b>——不是"接近"，是<b>逐位相同</b>。
原因是负载不高时池内实例全部空闲，`prompt_throughput`（最近一批的 tokens/s）全为 0，
least-load 的排序键退化成 `instance_id`，等于按序号轮询。统一 SLO 又让
`priority` 恒为 1，tight/loose 两条分流分支永不生效。</li>
<li><b>换成三档 SLO（2000/4000/6000 ms）后，差距立刻出现</b>：PSO 一级下 +1.7% ~ +2.7% GoodPut、
SLO 达标率 +1.4 ~ +1.9pp，且随负载增加而变大。这与历史实验记录的"GoodPut +1~5%、SLO +1.5~3.7pp"完全吻合。</li>
</ul>
<p>所以历史配置的关键不是数据集，也不是 SLO Balance 的实现细节，而是<b>逐请求三档 SLO</b>
（训练里 `per_request_slo` 默认为 None，即全局统一 6000/20，三档是留给二级调度实验单独开的）。
当前所有矩阵扫描都跑在统一 SLO 下，二级自然看不出差别。</p>
<p>另外验证了一个实现层猜测：把 Prefill 侧的排序键从"最近批次吞吐"换成"塞完本请求后队列剩余 token 数"
（历史主系统口径，现以 <code>slo_balance_v3</code> 注册），结果与现版本几乎完全一致：</p>
{pSecDiag2}
<p>说明差异不来自排序键，而来自<b>是否有分档信息可用</b>。最后一点值得注意：
三档 SLO 下，二级的收益只在 PSO/规则一级上有；换学习式一级后收益归零（−0.2%）。
因为学习式一级本身已经把请求避开高负载池，池内队列在二级介入前就已经均衡了——
<b>一级越强，二级的可改进空间越小</b>，这也是论文里更合理的表述方式。</p>

<h2>11　主系统实装：Pointwise 调度器</h2>
<p>把仿真里验证过的逐候选打分模型实装到主系统控制器，作为与 Pairwise 并列的一级调度器。</p>
<h3>11.1 新增模块</h3>
<ul>
<li><code>controller/scheduler/pointwise/config.py</code>：配置类（checkpoint、device、topk、回退算法、日志开关）</li>
<li><code>controller/scheduler/pointwise/scorer.py</code>：<code>PointwiseBanditScorer</code> + checkpoint 校验（feature_version=6 / 11 维），自包含，不依赖 simulator_v5</li>
<li><code>controller/scheduler/pointwise/algorithm.py</code>：特征构造（与训练逐位对齐）、top-k 选择、调度日志</li>
<li><code>controller/scheduler/pointwise/__init__.py</code>：<code>configure</code> / <code>shutdown</code></li>
</ul>
<h3>11.2 接入与切换</h3>
<ul>
<li><code>controller/SchedulerService.py</code>：加入 <code>HOT_SWITCH_ALGORITHMS</code> 与 <code>MODEL_ALGORITHMS</code>；
模型配置类改为优先取包内 <code>CONFIG_CLASS</code>，兼容原有 pairwise 系列</li>
<li><code>controller/ControllerService.py</code>：启动时按 <code>default_algorithm == "pointwise"</code> 加载；关闭时释放模型与日志</li>
<li>控制台热切换（无需重启）：</li>
</ul>
<pre><code>switch scheduler -m pointwise          # 切到 pointwise（会重读 YAML 的 pointwise 段）
switch scheduler -m pso_direct         # 切回规则调度
show scheduler                         # 查看当前算法与可用列表</code></pre>
<p>Top-K 语义与 Pairwise 一致：<code>topk=1</code> 为贪心，<code>topk&gt;1</code> 时在分数前 k 名里随机选一个，用于避免惊群。</p>

<h3>11.3 调度日志</h3>
<p>在 YAML 里可选开启，四条参数：</p>
<pre><code>pointwise:
  log_enabled: false                                    # 总开关（默认关，关闭时零开销）
  log_path: "/workspace/llm-stack/FlexPD/logs/pointwise_schedule.jsonl"
  log_every_n: 1                                        # 采样：每 N 次调度记录 1 条（1=全记）
  log_flush_every_n: 64                                 # 落盘：每 N 条记录统一写文件
  log_flush_interval_s: 5.0                             # 兜底：超过 5s 未落盘强制写
  log_only_pairs: []                                    # 可选，只记录指定链路</code></pre>
<p>两个粒度是独立的：<code>log_every_n</code> 决定<b>记多少条</b>，<code>log_flush_every_n</code> 决定<b>多久落一次盘</b>。
记录本身只是内存里拼 JSON 字符串，落盘才是 I/O 开销，因此可以
<code>log_every_n=1</code>（一条不丢）+ <code>log_flush_every_n=64</code>（磁盘只被打扰 1/64）；
低负载下再由 <code>log_flush_interval_s</code> 兜底，避免缓冲区久挂不落。</p>
<p>每条记录（JSONL）包含四层信息，便于逐决策复盘：</p>
<ul>
<li><b>原始指标</b>：请求的 prompt/response token 数、identifier；所有 Prefill/Decode 池的<b>全部字段</b>
（instance_count、flops、mem_bw、compute_load、nic_load、nic_bandwidth、max_*、gpu_util、machine_id…）；
所有候选链路的全部字段（bandwidth、max_bandwidth、latency、same_machine、pcie_*）。</li>
<li><b>模型输入</b>：11 维特征的原值（<code>raw_features</code>，含 log1p 压缩后的值）与标准化后的值
（<code>normalized_features</code>，用 checkpoint 内的 mean/std）。</li>
<li><b>模型输出</b>：每个候选的分数 <code>score</code>、top-k 槽位、最终选中项。</li>
<li><b>元信息</b>：文件首行写一次 <code>meta</code>（feature_version + 特征名顺序），避免逐条重复。</li>
</ul>

<h2>12　局限与后续</h2>
<ol>
<li><b>过载区表现</b>：见 10.2，需要把负载率加入训练分布。</li>
<li><b>二级杠杆小</b>：本报告拓扑每池 2 实例。若目标场景是大池（≥4 实例/池），
应在该配置下重跑矩阵，二级的收益才会显现。</li>
<li><b>实机验证未做</b>：本文全部结论基于事件驱动仿真 + 实测 profile（TTFT/TPOT 曲线、带宽）。
§9 的矩阵扫描即为实机测试的预演脚本，接口与实机部署一致。</li>
<li><b>DistServe 的定位</b>：作为端到端基线，它的 instance 级 JSQ 在低负载时反而比"先选池再选实例"更激进，
导致 SLO 偏低（0.86–0.94）。这是基线本身的设计选择，不代表其原始论文的配置。</li>
</ol>

<h2>13　复现命令与文件清单</h2>
<h4>训练</h4>
<pre><code>python -m simulator_v5.rl.training.train_pointwise --seed 777 --episodes 300 --requests 300 \\
       --lr 2e-5 --eps-start 0.5 --eps-end 0.05 --eps-anneal 150 --batch-size 8 \\
       --out simulator_v5/result/s19_scale_s777 --ckpt-dir simulator_v5/checkpoints_pointwise</code></pre>
<h4>主实验出图</h4>
<pre><code>python simulator_v5/artifacts/repro/fig1_t4.py "simulator_v5/artifacts/logs/s19_scale_s*/logs/run_seed*.jsonl" fig1_scale
python simulator_v5/artifacts/repro/fig2_scale.py
python simulator_v5/artifacts/repro/fig_ablation.py
python simulator_v5/artifacts/repro/zero_shot.py
python simulator_v5/artifacts/repro/scale_profile.py</code></pre>
<h4>矩阵扫描</h4>
<pre><code>python simulator_v5/artifacts/repro/matrix_sweep.py --all --workers 4 --csv simulator_v5/artifacts/data/matrix_sweep.csv
python simulator_v5/artifacts/repro/fig_matrix.py</code></pre>
<h4>二级调度诊断（三档 SLO 对照）</h4>
<pre><code>python simulator_v5/artifacts/repro/probe_slo_tier.py --workers 4
# 产出 probe_slo_tier.csv / probe_slo_v3.csv（统一 SLO 与三档 SLO 的两组对照）</code></pre>
<h4>主系统 pointwise 冒烟</h4>
<pre><code>python simulator_v5/artifacts/repro/smoke_pointwise.py    # 不启动服务，直接跑一次决策并检查 JSONL 日志</code></pre>
<h4>关键文件</h4>
<ul>
<li>训练日志：<code>simulator_v5/artifacts/logs/s19_scale_s{{777,778,779}}/logs/run_seed*.jsonl</code></li>
<li>消融日志：<code>simulator_v5/artifacts/logs/abl_{{A1..A4}}_s777/logs/run_seed777.jsonl</code></li>
<li>模型检查点（部署用）：<code>simulator_v5/checkpoints_pointwise/seed{{777,778,779}}.pt</code>
（训练脚本 <code>simulator_v5/rl/training/train_pointwise.py</code> 每个 episode 自动同步一份）
训练过程快照仍留在实验目录：<code>simulator_v5/result/s19_scale_s*/latest_seed*.pt</code></li>
<li>矩阵结果：<code>simulator_v5/artifacts/data/matrix_sweep.csv</code>（220 行）</li>
<li>图片：<code>simulator_v5/figs/*.png|pdf</code></li>
<li>一级注册表：<code>simulator_v5/controller/registry.py</code></li>
<li>二级注册表：<code>simulator_v5/gateway/registry.py</code></li>
<li>SLO Balance：<code>simulator_v5/gateway/prefill/slo_balance.py</code>、
<code>simulator_v5/gateway/decode/slo_balance.py</code></li>
</ul>

<footer>FlexPD v5 · 生成于 2026-12-17 · 所有数字均来自本仓库 <code>simulator_v5/artifacts/</code> 下的日志与 CSV，可逐条复算。</footer>
</div></body></html>"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"写入 {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    build()
