![img](doc/images/logo.png)

# 简介

**FlexPD** 是一种基于 **vLLM** 的 LLM Prefill/Decode 分离推理调度平台。系统实时感知 P/D Gateway Pool 与池内实例状态，通过分层调度动态选择 Prefill 和 Decode 资源。

# 架构

- 由用户请求发送模块构建标识发起推理任务，发送给用户侧网关。
- 用户侧网关根据标识信息向全局控制器发送咨询请求。
- 全局控制器收到咨询请求后解析标识信息并构造推理任务，通过调度策略选择合适的 Prefill 与 Decode 推理算力池，并返回咨询结果。
- 用户侧网关根据咨询结果向Prefill算力池网关转发请求，Prefill算力池网关向控制器查询该请求转发去哪个decode池。
- 算力池网关接收任务请求后通过调度策略选择池内的推理实例并转发请求。
- 实例代理接收请求并转发给vLLM实例，并实时感知实例状态。

项目当前版本使用Docker环境，点击 [这里](./doc/docker/vLLM-Docker环境安装笔记.md) 参考查看环境安装相关笔记：

- Ubuntu 22.04
- vLLM 0.23.1

# 快速开始

此项目在 vLLM PD分离方案的基础上进行推理池和推理实例的选择与动态配对，点击 [这里](./doc/PD分离案例.md) 查看PD分离基础案例。

### 1 启动环境

启动 vLLM 容器环境

```bash
# 新建容器
# 170
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/workspace_LLL/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest
# 169
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/workspace_HZH/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest
# 166
sudo docker run --gpus all --shm-size=16g -it --network host -v /media/jtdx/0a949969-edb0-4ad4-b279-640fb04082e25/llm-stack/workspace_HZH/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest
# 167
sudo docker run --gpus all --shm-size=16g -it --network host -v /home/Hard_disk/llm-stack/workspace_HZH/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest

# 启动容器
sudo docker start lll
# 打开容器
sudo docker exec -it lll /bin/bash
# 停止容器
sudo docker stop lll
# 删除容器
sudo docker rm lll
```

### 2 启动系统

各模块入口脚本在entrypoints里，通过`-c`指定配置文件

```bash
# 进入项目所在目录
cd /workspace/llm-stack/FlexPD
# 启动脚本 (脚本需777)
./test1p1d.sh
```

### 3 网页交互

系统启动后，可以通过访问控制器、网关的`/ui`路由查看网页

除此之外，还可以通过用户侧网页脚本发送请求，试验全流程

```bash
# 进入目录
cd /workspace/llm-stack/FlexPD/client
# 启动脚本，在脚本提供的网页中发送请求
python3 client.py
```

### 4 调度器切换与 Pairwise 模型版本

控制器启动后会自动拉起交互式命令行（`controller-cli>` 提示符），支持在不重启的情况下热切换调度器：

```bash
show scheduler                  # 查看当前调度器与已生效配置
switch scheduler pairwise       # 切换到新版 Pairwise（5+9 维特征）
switch scheduler pairwisev2     # 切换到老版 Pairwise（5+10 维特征）
switch scheduler pso_direct     # 切换到 PSO 规则调度
```

两个 Pairwise 版本的对应关系：

| 调度器 | 特征维度 | 训练入口 | 默认滑窗 |
|---|---|---|---|
| `pairwise` | state 5 + pair 9 | `simulator/` | 500 |
| `pairwisev2` | state 5 + pair 10 | `simulator_v2/` | 300 |

`config/run/controller.yaml` 中默认算法为 `pairwisev2`，配置示例：

```yaml
scheduler:
  default_algorithm: "pairwisev2"
  pairwisev2:
    checkpoint_path: "/workspace/llm-stack/FlexPD/simulator_v2/checkpoints_ddqn/scorer_ep240.pt"
    device: "cuda"
    request_rank_window: 300   # 必须与 simulator_v2 训练侧一致
    topk: 1
    fallback_algorithm: "pso_direct"
```

老版模型（`simulator_v2`）的训练与评估入口：

```bash
# 评估权重（BurstGPT + 本机 36000 Mbps 的旧口径）
python -m simulator_v2.compare_learned --limit 1000 --qps 50,60,70 \
  --policies learned_scorer,pso_slo,round_robin \
  --model-path simulator_v2/checkpoints_ddqn/scorer_ep240.pt

# 重新训练（参数在脚本顶部 CONFIG 中修改）
python -m simulator_v2.controller.train_pairwise --mode train
python -m simulator_v2.controller.train_ddqn
```

# Profile 性能模型与 SLO 感知调度

本版本在主系统中接入了机器级性能拟合（profile）与 SLO 感知的二级（实例级）调度，
并支持网关调度器的运行时热切换。以下说明数据目录、配置项与使用方式。

## 1. profile 数据目录

拟合产物位于项目根的 `profile/controller/`，按机器号分目录存放：

```
profile/
├── loader.py            # 运行时加载器（ProfileStore / TTFTProfile / TPOTProfile）
├── export_coeffs.py     # 把 pkl 回归系数导出为 coeffs.json（避免 sklearn 版本告警）
└── controller/
    ├── profile_166/
    │   ├── TTFT_predictor/artifacts/{prefill_ttft_regressor.pkl, coeffs.json}
    │   └── TPOT_predictor/artifacts/{decode_tpot_regressor.pkl, coeffs.json}
    ├── profile_167/   （与 166 硬件完全相同，系数已从 166 复制补齐）
    ├── profile_169/
    └── profile_170/
```

说明：

- 机器号默认由实例 IP 末段推断（如 `172.18.0.169` → `169`）；如需自定义映射，在配置 `profile.machine_map` 中指定。
- **166 与 167 是同构机器**：原始拟合数据中 166 仅有 TPOT、167 仅有 TTFT，已互相复制补齐，使四台机器都同时具备 TTFT 与 TPOT 预测能力（166/167 系数完全一致）。
- 运行时优先读取 `coeffs.json`（纯系数），缺失时回退加载 `.pkl`（sklearn 对象），可避免 sklearn 版本不一致的告警。
- 若某机器无 profile，预测返回 `None`，调度器自动退化为原有规则行为（不抛错）。

## 2. 配置项

控制器与网关 yaml 均提供 `profile` 段；网关额外提供 `slo` 段。下列 SLO 参数均可省略，代码默认值与示例一致：

```yaml
profile:
  enabled: true
  root: "profile/controller"      # 相对项目根，也可写绝对路径
  machine_map: {}                 # 可选: {"172.18.0.169": "169"}，不配则用 IP 末段推断机器号

slo:
  default_ttft_ms: 6000           # 请求未携带 TTFT SLO 时的默认值（毫秒）
  default_tpot_ms: 20             # 请求未携带 TPOT SLO 时的默认值（毫秒/步）
  default_output_tokens: 256      # Decode：请求未提供 max_tokens 时的预测输出长度

  # 以下仅 Prefill PSO 使用
  pso_particles: 30               # 粒子数
  pso_iterations: 20              # 迭代次数
  pso_w: 0.7                      # 惯性权重
  pso_c1: 1.4                     # 个体学习因子
  pso_c2: 1.4                     # 群体学习因子
  max_prefill_waiting_tokens: 4096 # 单批等待/组批 token 预算
  # pso_random_seed: 42           # 可选：固定主系统 planner 的局部随机种子
```

- `config/run/` 下的网关默认算法为 SLO 感知：Prefill 网关 `slo_aware_prefill`，Decode 网关 `slo_aware_decode`。
- `config/2p2d`、`3p3d`、`examples` 等网关默认仍为 `round_robin`，但同样携带 `profile`/`slo` 段，可在运行时热切换。
- Prefill 示例见 `config/examples/gatewayP.yaml`，Decode 示例见 `config/examples/gatewayD.yaml`；两侧只读取各自需要的参数。

## 3. 池级调度：pso_direct 接入 profile 预测

控制器的 `pso_direct` 算法在为请求选择 Prefill/Decode 池时，会用池所在机器的 profile 预测耗时：

- Prefill 池：`p_time = ttft.predict_ms(prompt_size) / 1000`；
- Decode 池：`d_time = gen_size * tpot.predict_step_ms(1, prompt_size) / 1000`。

当池的 `machine_id` 命中 profile 时用预测值，否则回退到原有的 `flops` / `mem_bw` 估算——即 **未启用 profile 时行为与之前完全一致**。本次 SLO-aware 复现只改网关实例级二级调度，不改变控制器一级池级调度及上下游 API。

## 4. 实例级二级调度算法

两侧网关各提供一组实例级（二级）调度算法，位于 `gateway/<side>/scheduler/`：

| 算法 | 所在网关 | 策略 |
|---|---|---|
| `round_robin` | prefill / decode | 轮询（默认兜底） |
| `jsq` | prefill | 按「在途预约 token + 排队请求数」选最短队列，并列轮询打散 |
| `slo_aware_prefill` | prefill | 对完整 pending 队列运行 TTFT PSO，完成实例分配、排序和 4096 token 组批，再由统一 dispatcher 按计划派发 |
| `slo_aware_decode` | decode | 对每个实例评估 `active + new` 候选批的全部请求，按 TPOT 违规情况和负载选择实例 |
| `lowest_generation_throughput` | decode | 选 gen_tps 最低（最空闲）的实例，也是 Decode 无法预测时的兜底 |

### 4.1 Prefill：PSO 规划与 FULL_OR_IDLE_WAIT 派发

`slo_aware_prefill` 不再是“逐请求算一个 SLO 余量后选实例”，而是尽量复现 PDSchedule 的完整规划流程：

1. **实例分配**：以上一轮计划保持 sticky 分配；新请求按「真实 inflight token + 虚拟 pending token、实例可用时间、实例 ID」分配，避免反复规划时无故漂移。
2. **SLO 建模**：每个请求计算 `deadline = arrival_time + SLO_TTFT`，单独预测 `solo_time`，再计算 `slack = deadline - now - solo_time`。
3. **PSO 搜索**：默认 30 粒子、20 迭代，`w=0.7`、`c1=c2=1.4`；加入历史计划、least-slack、SJF、FCFS 启发式粒子。目标函数为 `-goodput + 0.001*lateness + 0.000001*latency`，其中 goodput 按 deadline 前完成的 prompt token 数统计。
4. **物理组批**：每批最多 4096 token；第一批可用预算先扣除当前 inflight token。规划结果包含 `batch_order`、`schedule_id`、`planned_start/finish`、`planned_duration`、`batch_tokens`、`batch_is_full`、`planned_step_order` 和 `plan_position` 等字段。
5. **统一派发**：非 SLO 算法使用 `IMMEDIATE` 逐请求选择；SLO-aware 使用 `FULL_OR_IDLE_WAIT`，只检查队首 `batch_order=1` 的计划。各实例独立判断 `ready and (满批 or 实例空闲 or inflight_tokens<4096)`，因此一个实例可派发时不会被另一个实例阻塞。
6. **规划与预约分离**：PSO 只读写快照，不提前登记负载；真实派发时才写入 `prefill_inflight`，Prefill 响应处理结束后释放并唤醒后续组批。

边界处理包括：首批剩余预算为零时后续批不会丢失；单个请求超过 4096 token 时仍独立成批；若 inflight 已占满预算而首个新批自身已满，则提升为队首批，保留“满批可在忙时派发”语义并避免队首死锁。

PSO 在线程中执行，避免阻塞 FastAPI 事件循环。计划提交前会同时复核调度器 generation 和存活实例集合；热切换或实例集合变化后，过期计划直接废弃并重算。

### 4.2 Decode：active + new 候选批评估

`slo_aware_decode` 对每台实例执行以下过程：

1. 从 `decode_active` 逐请求账本读取当前 active 请求，与待接入请求组成候选批，所有请求共享 `B=len(active)+1`。
2. 新旧请求都按 `context_len=prompt_tokens+max_tokens` 预测 TPOT；任一请求无法预测，则该实例本轮不参与选择。
3. **存在 safe 候选**（违规数为零）：先按 `(active_count, 原始 gen_tps, instance_ip)` 选择负载更低者，只有负载完全相同才以更大的 `min_margin` 破并列。
4. **全部 unsafe**：依次选择违规数更少、`min_margin` 更大、负载更低的实例。
5. **所有实例均无法预测**：回退 `lowest_generation_throughput`，不阻断请求。

这里使用账本中的真实 active 集合，而不是用心跳中的 `running_reqs` 反推候选批；`gen_tps` 仅在负载排序时使用，并保留 0 与 1 的区别。由于所有 Decode 算法都统一登记账本，运行中从其他算法切换到 SLO-aware 后，之前进入的请求也会出现在候选批中。

### 4.3 统一逐请求账本与生命周期

Prefill/Decode Store 共用线程安全的 `ReservationLedger`，记录 handle、实例、类型、请求号和调度元数据：

- `prefill_inflight`：仅在真实派发后按 prompt token 数登记，Prefill 响应结束、失败或取消时通过 lease 幂等释放；
- `decode_active`：选择与登记在同一调度临界区完成，覆盖整个 Decode 流；正常结束、异常、HTTP 错误和客户端断流均释放；
- Decode 每收到一个流式 chunk 就 touch 账本。240 秒 TTL 按**最近活动时间**清理空闲遗留记录，不会把持续输出的长请求仅因总寿命过长而误删；
- 实例删除时清理该实例的全部账本记录；快照采用深拷贝，planner 不能意外修改账本内部状态；
- Prefill 对“已登记但 submit 尚未取得 lease 就取消”的窗口做了回滚；pending 期间所有实例下线会显式失败等待者，避免 Future 永久悬挂。

## 5. 网关调度器热切换

两侧网关均暴露以下接口，无需重启即可切换实例级调度器：

```bash
# 查看当前调度器、generation 与可用列表
curl http://<gateway_host>:<port>/scheduler/status

# 热切换（失败时保留原调度器，不中断服务）
curl -X POST http://<gateway_host>:<port>/scheduler/switch \
     -H 'Content-Type: application/json' \
     -d '{"algorithm": "slo_aware_prefill"}'   # 或 {"name": "jsq"}
```

返回示例：`{"previous": "round_robin", "current": "slo_aware_prefill", "generation": 1}`。只有切换成功才递增 generation；失败时保留原算法、pending 队列和旧计划。Prefill 成功切换后会清空尚未派发的旧计划并重新规划，已经派发的请求仍按各自 lease 正常完成。

## 6. 主系统与 PDSchedule 的剩余差异

已对齐的核心规则包括：Prefill 的 PSO 默认参数、目标函数、历史/启发式粒子、sticky 分配、4096 组批和队首派发；Decode 的 `active+new` 全候选评估、safe/unsafe 排序及最低生成吞吐兜底。以下是仍然存在的实际差异，不能把“规则复现”理解为“逐毫秒性能或每次随机计划完全一致”。

| 维度 | 当前主系统 | PDSchedule 参考实现 |
|---|---|---|
| 请求与 token 输入 | 使用现有 `PrefillTask`/`DecodeTask`，优先读取 identifier/payload；缺失时进行 token 粗估，并以 `default_output_tokens` 等默认值补齐 | 直接读取 `BaseRequest.Prompt.token_length/max_tokens` 和 `Service` 中的 SLO 字段；输入缺失时的数值可能与主系统不同 |
| Prefill TTFT 预测 | 按实例 IP 使用本地多机 `ProfileStore`，异常或缺失时回退 `0.0002*total_tokens` 秒 | 先尝试进程内 predictor，再请求 `http://localhost:9000/predict`，最后使用相同线性兜底；主系统未引入该 HTTP 服务依赖 |
| Prefill 运行时结构 | FastAPI 生命周期内的单 `PrefillDispatcher`，统一 pending/lease；PSO 放入线程，提交前检查 generation 和实例集合 | `RequestBatcher` 协调 `SchedulingEngine`、`DispatchEngine`、`MonitoringEngine`，通过多组事件和状态表协作 |
| 状态与异常清理 | Prefill/Decode 共用 handle 级账本，提供深拷贝快照、idle TTL、chunk touch、实例清理和取消竞态回滚 | Prefill 使用 pending/inflight/sent_time/meta 等多张表，Decode active 另存于 Store 的字典；没有主系统这套统一 TTL/handle 生命周期 |
| 调度触发方式 | 新请求、完成、实例变化和手动切换唤醒 dispatcher | 额外支持 `ARRIVAL`、`BATCH_SIZE`、`TIMEOUT` 触发配置；主系统未照搬这些触发模式 |
| 自动调策略与抢占 | 支持手动热切换和过期计划拒绝；未实现按 SLO 违规率自动切回/切出，也未实现 heavy request preemption | `MonitoringEngine` 可根据违规率自适应切换，`preempt_heavy_requests` 可取消并重新排队部分大请求 |
| P/D 连接与同步分支 | 保留主系统现有 P/D 转发和 KV 协议，未改变上下游接口 | 另有 `ConnectorManager`、NIXL/LMCache 适配层以及 gatewayP/gatewayD 的 `USE_SYN` 分支；这些不属于本次二级调度复现范围 |
| 并发与随机序列 | planner 使用局部 `random.Random`，可选固定种子；同步本地 profile 与线程化执行 | 使用参考实现的异步预测调用和全局随机序列；即使输入相同，也不保证粒子轨迹、并列选择和实际完成时刻与主系统一致 |

## 7. 验证范围

在 Windows 工作区使用项目 Python 环境运行全部可发现单元测试：

```powershell
& "D:/FILES/Python/venv/RL/Scripts/python.exe" -m unittest discover -s test -p "test*.py" -v
```

当前结果为 **55 项全部通过**，覆盖 PSO 目标/边界、种子复现、组批派发、热切换、Decode 候选批、账本 TTL、取消和实例下线，以及本任务新增的控制器网关 CLI 解析/切换逻辑与 DistServe 调度状态机。此次未执行真实 GPU 集群的 `test1p1d.sh`/`test2p2d.sh`，也未做性能基准对照，因此上述结果只证明代码级规则与生命周期回归通过，不代表实机性能等价。

## 8. 通过控制器 CLI 切换二级网关调度策略

控制器在交互命令行中新增网关级指令，把二级调度策略下发给一个或所有同类型网关。控制器按已注册池的 `ip:port` 逐个调用 `POST http://<pool_ip>:<pool_port>/scheduler/switch`，单个网关失败不影响其他网关，并以表格回显每个网关的结果：

```bash
# 查看某类（或全部）网关的当前调度器
show gateway -t prefill
show gateway decode
show gateway

# 把所有 prefill 网关切到 jsq
switch gateway -t prefill -a jsq
# 位置参数形式
switch gateway decode slo_aware_decode
# 只切换指定 pool_id 的单个网关
switch gateway -t prefill -a round_robin -p 3

# 一次性同时切换 prefill + decode（组合策略）
switch gateway -t both -a slo_balance     # prefill=slo_balance, decode=slo_aware_decode
switch gateway -b slo_balance             # 同上简写
switch gateway -b slo_aware               # prefill=slo_aware_prefill, decode=slo_aware_decode
switch gateway -b round_robin             # 两侧都切 round_robin
```

组合策略表维护在 `common/scheduling/bundles.py`。CLI 还提供 `help`/`?`、`history`、`clear`/`cls`，并在可用时启用 ↑/↓ 历史、Tab 补全（GNU readline 或 pyreadline3，Windows 无依赖时使用内置控制台编辑）。

网关侧接口（`GET/POST /scheduler/*`）本身不变，仍可直接用 curl 调用；CLI 只是由控制器集中转发。对应实现见 `common/cmd.py`（解析与表格）、`controller/ControllerService.py`（`cli_switch_gateway` / `cli_gateway_status`）和 `entrypoints/Controller.py`（回调注入）。

## 9. 独立 DistServe 统一调度脚本（distserve.py）

根目录的 `distserve.py` 是一个不依赖控制器/网关两级体系的独立入口：统一管理所有 prefill 与 decode 实例，收到用户请求后直接分发到具体实例并把结果返回。

- **Prefill 调度**：JSQ，只按实例在途 prompt token 数选最小队列（不看基准值/能力值），并列轮询打散。
- **Decode 调度**：选 generation throughput（gen_tps）最低的实例；gen_tps 由脚本自己轮询每个 decode 实例的 `/metrics` 计算滑动窗口值，冷启动无数据时退化为按在途请求数最少选择。
- **转发细节**：prefill 请求强制 `max_tokens=1`、`stream=False` 并带 `kv_transfer_params` 骨架，从 prefill 响应取回真实 KV 句柄后透传给选中的 decode 实例流式返回；复用 `common/utils/forward.py` 保持与主系统一致的流式/错误处理。
- **存活与账本**：`/metrics` 采集成功刷新存活，超 `HEALTH_TIMEOUT` 未采集则剔除；prefill token 权重和 decode active 计数在请求结束/异常/断流时释放，不泄漏。

实例地址在脚本顶部“全局配置区”的 `PREFILL_INSTANCES` / `DECODE_INSTANCES` 中配置，需与 `config/run/instance*.yaml` 的 `vllm_ip` / `vllm_port` 一致。运行：

```bash
python distserve.py                       # 默认 0.0.0.0:8088
python distserve.py --host 0.0.0.0 --port 8088
curl http://127.0.0.1:8088/status         # 查看各实例的 token 队列 / gen_tps / 存活
```

提供 `/v1/chat/completions`、`/v1/completions`、`/status`、`/health`。此脚本面向真实 vLLM 实例；单元测试只覆盖调度状态机与转发辅助函数，未做真实 GPU 端到端验证。

# 常见问题

```bash
# 使用脚本 多窗口同时启动 时遇到这个问题
# Error constructing proxy for org.gnome.Terminal:/org/gnome/Terminal/Factory0: Failed to execute child process “dbus-launch” (No such file or directory)
sudo apt install dbus-x11
```

