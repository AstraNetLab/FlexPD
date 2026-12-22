AWR 调度器使用说明
================================================================================

目录结构
--------

controller/scheduler/awr/
  __init__.py           模块入口
  state.py              全局状态
  config.py             配置类（含详细注释）
  features.py           特征提取 + 奖励计算
  model.py              Actor + Critic 网络
  collectors.py         多策略采集器
  data_buffer.py        采集数据缓冲区
  algorithm.py          调度算法主入口
  awr_trainer.py        离线训练器
  offline_train.py      离线训练入口脚本
  mock_data_gen.py      模拟数据生成脚本
  plot_curves.py        训练曲线绘制
  readme.txt            本文件


整体流程
--------

  阶段 1：采集数据  ->  阶段 2：离线训练  ->  阶段 3：加载模型  ->  阶段 4：推理部署
  (collect)            (offline)             (checkpoint)          (inference)


================================================================================
阶段 1：采集数据
================================================================================

1.1 修改配置

编辑控制器配置（如 config/3p3d/controller.yaml），设置：

    scheduler:
      default_algorithm: "awr"
      awr:
        mode: "collect"
        collect_max_samples: 100000
        collect_data_path: "data/awr/collected.pkl"

1.2 启动控制器

按实际部署脚本启动（容器内通常是在 entrypoints 目录下）：

    python3 Controller.py -c ../config/3p3d/controller.yaml

日志里应该看到：

    [AWR] Configured: mode=collect, device=cpu, ...
    [AWR] Collect mode: 5 collectors, max_samples=100000, ...

1.3 启动客户端

客户端需要启用 reward feedback（ENABLE_REWARD_FEEDBACK: True）。

客户端正常发请求，控制器自动轮转采集器采样并记录数据。

1.4 采集完成后

数据按分片保存：每凑满 collect_max_samples 条就写一个分片并清空内存，
然后【继续】采集下一批，不会停止。文件命名（与 collect_data_path 同目录）：

    data/awr/collected_0000.pkl   第 1 批（100000 条）
    data/awr/collected_0001.pkl   第 2 批（100000 条）
    ...

日志里看到：

    [AWR] Saved batch 0: 100000 samples to data/awr/collected_0000.pkl

如果还没到一整批就想停止，直接关控制器，shutdown 时会把不足一批的部分
存成最后一个分片（不会与已有满批重复）。

注意：collect_data_path 里的 collected.pkl 这个基础文件本身不会生成，
它只是分片文件名的前缀；离线训练时填这个基础路径会自动合并所有分片。


================================================================================
阶段 2：离线训练
================================================================================

2.1 修改训练参数（全局变量，不用命令行）

打开 offline_train.py，文件顶部「配置区」用全局变量定义了全部参数，
改完直接运行即可，不需要在命令行传任何参数。

主要变量：

    DATA_PATH             训练数据路径（见下方三种写法）
    OUTPUT_PATH           模型保存路径，默认 checkpoints/awr/model.pt
    LOG_DIR               日志/曲线目录，默认 logs/awr
    DEVICE                训练设备，默认 "cpu"（有 GPU 可改 "cuda"）
    BETA                  AWR 温度参数，默认 0.5
    W_CLIP                权重裁剪上限，默认 20.0（下限为 1/20）
    V_EPOCHS              V(s) 训练轮数，默认 20
    PI_EPOCHS             Actor 训练轮数，默认 50
    BATCH_SIZE            mini-batch 大小，默认 64
    LEARNING_RATE         Actor 学习率，默认 1e-4
    CRITIC_LEARNING_RATE  Critic 学习率，默认 1e-3

DATA_PATH 三种写法：
    1) "data/awr/collected.pkl"   基础路径，自动合并 collected_0000.pkl、
                                  collected_0001.pkl ...（真实数据推荐）
    2) "data/awr"                 目录，加载其中所有 *.pkl
    3) "data/awr/collected_0000.pkl"  具体文件，只训这一个分片

2.2 运行训练脚本

    cd <项目根目录>
    python -m controller.scheduler.awr.offline_train        # Linux
    py -3.12 -m controller.scheduler.awr.offline_train      # Windows 本机

注意必须在项目根目录用 -m 包方式运行，不要 cd 进 awr 目录直接跑文件。

2.3 训练输出

启动时会先打印本次使用的全部全局变量取值，随后日志示例：

    Loading shard: data/awr/collected_0000.pkl
    Loaded 2 shards, 200000 records in total
    Valid records: 199852
    Reward stats: mean=0.6543 std=0.3120 min=0.0 max=1.0
    Collector breakdown: {'random_round_robin': 49963, ...}
    Batch breakdown: {0: 100000, 1: 99852}
    Dataset: N=199852
    Stage 1: train V(s) for 20 epochs
    V epoch 2: loss=0.082345
    ...
    Stage 2: AWR policy for 50 epochs, beta=0.5, w_clip=20.0
    PI epoch 5: loss=1.823456 w_mean=1.001 w_max=6.234 w_min=0.161
    ...
    Training done, model saved to checkpoints/awr/model.pt

2.4 查看训练曲线

训练完成后，LOG_DIR（默认 logs/awr/）目录下生成：

    v_loss.png         V(s) 的 MSE loss
    pi_loss.png        AWR 策略 loss
    weight_stats.png   权重分布（mean/max/min）

（需要 matplotlib；没装时训练照常完成，只是出图这步打印一条 warning）

训练成功的参考标志：

  - v_loss 整体下降并趋稳（V(s) 只解释状态层面的平均回报，
    不必强求降到某个固定值，因为动作选择带来的 reward 方差是不可约噪声）
  - pi_loss 整体下降
  - weight_max 不要长期顶在裁剪上限 20
  - weight_min 不要长期贴在裁剪下限 1/20


================================================================================
阶段 3：加载模型
================================================================================

3.1 修改配置

编辑控制器配置（如 config/3p3d/controller.yaml）：

    scheduler:
      default_algorithm: "awr"
      awr:
        mode: "inference"
        checkpoint_path: "checkpoints/awr/model.pt"

注意路径是相对于控制器运行时工作目录的。离线训练在【项目根目录】运行，
模型默认保存在 项目根/checkpoints/awr/；而控制器在 entrypoints/ 目录启动，
若不调整，控制器会去找 entrypoints/checkpoints/awr/。两者保持一致即可，
最稳妥的做法是这里直接填绝对路径。

3.2 启动控制器

    python3 Controller.py -c ../config/3p3d/controller.yaml

日志里应该看到：

    [AWR] Inference mode: loaded from checkpoints/awr/model.pt

3.3 停止 reward feedback

推理阶段不需要客户端反馈了，把客户端的 ENABLE_REWARD_FEEDBACK 设为 False。


================================================================================
阶段 4：推理部署
================================================================================

客户端正常发请求，控制器做 argmax 推理，选择最优的 (prefill, decode) 对。

跑你的 benchmark 脚本，对比 AWR 和 baseline（random / 启发式）的 SLO 和 goodput。


================================================================================
验证流程（无真实数据时）
================================================================================

如果暂时没有真实采集数据，可以用模拟数据先验证训练和推理流程。

用模拟数据快速验证（两个脚本都只认文件顶部的全局变量，不接收命令行参数）：

    # 1. 生成模拟数据
    #    先打开 mock_data_gen.py，在顶部配置区设置：
    #       TOTAL_SAMPLES = 5000
    #       BATCH_SIZE    = 5000
    #       OUTPUT_DIR    = "data/awr"
    #       OUTPUT_BASENAME = "mock"
    #    然后在项目根目录运行：
    python -m controller.scheduler.awr.mock_data_gen
    #    产出 data/awr/mock_0000.pkl

    # 2. 离线训练
    #    打开 offline_train.py，把顶部配置区改为：
    #       DATA_PATH   = "data/awr/mock.pkl"   (自动合并 mock_*.pkl)
    #       OUTPUT_PATH = "checkpoints/awr/mock_model.pt"
    #       V_EPOCHS    = 10
    #       PI_EPOCHS   = 30
    #    然后运行：
    python -m controller.scheduler.awr.offline_train

    # 3. 检查曲线
    #    Windows: dir logs\awr\*.png
    #    Linux:   ls logs/awr/*.png

如果训练流程跑通，且曲线符合预期，说明代码正确。
注意 mock 数据的 reward 来自人工假设的 TTFT/TPOT 公式，只能验证工程流程，
不能代表真实调度效果。


================================================================================
常见问题
================================================================================

Q1: 采集数据时进度很慢

检查采集器的启用情况。如果 random_round_robin 也在跑，可能大量数据
是随机的低质量数据。可以：

  - 调整 collectors 的 repeat 参数，让高质量采集器多跑一些
  - 或减小 collect_max_samples

Q2: 训练 loss 不下降

  - 检查 V(s) 是否训练充分：v_loss 是否整体下降并趋稳
  - 检查 beta 是否太小：把 offline_train.py 顶部 BETA 增大到 1.0 试试
  - 检查学习率：把 LEARNING_RATE 加大到 3e-4

Q3: 训练完效果不如启发式

  - 增加训练数据量（更多样化的数据）
  - 检查采集器配置：确保 heuristic 采集器启用，且 repeat 设置为 2 或 3
  - 检查 beta：太大会退化为行为克隆

Q4: 推理时效果不稳定

  - 检查 checkpoint_path 是否指向最新的模型
  - 检查 device 是否和训练时一致
  - 检查 features.py 是否和训练时一致（如果修改过要重新训练）


================================================================================
文件改动速查
================================================================================

  修改目标                    修改文件
  -------------------------------------------------------------------------
  调整采集器                  controller.yaml 的 collectors 段
  调整奖励参数                controller.yaml 的奖励段
  调整网络结构                controller.yaml 的网络结构段 + features.py
  新增采集器                  collectors.py 的 COLLECTOR_REGISTRY
  调整训练超参数/路径         offline_train.py 顶部配置区（全局变量）
  修改训练逻辑                awr_trainer.py
  修改模拟数据分布/数量       mock_data_gen.py 顶部的全局参数