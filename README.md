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
sudo docker run --gpus all --shm-size=16g -it --network host -v /media/jtdx/0a949969-edb0-4ad4-b279-640fb04082e24/llm-stack/workspace_HZH/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest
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

# 常见问题

```bash
# 使用脚本 多窗口同时启动 时遇到这个问题
# Error constructing proxy for org.gnome.Terminal:/org/gnome/Terminal/Factory0: Failed to execute child process “dbus-launch” (No such file or directory)
sudo apt install dbus-x11
```

