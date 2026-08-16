#!/bin/bash

# ================= 3P3D 分布式部署 - 166 机器（3090）=================
# 运行服务：Prefill 池 1（P1）
#   - P1 vLLM     (GPU 0, port 9001, NIXL port 5557, kv_producer)
#   - P1 Gateway  (port 8001)
#   - P1 Instance (port 7001)
#
# 拓扑：
#   166(3090,region1) ── P1: Prefill 池
#   167(3090,region1) ── D1: Decode  池
#   169(5090,region2) ── P2+D2
#   170(5090,region2) ── P3+D3 + Controller + UserGateway + Client
# =====================================================================

# ================= 配置 =================
FLEXPD_DIR="/workspace/llm-stack/FlexPD"
MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_NAME="DeepSeek-R1-Distill-Qwen-7B"
LOG_LEVEL="${LOG_LEVEL:-INFO}"

# 本机 IP（NIXL side channel 用，其他机器的 vLLM 通过此 IP 发现本实例）
NIXL_HOST="172.18.0.166"
# 网络接口名（UCX 通信用，用 `ip addr` 查看本机 172.18.0.x 对应的网卡名）
NET_DEVICE="${NET_DEVICE:-eno5}"
# =======================================

# 打开一个 gnome-terminal 标签页运行命令
launch_tab() {
    TITLE=$1
    CMD=$2
    echo "正在打开标签页: $TITLE ..."
    gnome-terminal --tab --title="$TITLE" -- bash -c "$CMD; exec bash"
}

# 倒计时函数
wait_for_loading() {
    SECONDS=$1
    NAME=$2
    echo -e "\033[33m>>> [$NAME] 等待 $SECONDS 秒后启动...\033[0m"
    for ((i=SECONDS; i>0; i--)); do
        echo -ne "倒计时: $i 秒   \r"
        sleep 1
    done
    echo -e "\n>>> [$NAME] 开始启动！"
}

echo ">>> 正在启动 166 机器服务 (P1: Prefill 池 1)..."

# ---------- 1. P1 vLLM (GPU 0, kv_producer, port 9001) ----------
launch_tab "166.P1-vLLM (GPU0)" "
    cd $FLEXPD_DIR
    export CUDA_VISIBLE_DEVICES=0
    export PYTHONHASHSEED=0
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export UCX_TLS=tcp,cuda_copy
    export UCX_NET_DEVICES=$NET_DEVICE
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
    export VLLM_NIXL_SIDE_CHANNEL_PORT=5557
    python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9001 \
        --kv-transfer-config '{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"backends\":[\"UCX\"],\"kv_lease_duration\":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching \
        --attention-backend TRITON_ATTN
"
sleep 0.5

# ---------- 2. P1 Gateway (port 8001, 等待 vLLM 加载) ----------
launch_tab "166.P1-Gateway (8001)" "
    wait_for_loading 20 'P1 Gateway'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 PrefillGateway.py -c ../config/3p3d/gatewayP1.yaml
"
sleep 0.5

# ---------- 3. P1 Instance (port 7001, 等待 vLLM 加载完成) ----------
launch_tab "166.P1-Instance (7001)" "
    wait_for_loading 50 'P1 Instance'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 Instance.py -c ../config/3p3d/instanceP1.yaml
"

echo ">>> 166 机器 3 个服务窗口已打开（P1: Prefill 池 1, 3090, region=1）。"
echo ">>> P1: flops=80, mem_bw=400, region=1"
