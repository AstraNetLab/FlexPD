#!/bin/bash

# ================= 3P3D 分布式部署 - 167 机器（3090）=================
# 运行服务：Decode 池 1（D1）
#   - D1 vLLM     (GPU 0, port 9002, NIXL port 5558, kv_consumer)
#   - D1 Gateway  (port 8002)
#   - D1 Instance (port 7002)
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

NIXL_HOST="172.18.0.167"
NET_DEVICE="${NET_DEVICE:-eno5}"
# =======================================

launch_tab() {
    TITLE=$1
    CMD=$2
    echo "正在打开标签页: $TITLE ..."
    gnome-terminal --tab --title="$TITLE" -- bash -c "$CMD; exec bash"
}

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

echo ">>> 正在启动 167 机器服务 (D1: Decode 池 1)..."

# ---------- 1. D1 vLLM (GPU 0, kv_consumer, port 9002) ----------
launch_tab "167.D1-vLLM (GPU0)" "
    cd $FLEXPD_DIR
    export CUDA_VISIBLE_DEVICES=0
    export PYTHONHASHSEED=0
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export UCX_TLS=tcp,cuda_copy
    export UCX_NET_DEVICES=$NET_DEVICE
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
    export VLLM_NIXL_SIDE_CHANNEL_PORT=5558
    python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9002 \
        --kv-transfer-config '{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_consumer\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"backends\":[\"UCX\"],\"kv_lease_duration\":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
"
sleep 0.5

# ---------- 2. D1 Gateway (port 8002) ----------
launch_tab "167.D1-Gateway (8002)" "
    wait_for_loading 20 'D1 Gateway'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 DecodeGateway.py -c ../config/3p3d/gatewayD1.yaml
"
sleep 0.5

# ---------- 3. D1 Instance (port 7002) ----------
launch_tab "167.D1-Instance (7002)" "
    wait_for_loading 50 'D1 Instance'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 Instance.py -c ../config/3p3d/instanceD1.yaml
"

echo ">>> 167 机器 3 个服务窗口已打开（D1: Decode 池 1, 3090, region=1）。"
echo ">>> D1: flops=80, mem_bw=400, region=1"
