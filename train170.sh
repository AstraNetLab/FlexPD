#!/bin/bash

# ================= 3P3D 分布式部署 - 170 机器（5090）=================
# 运行服务：Prefill 池 3（P3）+ Decode 池 3（D3）+ Controller + UserGateway
#   - P3 vLLM        (GPU 0, port 9021, NIXL port 5561, kv_producer)
#   - D3 vLLM        (GPU 1, port 9022, NIXL port 5562, kv_consumer)
#   - Controller     (port 50052)
#   - UserGateway    (port 8080)
#   - P3 Gateway     (port 8021)
#   - D3 Gateway     (port 8022)
#   - P3 Instance    (port 7021)
#   - D3 Instance    (port 7022)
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

NIXL_HOST="172.18.0.170"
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

echo ">>> 正在启动 170 机器服务 (Controller + UserGateway + P3 + D3)..."

# ---------- 1. Controller (port 50052, 等待 vLLM 开始加载) ----------
launch_tab "170.Controller (50052)" "
    wait_for_loading 10 'Controller'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 Controller.py -c ../config/3p3d/controller.yaml
"
sleep 0.5

# ---------- 2. UserGateway (port 8080) ----------
launch_tab "170.UserGateway (8080)" "
    wait_for_loading 15 'UserGateway'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 UserGateway.py -c ../config/3p3d/gatewayU.yaml
"
sleep 0.5

# ---------- 3. P3 vLLM (GPU 0, kv_producer, port 9021) ----------
launch_tab "170.P3-vLLM (GPU0)" "
    cd $FLEXPD_DIR
    export CUDA_VISIBLE_DEVICES=0
    export PYTHONHASHSEED=0
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export UCX_TLS=tcp,cuda_copy
    export UCX_NET_DEVICES=$NET_DEVICE
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
    export VLLM_NIXL_SIDE_CHANNEL_PORT=5561
    python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9021 \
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

# ---------- 4. D3 vLLM (GPU 1, kv_consumer, port 9022) ----------
launch_tab "170.D3-vLLM (GPU1)" "
    cd $FLEXPD_DIR
    export CUDA_VISIBLE_DEVICES=1
    export PYTHONHASHSEED=0
    export VLLM_USE_FLASHINFER_SAMPLER=0
    export UCX_TLS=tcp,cuda_copy
    export UCX_NET_DEVICES=$NET_DEVICE
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
    export VLLM_NIXL_SIDE_CHANNEL_PORT=5562
    python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9022 \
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

# ---------- 5. P3 Gateway (port 8021) ----------
launch_tab "170.P3-Gateway (8021)" "
    wait_for_loading 20 'P3 Gateway'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 PrefillGateway.py -c ../config/3p3d/gatewayP3.yaml
"
sleep 0.5

# ---------- 6. D3 Gateway (port 8022) ----------
launch_tab "170.D3-Gateway (8022)" "
    wait_for_loading 20 'D3 Gateway'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 DecodeGateway.py -c ../config/3p3d/gatewayD3.yaml
"
sleep 0.5

# ---------- 7. P3 Instance (port 7021) ----------
launch_tab "170.P3-Instance (7021)" "
    wait_for_loading 50 'P3 Instance'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 Instance.py -c ../config/3p3d/instanceP3.yaml
"
sleep 0.5

# ---------- 8. D3 Instance (port 7022) ----------
launch_tab "170.D3-Instance (7022)" "
    wait_for_loading 50 'D3 Instance'
    cd $FLEXPD_DIR/entrypoints
    export LOG_LEVEL
    python3 Instance.py -c ../config/3p3d/instanceD3.yaml
"

echo ""
echo ">>> 170 机器 8 个服务窗口已打开（Controller + UserGateway + P3 + D3, 5090, region=2）。"
echo ">>> P3: flops=160, mem_bw=800, region=2"
echo ">>> D3: flops=160, mem_bw=800, region=2"
echo ""
echo "========================================"
echo ">>> 所有 4 台机器启动完成后，等待约 60 秒让 vLLM 加载模型。"
echo ">>> 然后在 170 机器上运行 client_train.py 开始压测训练："
echo "    cd $FLEXPD_DIR/client"
echo "    python3 client_train.py"
echo "========================================"
