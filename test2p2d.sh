#!/bin/bash

# ================= 配置 =================
CONTAINER="lll"
# LOG_LEVEL: 日志级别 (DEBUG/INFO/WARNING/ERROR)，默认 INFO
# 使用方法: LOG_LEVEL=DEBUG bash test2p2d.sh
LOG_LEVEL="${LOG_LEVEL:-INFO}"
# =======================================
#
# 2P2D 部署拓扑：
#   ┌─────────────────────────────────────────────────────────┐
#   │                 Controller (port 50052)                  │
#   └────────┬───────────────┬───────────────┬───────────────┘
#            │               │               │
#   ┌────────▼──────┐ ┌──────▼────────┐ ┌────▼─────────┐
#   │ Prefill 池 1  │ │ Prefill 池 2  │ │ User Gateway │
#   │ (id=1, region1)│ │ (id=2, region2)│ │  (port 8080) │
#   │ 2 P 实例      │ │ 1 P 实例      │ └──────────────┘
#   │ gateway:8001  │ │ gateway:8011  │
#   │  GPU0×2       │ │  GPU2×1       │
#   └──────┬────────┘ └──────┬────────┘
#          │                 │
#   ┌──────┴────────┐ ┌──────┴────────┐
#   │ Decode 池 1   │ │ Decode 池 2   │
#   │ (id=201,rgn1) │ │ (id=202,rgn2) │
#   │ 2 D 实例      │ │ 1 D 实例      │
#   │ gateway:8002  │ │ gateway:8012  │
#   │  GPU1×2       │ │  GPU3×1       │
#   └───────────────┘ └───────────────┘

# 0. 提前询问 sudo 密码
echo ">>> 请输入 sudo 密码（输入时不可见，回车确认）："
read -s SUDO_PASS
echo ">>> 密码已捕获。"

# 简单验证密码
if ! echo "$SUDO_PASS" | sudo -S -k true 2>/dev/null; then
    echo "❌ 密码错误，退出。"
    exit 1
fi

echo ">>> 正在初始化容器环境 (2P2D)..."

# 1. 生成容器内部的统一启动器
cat << 'EOF' > .internal_script.sh
#!/bin/bash
MODE=$1
MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_NAME="DeepSeek-R1-Distill-Qwen-7B"
LOG_LEVEL="INFO"
NIXL_HOST="172.18.0.170"

# 定义一个通用的倒计时函数，方便复用
wait_for_loading() {
    SECONDS=$1
    NAME=$2
    echo -e "\033[33m>>> [$NAME] 检测到前序服务正在启动..."
    echo -e ">>> 为了等待 P/D 实例加载模型，将暂停 $SECONDS 秒...\033[0m"

    for ((i=SECONDS; i>0; i--)); do
        echo -ne "正在倒计时: $i 秒   \r"
        sleep 1
    done
    echo -e "\n>>> 等待结束，开始启动服务！"
}

case "$MODE" in
    # ================= 用户侧网关 =================
    "pu")
        wait_for_loading 1 "User Gateway"
        echo -e "\033[31m=== 启动 User Gateway ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 UserGateway.py -c ../config/2p2d/gatewayU.yaml
        ;;

    # ================= 控制器 =================
    "s")
        wait_for_loading 10 "Scheduler"
        echo -e "\033[31m=== 启动 PDSched Controller (2P2D) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Controller.py -c ../config/2p2d/controller.yaml
        ;;

    # ================= Prefill 池 1 网关 =================
    "pp1")
        wait_for_loading 20 "Prefill Proxy 1"
        echo -e "\033[36m=== 启动 Prefill Proxy 1 (池1, region1, gateway 8001) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/2p2d/gatewayP1.yaml
        ;;

    # ================= Prefill 池 2 网关 =================
    "pp2")
        wait_for_loading 20 "Prefill Proxy 2"
        echo -e "\033[36m=== 启动 Prefill Proxy 2 (池2, region2, gateway 8011) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/2p2d/gatewayP2.yaml
        ;;

    # ================= Decode 池 1 网关 =================
    "pd1")
        wait_for_loading 20 "Decode Proxy 1"
        echo -e "\033[35m=== 启动 Decode Proxy 1 (池1, region1, gateway 8002) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/2p2d/gatewayD1.yaml
        ;;

    # ================= Decode 池 2 网关 =================
    "pd2")
        wait_for_loading 20 "Decode Proxy 2"
        echo -e "\033[35m=== 启动 Decode Proxy 2 (池2, region2, gateway 8012) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/2p2d/gatewayD2.yaml
        ;;

    # ================= Prefill 池 1 vLLM 实例 1 (GPU 0, port 9001) =================
    "p1a")
        echo -e "\033[32m=== 启动 Prefill vLLM 1-A (GPU 0 | pool1-inst1 | port 9001) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=0
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5557
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9001 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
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
        ;;

    # ================= Prefill 池 1 vLLM 实例 2 (GPU 1, port 9011) =================
    "p1b")
        echo -e "\033[32m=== 启动 Prefill vLLM 1-B (GPU 0 | pool1-inst2 | port 9011) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5558
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9011 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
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
        ;;

    # ================= Prefill 池 2 vLLM 实例 3 (GPU 2, port 9021) =================
    "p2a")
        echo -e "\033[32m=== 启动 Prefill vLLM 2-A (GPU 2 | pool2-inst1 | port 9021) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=2
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9021 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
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
        ;;

    # ================= Decode 池 1 vLLM 实例 1 (GPU 3, port 9002) =================
    "d1a")
        echo -e "\033[32m=== 启动 Decode vLLM 1-A (GPU 1 | pool1-inst1 | port 9002) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=3
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5560
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9002 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;

    # ================= Decode 池 1 vLLM 实例 2 (GPU 4, port 9012) =================
    "d1b")
        echo -e "\033[32m=== 启动 Decode vLLM 1-B (GPU 1 | pool1-inst2 | port 9012) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=4
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5561
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9012 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;

    # ================= Decode 池 2 vLLM 实例 3 (GPU 5, port 9022) =================
    "d2a")
        echo -e "\033[32m=== 启动 Decode vLLM 2-A (GPU 3 | pool2-inst1 | port 9022) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=5
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5562
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9022 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;

    # ================= Prefill 池 1 Instance 1 (port 7001 → vLLM 9001) =================
    "ip1a")
        wait_for_loading 47 "Prefill Instance 1-A"
        echo -e "\033[36m=== 启动 Prefill Instance 1-A (pool1-inst1, port 7001) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceP1-1.yaml
        ;;

    # ================= Prefill 池 1 Instance 2 (port 7011 → vLLM 9011) =================
    "ip1b")
        wait_for_loading 47 "Prefill Instance 1-B"
        echo -e "\033[36m=== 启动 Prefill Instance 1-B (pool1-inst2, port 7011) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceP1-2.yaml
        ;;

    # ================= Prefill 池 2 Instance 1 (port 7021 → vLLM 9021) =================
    "ip2a")
        wait_for_loading 47 "Prefill Instance 2-A"
        echo -e "\033[36m=== 启动 Prefill Instance 2-A (pool2-inst1, port 7021) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceP2-1.yaml
        ;;

    # ================= Decode 池 1 Instance 1 (port 7002 → vLLM 9002) =================
    "id1a")
        wait_for_loading 45 "Decode Instance 1-A"
        echo -e "\033[36m=== 启动 Decode Instance 1-A (pool1-inst1, port 7002) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceD1-1.yaml
        ;;

    # ================= Decode 池 1 Instance 2 (port 7012 → vLLM 9012) =================
    "id1b")
        wait_for_loading 45 "Decode Instance 1-B"
        echo -e "\033[36m=== 启动 Decode Instance 1-B (pool1-inst2, port 7012) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceD1-2.yaml
        ;;

    # ================= Decode 池 2 Instance 1 (port 7022 → vLLM 9022) =================
    "id2a")
        wait_for_loading 45 "Decode Instance 2-A"
        echo -e "\033[36m=== 启动 Decode Instance 2-A (pool2-inst1, port 7022) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/2p2d/instanceD2-1.yaml
        ;;

    *)
        echo "Unknown mode: $MODE"
        exit 1
        ;;
esac
echo "--------------------------------------------------------"
exec /bin/bash
EOF

# 2. 注入脚本到容器
chmod +x .internal_script.sh
echo "$SUDO_PASS" | sudo -S cp .internal_script.sh temp_script.sh 2>/dev/null
echo "$SUDO_PASS" | sudo -S docker cp .internal_script.sh $CONTAINER:/usr/local/bin/run_flexpd
rm .internal_script.sh

# 3. 逐个启动终端标签页
launch_tab() {
    TITLE=$1
    ARG=$2
    echo "正在打开标签页: $TITLE ..."

    CMD="echo '$SUDO_PASS' | sudo -S bash -c \"docker exec -it $CONTAINER /bin/bash -c '/usr/local/bin/run_flexpd $ARG' < /dev/tty\"; exec bash"
    gnome-terminal --tab --title="$TITLE" -- bash -c "$CMD"
}

# ================================================================
# 快速顺序打开所有窗口（共 17 个标签页）
# 宿主机 sleep 只是为了让 GNOME Terminal 标签页排序整齐
# ================================================================

# ---------- 用户侧网关 ----------
launch_tab "0.UserGateway" "pu"
sleep 0.5

# ---------- vLLM: Prefill 池 1 (2 个实例, GPU 0) ----------
launch_tab "1A.P1-vLLM-A (GPU0)" "p1a"
sleep 0.5
launch_tab "1B.P1-vLLM-B (GPU0)" "p1b"
sleep 0.5

# ---------- vLLM: Prefill 池 2 (1 个实例, GPU 2) ----------
launch_tab "2A.P2-vLLM-A (GPU2)" "p2a"
sleep 0.5

# ---------- vLLM: Decode 池 1 (2 个实例, GPU 1) ----------
launch_tab "3A.D1-vLLM-A (GPU1)" "d1a"
sleep 0.5
launch_tab "3B.D1-vLLM-B (GPU1)" "d1b"
sleep 0.5

# ---------- vLLM: Decode 池 2 (1 个实例, GPU 3) ----------
launch_tab "4A.D2-vLLM-A (GPU3)" "d2a"
sleep 0.5

# ---------- 控制器 ----------
launch_tab "5.PDSched Controller" "s"
sleep 0.5

# ---------- Prefill 网关 x2 ----------
launch_tab "6A.Gateway-P1 (8001)" "pp1"
sleep 0.5
launch_tab "6B.Gateway-P2 (8011)" "pp2"
sleep 0.5

# ---------- Decode 网关 x2 ----------
launch_tab "7A.Gateway-D1 (8002)" "pd1"
sleep 0.5
launch_tab "7B.Gateway-D2 (8012)" "pd2"
sleep 0.5

# ---------- Prefill Instance x3 ----------
launch_tab "8A.Inst-P1A (7001)" "ip1a"
sleep 0.5
launch_tab "8B.Inst-P1B (7011)" "ip1b"
sleep 0.5
launch_tab "8C.Inst-P2A (7021)" "ip2a"
sleep 0.5

# ---------- Decode Instance x3 ----------
launch_tab "9A.Inst-D1A (7002)" "id1a"
sleep 0.5
launch_tab "9B.Inst-D1B (7012)" "id1b"
sleep 0.5
launch_tab "9C.Inst-D2A (7022)" "id2a"
sleep 0.5

echo ">>> 所有 17 个服务窗口已打开（2P2D 拓扑）。"
echo ">>> P 池 1: region=1, 算力强（FLOPS=120），2 个 P 实例"
echo ">>> P 池 2: region=2, 算力弱（FLOPS=80），1 个 P 实例"
echo ">>> D 池 1: region=1, 带宽高（MEMBW=600），2 个 D 实例"
echo ">>> D 池 2: region=2, 带宽低（MEMBW=400），1 个 D 实例"
unset SUDO_PASS
