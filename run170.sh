#!/bin/bash

# ================= Pairwise 实机测试 - 170 机器（5090, region=4）=================
# 运行服务：Controller + UserGateway + P2 (Prefill) + D2 (Decode)
#   GPU 分配：
#     - GPU 0：Pairwise 调度器（Controller 进程内推理，device=cuda）
#     - GPU 1：P2 vLLM 实例 1 (port 9021, NIXL 5565, kv_producer)
#     - GPU 2：P2 vLLM 实例 2 (port 9022, NIXL 5566, kv_producer)
#     - GPU 3：D2 vLLM 实例 1 (port 9023, NIXL 5567, kv_consumer)
#     - GPU 4：D2 vLLM 实例 2 (port 9024, NIXL 5568, kv_consumer)
#   - Controller     (port 50052, CUDA_VISIBLE_DEVICES=0)
#   - UserGateway    (port 8080)
#   - P2 Gateway     (port 8021)
#   - D2 Gateway     (port 8022)
#   - P2 Instance 1  (port 7021)
#   - P2 Instance 2  (port 7022)
#   - D2 Instance 1  (port 7023)
#   - D2 Instance 2  (port 7024)
#
# 拓扑：
#   166(3090,region1) ── P3: Prefill 池（最弱 P）
#   167(3090,region2) ── D3: Decode  池（最弱 D）
#   169(5090,region3) ── P1+D1（双卡×2实例，最强，同机PCIe）
#   170(5090,region4) ── P2+D2（单卡×2实例，中等，同机PCIe）+ Controller + UserGateway
# =====================================================================

# ================= 配置 =================
CONTAINER="lll"
LOG_LEVEL="${LOG_LEVEL:-INFO}"
# =======================================

# 0. 提前询问 sudo 密码
echo ">>> 请输入 sudo 密码（输入时不可见，回车确认）："
read -s SUDO_PASS
echo ">>> 密码已捕获。"

# 简单验证密码
if ! echo "$SUDO_PASS" | sudo -S -k true 2>/dev/null; then
    echo "❌ 密码错误，退出。"
    exit 1
fi

echo ">>> 正在初始化容器环境..."

# 1. 生成容器内部的统一启动器
cat << 'EOF' > .internal_script.sh
#!/bin/bash
MODE=$1
MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_NAME="DeepSeek-R1-Distill-Qwen-7B"
LOG_LEVEL="INFO"

NIXL_HOST="172.18.0.170"
NET_DEVICE="eno5"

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
    "s")
        wait_for_loading 10 "Scheduler"

        echo -e "\033[31m=== 启动 Controller (Pairwise, GPU 0) ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export CUDA_VISIBLE_DEVICES=0
        export LOG_LEVEL
        python3 Controller.py -c ../config/run/controller.yaml
        ;;
    "pu")
        wait_for_loading 15 "User Gateway"

        echo -e "\033[31m=== 启动 User Gateway ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 UserGateway.py -c ../config/run/gatewayU.yaml
        ;;
    "p2-1")
        echo -e "\033[32m=== 启动 P2 Prefill 实例 1 (GPU 1) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5565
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
    "p2-2")
        echo -e "\033[32m=== 启动 P2 Prefill 实例 2 (GPU 2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=2
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5566
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9022 \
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
    "d2-1")
        echo -e "\033[32m=== 启动 D2 Decode 实例 1 (GPU 3) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=3
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5567
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9023 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;
    "d2-2")
        echo -e "\033[32m=== 启动 D2 Decode 实例 2 (GPU 4) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=4
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5568
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9024 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;
    "pp2")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 P2 Prefill Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/run/gatewayP2.yaml
        ;;
    "pd2")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 D2 Decode Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/run/gatewayD2.yaml
        ;;
    "ip2-1")
        wait_for_loading 50 "Prefill Instance 1"

        echo -e "\033[36m=== 启动 P2 Prefill Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP2-1.yaml
        ;;
    "ip2-2")
        wait_for_loading 50 "Prefill Instance 2"

        echo -e "\033[36m=== 启动 P2 Prefill Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP2-2.yaml
        ;;
    "id2-1")
        wait_for_loading 50 "Decode Instance 1"

        echo -e "\033[36m=== 启动 D2 Decode Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD2-1.yaml
        ;;
    "id2-2")
        wait_for_loading 50 "Decode Instance 2"

        echo -e "\033[36m=== 启动 D2 Decode Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD2-2.yaml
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

    # 强制 Docker 使用 TTY 解决 input device is not a TTY 报错
    CMD="echo '$SUDO_PASS' | sudo -S bash -c \"docker exec -it $CONTAINER /bin/bash -c '/usr/local/bin/run_flexpd $ARG' < /dev/tty\"; exec bash"

    gnome-terminal --tab --title="$TITLE" -- bash -c "$CMD"
}

# --- 快速顺序打开所有窗口 ---
echo ">>> 正在启动 170 机器服务 (Controller + UserGateway + P2 + D2)..."

launch_tab "170.Controller (50052,GPU0)" "s"
sleep 0.5

launch_tab "170.UserGateway (8080)" "pu"
sleep 0.5

launch_tab "170.P2-1-vLLM (GPU1)" "p2-1"
sleep 0.5

launch_tab "170.P2-2-vLLM (GPU2)" "p2-2"
sleep 0.5

launch_tab "170.D2-1-vLLM (GPU3)" "d2-1"
sleep 0.5

launch_tab "170.D2-2-vLLM (GPU4)" "d2-2"
sleep 0.5

launch_tab "170.P2-Gateway (8021)" "pp2"
sleep 0.5

launch_tab "170.D2-Gateway (8022)" "pd2"
sleep 0.5

launch_tab "170.P2-1-Instance (7021)" "ip2-1"
sleep 0.5

launch_tab "170.P2-2-Instance (7022)" "ip2-2"
sleep 0.5

launch_tab "170.D2-1-Instance (7023)" "id2-1"
sleep 0.5

launch_tab "170.D2-2-Instance (7024)" "id2-2"

echo ">>> 170 机器 12 个服务窗口已打开（Controller + UserGateway + P2 + D2, 5090, region=4）。"
echo ">>> GPU 0: Pairwise 调度器；GPU 1-2: P2；GPU 3-4: D2"
echo ">>> P2: flops=104.8, max_prompt_throughput=6374.94(每实例), region=4"
echo ">>> D2: mem_bw=1792.0, max_decode_req_num=64(每实例), region=4"
echo ">>> P2 与 D2 同机(170)，KV 传输走 PCIe"
echo ""
echo "========================================"
echo ">>> 所有 4 台机器启动完成后，等待约 90 秒让 vLLM 加载模型（双卡 TP=2 加载较慢）。"
echo ">>> 然后在 170 机器上运行 client 开始压测："
echo "    cd /workspace/llm-stack/FlexPD/client"
echo "    python3 client_train.py"
echo "========================================"
unset SUDO_PASS
