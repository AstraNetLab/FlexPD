#!/bin/bash

# ================= Pairwise 实机测试 - 166 机器（3090, region=1）=================
# 运行服务：Prefill 池 3（P3），2 个单卡实例
#   - P3 vLLM 实例 1  (GPU 0, port 9001, NIXL 5557, kv_producer)
#   - P3 vLLM 实例 2  (GPU 1, port 9002, NIXL 5558, kv_producer)
#   - P3 Gateway      (port 8001)
#   - P3 Instance 1   (port 7001)
#   - P3 Instance 2   (port 7002)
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

NIXL_HOST="172.18.0.166"
NET_DEVICE="eno2"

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
    "p3-1")
        echo -e "\033[32m=== 启动 P3 Prefill 实例 1 (GPU 0) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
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
    "p3-2")
        echo -e "\033[32m=== 启动 P3 Prefill 实例 2 (GPU 1) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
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
    "pp3")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 P3 Prefill Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/run/gatewayP3.yaml
        ;;
    "ip3-1")
        wait_for_loading 50 "Prefill Instance 1"

        echo -e "\033[36m=== 启动 P3 Prefill Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP3-1.yaml
        ;;
    "ip3-2")
        wait_for_loading 50 "Prefill Instance 2"

        echo -e "\033[36m=== 启动 P3 Prefill Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP3-2.yaml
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
echo ">>> 正在启动 166 机器服务 (P3: Prefill 池 3, 2 个单卡实例)..."

launch_tab "166.P3-1-vLLM (GPU0)" "p3-1"
sleep 0.5

launch_tab "166.P3-2-vLLM (GPU1)" "p3-2"
sleep 0.5

launch_tab "166.P3-Gateway (8001)" "pp3"
sleep 0.5

launch_tab "166.P3-1-Instance (7001)" "ip3-1"
sleep 0.5

launch_tab "166.P3-2-Instance (7002)" "ip3-2"

echo ">>> 166 机器 5 个服务窗口已打开（P3: Prefill 池 3, 3090, region=1, 2 实例）。"
echo ">>> P3: flops=35.58, max_prompt_throughput=2823.37(每实例), region=1"
unset SUDO_PASS
