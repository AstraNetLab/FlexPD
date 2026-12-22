#!/bin/bash

# ================= Pairwise 实机测试 - 169 机器（5090, region=3）=================
# 运行服务：Prefill 池 1（P1）+ Decode 池 1（D1），各 2 个双卡实例（TP=2）
#   - P1 vLLM 实例 1  (GPU 0,1, port 9011, NIXL 5561, TP=2, kv_producer)
#   - P1 vLLM 实例 2  (GPU 2,3, port 9012, NIXL 5562, TP=2, kv_producer)
#   - D1 vLLM 实例 1  (GPU 4,5, port 9013, NIXL 5563, TP=2, kv_consumer)
#   - D1 vLLM 实例 2  (GPU 6,7, port 9014, NIXL 5564, TP=2, kv_consumer)
#   - P1 Gateway      (port 8011)
#   - D1 Gateway      (port 8012)
#   - P1 Instance 1   (port 7011)
#   - P1 Instance 2   (port 7012)
#   - D1 Instance 1   (port 7013)
#   - D1 Instance 2   (port 7014)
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

NIXL_HOST="172.18.0.169"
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
    "p1-1")
        echo -e "\033[32m=== 启动 P1 Prefill 实例 1 (GPU 0,1, TP=2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=0,1
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5561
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
        --tensor_parallel_size=2 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching \
        --attention-backend TRITON_ATTN
        ;;
    "p1-2")
        echo -e "\033[32m=== 启动 P1 Prefill 实例 2 (GPU 2,3, TP=2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=2,3
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5562
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9012 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=2 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching \
        --attention-backend TRITON_ATTN
        ;;
    "d1-1")
        echo -e "\033[32m=== 启动 D1 Decode 实例 1 (GPU 4,5, TP=2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=4,5
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5563
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9013 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=2  \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;
    "d1-2")
        echo -e "\033[32m=== 启动 D1 Decode 实例 2 (GPU 6,7, TP=2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=6,7
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5564
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9014 \
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=2  \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;
    "pp1")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 P1 Prefill Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/run/gatewayP1.yaml
        ;;
    "pd1")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 D1 Decode Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/run/gatewayD1.yaml
        ;;
    "ip1-1")
        wait_for_loading 60 "Prefill Instance 1"

        echo -e "\033[36m=== 启动 P1 Prefill Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP1-1.yaml
        ;;
    "ip1-2")
        wait_for_loading 60 "Prefill Instance 2"

        echo -e "\033[36m=== 启动 P1 Prefill Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceP1-2.yaml
        ;;
    "id1-1")
        wait_for_loading 60 "Decode Instance 1"

        echo -e "\033[36m=== 启动 D1 Decode Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD1-1.yaml
        ;;
    "id1-2")
        wait_for_loading 60 "Decode Instance 2"

        echo -e "\033[36m=== 启动 D1 Decode Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD1-2.yaml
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
echo ">>> 正在启动 169 机器服务 (P1+D1: 各 2 个双卡 TP=2 实例)..."

launch_tab "169.P1-1-vLLM (GPU0,1)" "p1-1"
sleep 0.5

launch_tab "169.P1-2-vLLM (GPU2,3)" "p1-2"
sleep 0.5

launch_tab "169.D1-1-vLLM (GPU4,5)" "d1-1"
sleep 0.5

launch_tab "169.D1-2-vLLM (GPU6,7)" "d1-2"
sleep 0.5

launch_tab "169.P1-Gateway (8011)" "pp1"
sleep 0.5

launch_tab "169.D1-Gateway (8012)" "pd1"
sleep 0.5

launch_tab "169.P1-1-Instance (7011)" "ip1-1"
sleep 0.5

launch_tab "169.P1-2-Instance (7012)" "ip1-2"
sleep 0.5

launch_tab "169.D1-1-Instance (7013)" "id1-1"
sleep 0.5

launch_tab "169.D1-2-Instance (7014)" "id1-2"

echo ">>> 169 机器 10 个服务窗口已打开（P1+D1, 5090, region=3, 双卡×2实例）。"
echo ">>> P1: flops=209.6, max_prompt_throughput=12749.89(每实例), region=3"
echo ">>> D1: mem_bw=3584.0, max_decode_req_num=128(每实例), region=3"
echo ">>> P1 与 D1 同机(169)，KV 传输走 PCIe"
unset SUDO_PASS
