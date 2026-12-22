#!/bin/bash

# ================= Pairwise 实机测试 - 167 机器（3090, region=2）=================
# 运行服务：Decode 池 3（D3），2 个单卡实例
#   - D3 vLLM 实例 1  (GPU 0, port 9003, NIXL 5559, kv_consumer)
#   - D3 vLLM 实例 2  (GPU 1, port 9004, NIXL 5560, kv_consumer)
#   - D3 Gateway      (port 8002)
#   - D3 Instance 1   (port 7003)
#   - D3 Instance 2   (port 7004)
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

NIXL_HOST="172.18.0.167"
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
    "d3-1")
        echo -e "\033[32m=== 启动 D3 Decode 实例 1 (GPU 0) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=0
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9003 \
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
    "d3-2")
        echo -e "\033[32m=== 启动 D3 Decode 实例 2 (GPU 1) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5560
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 9004 \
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
    "pd3")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 D3 Decode Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/run/gatewayD3.yaml
        ;;
    "id3-1")
        wait_for_loading 50 "Decode Instance 1"

        echo -e "\033[36m=== 启动 D3 Decode Instance 1 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD3-1.yaml
        ;;
    "id3-2")
        wait_for_loading 50 "Decode Instance 2"

        echo -e "\033[36m=== 启动 D3 Decode Instance 2 ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/run/instanceD3-2.yaml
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
echo ">>> 正在启动 167 机器服务 (D3: Decode 池 3, 2 个单卡实例)..."

launch_tab "167.D3-1-vLLM (GPU0)" "d3-1"
sleep 0.5

launch_tab "167.D3-2-vLLM (GPU1)" "d3-2"
sleep 0.5

launch_tab "167.D3-Gateway (8002)" "pd3"
sleep 0.5

launch_tab "167.D3-1-Instance (7003)" "id3-1"
sleep 0.5

launch_tab "167.D3-2-Instance (7004)" "id3-2"

echo ">>> 167 机器 5 个服务窗口已打开（D3: Decode 池 3, 3090, region=2, 2 实例）。"
echo ">>> D3: mem_bw=936.0, max_decode_req_num=16(每实例), region=2"
unset SUDO_PASS
