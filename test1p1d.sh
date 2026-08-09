#!/bin/bash

# ================= 配置 =================
CONTAINER="lll"
# LOG_LEVEL: 日志级别 (DEBUG/INFO/WARNING/ERROR)，默认 INFO
# 使用方法: LOG_LEVEL=DEBUG bash test1p1d.sh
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

# 定义一个通用的倒计时函数，方便复用
wait_for_loading() {
    SECONDS=$1
    NAME=$2
    echo -e "\033[33m>>> [$NAME] 检测到前序服务正在启动..."
    echo -e ">>> 为了等待 P/D 实例加载模型，将暂停 $SECONDS 秒...\033[0m"

    for ((i=SECONDS; i>0; i--)); do
        # -ne 不换行，\r 回到行首，实现原地刷新倒计时效果
        echo -ne "正在倒计时: $i 秒   \r"
        sleep 1
    done
    echo -e "\n>>> 等待结束，开始启动服务！"
}

case "$MODE" in
    "pu")
        wait_for_loading 1 "User Gateway"

        echo -e "\033[31m=== 启动 User Gateway ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 UserGateway.py -c ../config/examples/gatewayU.yaml
        ;;
    "p1")
        echo -e "\033[32m=== 启动 Prefill 实例 (GPU 0) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=0
        export PYTHONHASHSEED=0
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_NIXL_SIDE_CHANNEL_HOST=172.18.0.170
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
    "d1")
        echo -e "\033[32m=== 启动 Decode 实例 (GPU 1) ===\033[0m"
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=eno5
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=172.18.0.170
        export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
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
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log \
        --attention-backend TRITON_ATTN
        ;;
    "s")
        wait_for_loading 10 "Scheduler"

        echo -e "\033[31m=== 启动 PDSched Scheduler ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Controller.py -c ../config/examples/controller.yaml
        ;;
    "pp1")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 Prefill Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/examples/gatewayP.yaml
        ;;
    "pd1")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 Decode Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/examples/gatewayD.yaml
        ;;
    "ip1")
        wait_for_loading 47 "Prefill Instance"

        echo -e "\033[36m=== 启动 Prefill Instance ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/examples/instanceP.yaml
        ;;
    "id1")
        wait_for_loading 45 "Decode Instance"

        echo -e "\033[36m=== 启动 Decode Instance ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/examples/instanceD.yaml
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
# 宿主机的 sleep 只是为了让 GNOME Terminal 标签页排序整齐，不需要很久

launch_tab "0.UserGateway" "pu"
sleep 0.5

launch_tab "1A.Prefill" "p1"
sleep 0.5

launch_tab "2A.Decode" "d1"
sleep 0.5

launch_tab "3.PDSched Controller" "s"
sleep 0.5

launch_tab "4A.Gateway-P" "pp1"
sleep 0.5

launch_tab "5A.Gateway-D" "pd1"
sleep 0.5

launch_tab "6A.Instance-P" "ip1"
sleep 0.5

launch_tab "7A.Instance-D" "id1"
sleep 0.5

echo ">>> 所有服务窗口已打开。"
unset SUDO_PASS