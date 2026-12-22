#!/bin/bash

# ================= 3P3D 分布式部署 - 166 机器（双 3090）=================
# 运行服务：Prefill 池 1（P1, GPU 0）+ Decode 池 1（D1, 自 167 迁移, GPU 1）
#   - P1 vLLM     (GPU 0, port 9001, NIXL port 5557, kv_producer)
#   - D1 vLLM     (GPU 1, port 9002, NIXL port 5559, kv_consumer)
#   - P1 Gateway  (port 8001, config/3p3d/gatewayP1.yaml)
#   - D1 Gateway  (port 8002, config/extra3p3d/gatewayD1.yaml)
#   - P1 Instance (port 7001, config/3p3d/instanceP1.yaml)
#   - D1 Instance (port 7002, config/extra3p3d/instanceD1.yaml)
#
# 拓扑（167 暂时不可用，D1 迁移到 166 的第二张卡）：
#   166(双3090) ── P1(region1,GPU0) + D1(region2,GPU1)
#   169(5090,region3) ── P2+D2
#   170(5090,region4) ── P3+D3 + Controller + UserGateway + Client
#
# 注意：
#   1. D1 的逻辑 region 仍为 2（保留 3P3D 拓扑的 region 多样性），
#      仅对外注册 IP / vLLM IP 改为 172.18.0.166。
#   2. P1/D1 端口、NIXL 端口互不冲突，网卡共用 eno2。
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

# 两个池都在 166 上，NIXL 侧信道统一用 166 的真实 IP，靠端口区分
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
    "p1")
        echo -e "\033[32m=== 启动 P1 Prefill 实例 (GPU 0) ===\033[0m"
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
    "d1")
        echo -e "\033[32m=== 启动 D1 Decode 实例 (GPU 1, 自 167 迁移) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export UCX_TLS=tcp,cuda_copy
        export UCX_NET_DEVICES=$NET_DEVICE
        export VLLM_USE_FLASHINFER_SAMPLER=0
        export VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_HOST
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
    "pp1")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 P1 Prefill Proxy ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 PrefillGateway.py -c ../config/3p3d/gatewayP1.yaml
        ;;
    "pd1")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 D1 Decode Proxy（迁移版配置 extra3p3d）===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 DecodeGateway.py -c ../config/extra3p3d/gatewayD1.yaml
        ;;
    "ip1")
        wait_for_loading 50 "Prefill Instance"

        echo -e "\033[36m=== 启动 P1 Prefill Instance ===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/3p3d/instanceP1.yaml
        ;;
    "id1")
        wait_for_loading 50 "Decode Instance"

        echo -e "\033[36m=== 启动 D1 Decode Instance（迁移版配置 extra3p3d）===\033[0m"
        cd /workspace/llm-stack/FlexPD/entrypoints
        export LOG_LEVEL
        python3 Instance.py -c ../config/extra3p3d/instanceD1.yaml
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
echo ">>> 正在启动 166 机器服务 (P1: GPU0 + D1: GPU1，D1 自 167 迁移)..."

launch_tab "166.P1-vLLM (GPU0)" "p1"
sleep 0.5

launch_tab "166.D1-vLLM (GPU1)" "d1"
sleep 0.5

launch_tab "166.P1-Gateway (8001)" "pp1"
sleep 0.5

launch_tab "166.D1-Gateway (8002)" "pd1"
sleep 0.5

launch_tab "166.P1-Instance (7001)" "ip1"
sleep 0.5

launch_tab "166.D1-Instance (7002)" "id1"

echo ">>> 166 机器 6 个服务窗口已打开（P1 region1/GPU0 + D1 region2/GPU1）。"
echo ">>> P1: flops=80, mem_bw=400, region=1, NIXL 5557"
echo ">>> D1: flops=80, mem_bw=400, region=2, NIXL 5559（原 167 池，IP 已改 166）"
unset SUDO_PASS
