#!/bin/bash

# ================= 配置 =================
CONTAINER="test"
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
CONFIG_PATH="/workspace/llm-stack/workspace_LLL/FlexPD/lmcache.yaml"
MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_NAME="DeepSeek-R1-Distill-Qwen-7B"
REDIS_URL="redis://127.0.0.1:6378"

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
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 gatewayUser.py --port 5000
        ;;
    "p1")
        echo -e "\033[32m=== 启动 Prefill 实例 (GPU 0) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=0
        export PYTHONHASHSEED=0
        export LMCACHE_LOCAL_CPU="False"
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7101 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_producer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching
        ;;
    "d1")
        echo -e "\033[32m=== 启动 Decode 实例 (GPU 1) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=1
        export PYTHONHASHSEED=0
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7201 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log
        ;;
    "p2")
        echo -e "\033[32m=== 启动 Prefill 实例 (GPU 2) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=2
        export PYTHONHASHSEED=0
        export LMCACHE_LOCAL_CPU="False"
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7301 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_producer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching
        ;;
    "d2")
        echo -e "\033[32m=== 启动 Decode 实例 (GPU 3) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=3
        export PYTHONHASHSEED=0
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7401 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log
        ;;
    "p3")
        echo -e "\033[32m=== 启动 Prefill 实例 (GPU 4) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=4
        export PYTHONHASHSEED=0
        export LMCACHE_LOCAL_CPU="False"
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7501 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_producer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1 \
        --disable-uvicorn-access-log \
        --no-enable-prefix-caching
        ;;
    "d3")
        echo -e "\033[32m=== 启动 Decode 实例 (GPU 5) ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD
        export CUDA_VISIBLE_DEVICES=5
        export PYTHONHASHSEED=0
        export LMCACHE_REMOTE_URL=$REDIS_URL
        unset LMCACHE_REMOTE_SERDE
        export LMCACHE_CONFIG_FILE=$CONFIG_PATH
        python3 -m vllm.entrypoints.openai.api_server \
        --model $MODEL_PATH \
        --served-model-name $MODEL_NAME \
        --host 0.0.0.0 --port 7601 \
        --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config":{"discard_partial_chunks":false}}' \
        --gpu-memory-utilization 0.8 \
        --max-model-len 20000 \
        --dtype auto \
        --max-num-batched-tokens 4096 \
        --kv-offloading-backend lmcache \
        --kv-offloading-size 16 \
        --disable-hybrid-kv-cache-manager \
        --kv-cache-metrics \
        --tensor_parallel_size=1  \
        --disable-uvicorn-access-log
        ;;
    "s1")
        wait_for_loading 10 "Scheduler"

        echo -e "\033[31m=== 启动 PDSched Scheduler ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        export CUDA_VISIBLE_DEVICES=6
        python3 controller.py
        ;;
    "s2")
        wait_for_loading 10 "Scheduler"

        echo -e "\033[31m=== 启动 CacheRoute Scheduler ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/CacheRoute/test
        export CUDA_VISIBLE_DEVICES=6
        python3 demo_scheduler.py --cacheroute
        ;;
    "pd1")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 Decode Proxy1 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        python3 gatewayD.py --port 8200 --decode 172.18.0.170:7200
        ;;
    "pp1")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 Prefill Proxy1 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 gatewayP.py --port 8100 --prefill 172.18.0.170:7100 --decode 172.18.0.170:8200 172.18.0.170:8400 --add-prefix
        ;;
    "pd2")
        wait_for_loading 20 "Decode Proxy"

        echo -e "\033[35m=== 启动 Decode Proxy2 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        python3 gatewayD.py --port 8400 --decode 172.18.0.170:7400 172.18.0.170:7600
        ;;
    "pp2")
        wait_for_loading 20 "Prefill Proxy"

        echo -e "\033[36m=== 启动 Prefill Proxy2 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 gatewayP.py --port 8300 --prefill 172.18.0.170:7300 172.18.0.170:7500 --decode 172.18.0.170:8200 172.18.0.170:8400 --add-prefix
        ;;
    "id1")
        wait_for_loading 45 "Decode Instance"

        echo -e "\033[36m=== 启动 Decode Instance1 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        python3 instanceD.py --port 7200 --vllm_port 7201 --gateway 172.18.0.170:8200
        ;;
    "ip1")
        wait_for_loading 47 "Prefill Instance"

        echo -e "\033[36m=== 启动 Prefill Instance1 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 instanceP.py --port 7100 -gh 172.18.0.170 -gp 8100 --kdn 172.18.0.170:9101 --add-prefix
        ;;
    "id2")
        wait_for_loading 45 "Decode Instance"

        echo -e "\033[36m=== 启动 Decode Instance2 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        python3 instanceD.py --port 7400 --vllm_port 7401 --gateway 172.18.0.170:8400
        ;;
    "ip2")
        wait_for_loading 47 "Prefill Instance"

        echo -e "\033[36m=== 启动 Prefill Instance2 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 instanceP.py --port 7300 -gh 172.18.0.170 -gp 8300 --kdn 172.18.0.170:9101 --add-prefix
        ;;
    "id3")
        wait_for_loading 45 "Decode Instance"

        echo -e "\033[36m=== 启动 Decode Instance3 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/PDSched/entrypoints
        python3 instanceD.py --port 7600 --vllm_port 7601 --gateway 172.18.0.170:8400
        ;;
    "ip3")
        wait_for_loading 47 "Prefill Instance"

        echo -e "\033[36m=== 启动 Prefill Instance3 ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/entrypoints
        python3 instanceP.py --port 7500 -gh 172.18.0.170 -gp 8300 --kdn 172.18.0.170:9101 --add-prefix
        ;;
    "kdn")
        wait_for_loading 15 "Scheduler"
        echo -e "\033[36m=== 启动 KDN Server ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/CacheRoute/test
        python3 demo_kdn.py
        ;;
    "cli")
        echo -e "\033[36m=== 启动 KDN Server ===\033[0m"
        cd /workspace/llm-stack/workspace_LLL/FlexPD/CacheRoute
        python3 ./kdn_server/kdn_register_cli.py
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

launch_tab "1B.Prefill" "p2"
sleep 0.5

launch_tab "1C.Prefill" "p3"
sleep 0.5

launch_tab "2A.Decode" "d1"
sleep 0.5

launch_tab "2B.Decode" "d2"
sleep 0.5

launch_tab "2C.Decode" "d3"
sleep 0.5

launch_tab "3A.PDSched Controller" "s1"
sleep 0.5

launch_tab "3B.CacheRoute Controller" "s2"
sleep 0.5

launch_tab "4A.Gateway-P" "pp1"
sleep 0.5

launch_tab "4B.Gateway-P" "pp2"
sleep 0.5

launch_tab "5A.Gateway-D" "pd1"
sleep 0.5

launch_tab "5B.Gateway-D" "pd2"
sleep 0.5

launch_tab "6A.Instance-P" "ip1"
sleep 0.5

launch_tab "6B.Instance-P" "ip2"
sleep 0.5

launch_tab "6C.Instance-P" "ip3"
sleep 0.5

launch_tab "7A.Instance-D" "id1"
sleep 0.5

launch_tab "7B.Instance-D" "id2"
sleep 0.5

launch_tab "7C.Instance-D" "id3"
sleep 0.5

launch_tab "8.KDN-Server" "kdn"
sleep 0.5

launch_tab "9.KDN-CLI" "cli"

echo ">>> 所有服务窗口已打开。"
unset SUDO_PASS