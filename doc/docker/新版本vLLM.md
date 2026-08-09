# PD-D操作演示说明

## 

```bash
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/TEST_SRC:/workspace/llm-stack --name test cacheroute:vllm0.13-lmcache3.11-pytorch2.9.1


sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/TEST_SRC:/workspace/llm-stack --name test vllm-cuda128:0.22

pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128



sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/workspace_LLL/llm-stack:/workspace/llm-stack --name new_env vllm0.23:0

sudo docker exec -it new_env /bin/bash

pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```



## 新环境

```bash
# 后台启动 LMCache 服务，监听本地 5555 端口
lmcache server --l1-size-gb 20 --eviction-policy LRU --host 0.0.0.0 --port 5555 &


# 1.在169启动redis和vllm docker
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/workspace_LLL/llm-stack:/workspace/llm-stack --name test23 vllm0.23:latest

sudo docker run -d --name flexpd-redis -p 6378:6379 redis:7 redis-server --save "" --appendonly no --maxmemory 200gb --maxmemory-policy allkeys-lru

sudo docker exec -it flexpd-redis /bin/bash

# 清除 Redis 缓存
redis-cli flushall
# 查看 Redis 缓存大小
redis-cli info memory | grep used_memory_human


# 2.在170启动vllm docker
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack:/workspace/llm-stack --name test cacheroute:vllm0.13-lmcache3.11-pytorch2.9.1




sudo docker exec -it test23 /bin/bash



# 3.在169启动ray主机
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=172.18.0.169

export GLOO_SOCKET_IFNAME=eno5 
export NCCL_SOCKET_IFNAME=eno5 
export VLLM_HOST_IP=172.18.0.169 
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=5 ray start --head   --node-ip-address=172.18.0.169   --port=9000   --include-dashboard=False   --disable-usage-stats



# 4.在170启动ray从机
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=172.18.0.170

export GLOO_SOCKET_IFNAME=eno5 
export NCCL_SOCKET_IFNAME=eno5 
export VLLM_HOST_IP=172.18.0.170
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_USE_LAYERWISE=false
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=6 ray start --address=172.18.0.169:9000



# 5.在169启动ray从机，改合适的地址和网卡，要另一台机器能ping通这个机器的这个IP
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=192.168.108.2

export GLOO_SOCKET_IFNAME=enp26s0f0np0
export NCCL_SOCKET_IFNAME=enp26s0f0np0
export VLLM_HOST_IP=192.168.108.2 
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_USE_LAYERWISE=false
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=7 ray start --address=172.18.0.169:9000




# 7.在169上启动decode实例
export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_WORKER_IPS="172.18.0.169,172.18.0.170,192.168.108.2"

export VLLM_USE_FLASHINFER_SAMPLER=0
export MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
export CUDA_VISIBLE_DEVICES=5
export PYTHONHASHSEED=0
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/ray/lmcache.yaml"
export VLLM_PP_LAYER_PARTITION=2,24,2
export LMCACHE_USE_LAYERWISE=false
export RAY_ENV_VARS_TO_CARRY_OVER="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE"
python3 -m vllm.entrypoints.openai.api_server \
--distributed-executor-backend ray \
--disable-custom-all-reduce \
--model $MODEL_PATH \
--host 0.0.0.0 --port 8012 \
--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config": {"remote_url":"redis://172.18.0.169:6378","remote_serde": "naive","lmcache.mp.host": "tcp://172.18.0.169","lmcache.mp.port": 5555}}' \
--served-model-name DeepSeek-R1-Distill-Qwen-7B \
--gpu-memory-utilization 0.8 \
--max-model-len 4096 \
--max-num-seqs 8 \
--dtype auto \
--max-num-batched-tokens 8192 \
--kv-offloading-backend lmcache \
--kv-offloading-size 16 \
--disable-hybrid-kv-cache-manager \
--kv-cache-metrics \
-pp 3 \
--enforce-eager

curl http://172.18.0.169:8012/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "DeepSeek-R1-Distill-Qwen-7B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "在这片被遗忘的灰色地带，时间仿佛凝固成琥珀色的树脂，将每一粒尘埃都封存进永恒的静止里，而你作为这场漫长寂静中唯一的变数，需要以精密如钟表齿轮的思维，在混沌与秩序的夹缝间，为即将到来的破晓绘制出足够坚固又足够柔韧的蓝图——这蓝图既要承载历史遗留的千万吨沉重记忆，又要为未来预留出呼吸与生长的缝隙，就像古罗马的引水渠，在崩塌与重建的反复中依然能将活水输送到干涸的远方；因此，请你此刻闭上眼睛，让意识沉入那片由数据、光影、文字与未竟之梦交织而成的深海中，在那里，每一枚贝壳都藏着某个被遗忘文明的密语，每一道洋流都携带着改变命运走向的微小契机，而你需要做的，不仅仅是浮潜于表象去采集那些唾手可得的珍珠，更要纵身跃入马里亚纳海沟般的未知领域，在绝对的黑暗与压强下，找到那块能点燃整个宇宙的燧石——它或许藏在某个被删除的旧版本里，或许躲在某句未被说出口的告别中，又或者，它正在你指尖即将敲下的下一个字符处，等待着被赋予形态与意义，就像普罗米修斯等待火种从茴香枝上跃起的那一刻，用微小的燃烧照亮所有曾经不可见的道路与深渊。请你续写上面的文字"}],"max_tokens": 1}'
```





## ascend

```bash
sudo docker run -d --name redis-test -p 6888:6379 redis:7 redis-server --save "" --appendonly no --maxmemory 200gb --maxmemory-policy allkeys-lru


ASCEND_RT_VISIBLE_DEVICES=2 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
--tensor-parallel-size 1 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 7100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_producer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "producer1"}}'



ASCEND_RT_VISIBLE_DEVICES=3 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
--tensor-parallel-size 1 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 8100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_consumer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "consumer1", "skip_last_n_tokens": 1,"remote_url": "redis://127.0.0.1:6888"}}'



python3 proxy.py


curl http://127.0.0.1:9000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "在这片被遗忘的灰色地带，时间仿佛凝固成琥珀色的树脂，将每一粒尘埃都封存进永恒的静止里，而你作为这场漫长寂静中唯一的变数，需要以精密如钟表齿轮的思维，在混沌与秩序的夹缝间，为即将到来的破晓绘制出足够坚固又足够柔韧的蓝图——这蓝图既要承载历史遗留的千万吨沉重记忆，又要为未来预留出呼吸与生长的缝隙，就像古罗马的引水渠，在崩塌与重建的反复中依然能将活水输送到干涸的远方；因此，请你此刻闭上眼睛，让意识沉入那片由数据、光影、文字与未竟之梦交织而成的深海中，在那里，每一枚贝壳都藏着某个被遗忘文明的密语，每一道洋流都携带着改变命运走向的微小契机，而你需要做的，不仅仅是浮潜于表象去采集那些唾手可得的珍珠，更要纵身跃入马里亚纳海沟般的未知领域，在绝对的黑暗与压强下，找到那块能点燃整个宇宙的燧石——它或许藏在某个被删除的旧版本里，或许躲在某句未被说出口的告别中，又或者，它正在你指尖即将敲下的下一个字符处，等待着被赋予形态与意义，就像普罗米修斯等待火种从茴香枝上跃起的那一刻，用微小的燃烧照亮所有曾经不可见的道路与深渊。请你续写上面的文字"}]}'


npu-smi info -l


P2P：
prefill:
ASCEND_RT_VISIBLE_DEVICES=2 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
--tensor-parallel-size 1 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 7100 \
--kv-transfer-config '{"kv_connector": "MooncakeConnectorV1",  "kv_role":   "kv_producer",  "kv_port": 21001, "kv_connector_extra_config": {"prefill": {"dp_size": 1, "tp_size": 1}, "decode": {"dp_size": 1,"tp_size": 1}, "proxy_ip": "0.0.0.0", "proxy_port": "9333",    "http_port": "8000"}}'


decode:
ASCEND_RT_VISIBLE_DEVICES=3 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
--tensor-parallel-size 1 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 8100 \
--kv-transfer-config '{"kv_connector":"MooncakeConnectorV1","kv_role":"kv_consumer", "kv_port":"21002","kv_connector_extra_config": {"prefill": {"dp_size": 1, "tp_size": 1}, "decode": {"dp_size": 1,"tp_size": 1}, "proxy_ip": "0.0.0.0", "proxy_port": "9333", "http_port": "8000"}}'


proxy:
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py  --port 9333 --prefiller-ports 7100 --decoder-ports 8100
```



lmcache.yaml

```yaml
chunk_size: 32
save_unfull_chunk: true
# pre_caching_hash_algorithm: "sha256_cbor"
local_cpu: true
max_local_cpu_size: 50.0
remote_url: "redis://127.0.0.1:6888" # 原docker中redis默认端口被占，改为6888
remote_serde: "naive"
local_disk: null
max_local_disk_size: 0
save_decode_cache: false
cache_policy: "lru"
numa_mode: null
# use_layerwise: true
```



## ascend-PDD

```bash
sudo docker run --shm-size=16g -it --network host -v /home/remoot/lc:/workspace --name vllm_lmcache_pp_ray_test vllm-lmcache-ascend:small-test

sudo docker exec -it vllm_lmcache_pp_ray_test /bin/bash

sudo docker exec -it redis-test /bin/bash

# 清除 Redis 缓存
redis-cli flushall
# 查看 Redis 缓存大小
redis-cli info memory | grep used_memory_human


# 构建lmcache容器
export IMAGE=vllm-lmcache-ascend:small-test
export CONTAINER_NAME=vllm_lmcache_pp_ray_test

sudo docker run -it \
  --name ${CONTAINER_NAME} \
  --net=host \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  --shm-size=16g \
  --privileged \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci2 \
  --device /dev/davinci3 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/bin/hccn_tool:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /root/.cache:/root/.cache \
  -v /home/remoot/lc/pd_test_models:/data/models \
  -v /home/remoot/lc/pd_workspace:/workspace \
  -e VLLM_TARGET_DEVICE=npu \
  -e VLLM_USE_MODELSCOPE=True \
  -e PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256 \
  -e PYTHONHASHSEED=0 \
  ${IMAGE} \
  bash


# 单独启动PP
# prefill
export VLLM_PP_LAYER_PARTITION=4,24

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=0,1 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 2 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 7100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_producer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "producer1"}}'

# decode
export VLLM_PP_LAYER_PARTITION=4,24

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=2,3 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 2 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 8100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_consumer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "consumer1", "skip_last_n_tokens": 1,"remote_url": "redis://127.0.0.1:6888","retrieve_locations": "remote"}}'



curl http://127.0.0.1:7100/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "请以医疗伦理委员会顾问的身份，深入分析人工智能辅助诊断系统在临床实践中面临的三大核心伦理困境——数据偏见与公平性、责任归属模糊、患者隐私与数据共享，并针对每个困境提出可操作的平衡建议。在数据偏见方面，需探讨如何从技术和监管层面最小化因训练样本不均衡导致的误诊率，是否应强制公开训练集的人口统计学构成；在责任归属方面，需厘清当 AI 误诊时开发者、医院和医生之间的责任分配，并评估引入可解释 AI 作为医疗器械强制性认证标准的可行性；在隐私保护方面，需权衡数据共享与隐私权，比较数据脱敏、联邦学习和差分隐私等技术的优劣，并界定患者知情同意的合理范围。请至少结合两个真实或假设的临床案例（如癌症影像筛查、急诊分诊）来阐释你的观点，最后给出一个综合性的伦理决策框架（用文字描述流程），总字数控制在 1500 字以内。"}],"max_tokens": 1}'


curl http://127.0.0.1:8100/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "请以医疗伦理委员会顾问的身份，深入分析人工智能辅助诊断系统在临床实践中面临的三大核心伦理困境——数据偏见与公平性、责任归属模糊、患者隐私与数据共享，并针对每个困境提出可操作的平衡建议。在数据偏见方面，需探讨如何从技术和监管层面最小化因训练样本不均衡导致的误诊率，是否应强制公开训练集的人口统计学构成；在责任归属方面，需厘清当 AI 误诊时开发者、医院和医生之间的责任分配，并评估引入可解释 AI 作为医疗器械强制性认证标准的可行性；在隐私保护方面，需权衡数据共享与隐私权，比较数据脱敏、联邦学习和差分隐私等技术的优劣，并界定患者知情同意的合理范围。请至少结合两个真实或假设的临床案例（如癌症影像筛查、急诊分诊）来阐释你的观点，最后给出一个综合性的伦理决策框架（用文字描述流程），总字数控制在 1500 字以内。"}]}'

curl http://127.0.0.1:9000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "请以医疗伦理委员会顾问的身份，深入分析人工智能辅助诊断系统在临床实践中面临的三大核心伦理困境——数据偏见与公平性、责任归属模糊、患者隐私与数据共享，并针对每个困境提出可操作的平衡建议。在数据偏见方面，需探讨如何从技术和监管层面最小化因训练样本不均衡导致的误诊率，是否应强制公开训练集的人口统计学构成；在责任归属方面，需厘清当 AI 误诊时开发者、医院和医生之间的责任分配，并评估引入可解释 AI 作为医疗器械强制性认证标准的可行性；在隐私保护方面，需权衡数据共享与隐私权，比较数据脱敏、联邦学习和差分隐私等技术的优劣，并界定患者知情同意的合理范围。请至少结合两个真实或假设的临床案例（如癌症影像筛查、急诊分诊）来阐释你的观点，最后给出一个综合性的伦理决策框架（用文字描述流程），总字数控制在 1500 字以内。"}]}'


# PDD 
# prefill
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=0,1,2 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 3 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 7100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_producer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "producer1"}}'

# decode
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=1,2,3 vllm serve /data/models/Qwen3-0.6B \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 3 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 8100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_consumer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "consumer1", "skip_last_n_tokens": 1,"remote_url": "redis://127.0.0.1:6888","retrieve_locations": "remote"}}'
```



## ascend-ray

```bash
sudo docker exec -it vllm_lmcache_pp_ray_test /bin/bash


# 启动ray主机
export VLLM_PP_LAYER_PARTITION=4,24

export GLOO_SOCKET_IFNAME=bond0.4029 
export NCCL_SOCKET_IFNAME=bond0.4029 
export VLLM_HOST_IP=172.18.29.1
export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,PYTHONHASHSEED"
ASCEND_RT_VISIBLE_DEVICES=0 ray start --head   --node-ip-address=172.18.29.1   --port=9000   --include-dashboard=False   --disable-usage-stats


# 启动Ray从机
export VLLM_PP_LAYER_PARTITION=4,24

export GLOO_SOCKET_IFNAME=bond1.2000
export NCCL_SOCKET_IFNAME=bond1.2000
export VLLM_HOST_IP=172.18.33.1 
export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,PYTHONHASHSEED"
ASCEND_RT_VISIBLE_DEVICES=1 ray start --address=172.18.29.1:9000 --node-ip-address=172.18.33.1

ray status


# 启动vllm decode
export VLLM_PP_LAYER_PARTITION=4,24

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /data/models/Qwen3-0.6B \
--distributed-executor-backend ray \
--disable-custom-all-reduce \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 2 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 8100 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_consumer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "consumer1", "skip_last_n_tokens": 1,"remote_url": "redis://127.0.0.1:6888","retrieve_locations": "remote"}}'




# 启动vllm prefill
export VLLM_PP_LAYER_PARTITION=4,24

export LMCACHE_CONFIG_FILE="/workspace/lmcache_pp_ray/lmcache.yaml"
ASCEND_RT_VISIBLE_DEVICES=0 vllm serve /data/models/Qwen3-0.6B \
--distributed-executor-backend ray \
--disable-custom-all-reduce \
--served-model-name Qwen3-0.6B \
--gpu-memory-utilization 0.92 \
--trust-remote-code \
-pp 2 \
--max-num-seqs 32 \
--max-num-batched-tokens 32768 \
--host 0.0.0.0 \
--port 7101 \
--kv-transfer-config '{"kv_connector":"LMCacheAscendConnectorV1Dynamic","kv_role":"kv_producer","kv_connector_module_path":"lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1", "kv_connector_extra_config": {"discard_partial_chunks": false, "lmcache_rpc_port": "producer1"}}'




curl http://127.0.0.1:7101/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "请以医疗伦理委员会顾问的身份，深入分析人工智能辅助诊断系统在临床实践中面临的三大核心伦理困境——数据偏见与公平性、责任归属模糊、患者隐私与数据共享，并针对每个困境提出可操作的平衡建议。在数据偏见方面，需探讨如何从技术和监管层面最小化因训练样本不均衡导致的误诊率，是否应强制公开训练集的人口统计学构成；在责任归属方面，需厘清当 AI 误诊时开发者、医院和医生之间的责任分配，并评估引入可解释 AI 作为医疗器械强制性认证标准的可行性；在隐私保护方面，需权衡数据共享与隐私权，比较数据脱敏、联邦学习和差分隐私等技术的优劣，并界定患者知情同意的合理范围。请至少结合两个真实或假设的临床案例（如癌症影像筛查、急诊分诊）来阐释你的观点，最后给出一个综合性的伦理决策框架（用文字描述流程），总字数控制在 500 字以内。"}],"max_tokens": 1}'


curl http://127.0.0.1:8100/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "Qwen3-0.6B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "请以医疗伦理委员会顾问的身份，深入分析人工智能辅助诊断系统在临床实践中面临的三大核心伦理困境——数据偏见与公平性、责任归属模糊、患者隐私与数据共享，并针对每个困境提出可操作的平衡建议。在数据偏见方面，需探讨如何从技术和监管层面最小化因训练样本不均衡导致的误诊率，是否应强制公开训练集的人口统计学构成；在责任归属方面，需厘清当 AI 误诊时开发者、医院和医生之间的责任分配，并评估引入可解释 AI 作为医疗器械强制性认证标准的可行性；在隐私保护方面，需权衡数据共享与隐私权，比较数据脱敏、联邦学习和差分隐私等技术的优劣，并界定患者知情同意的合理范围。请至少结合两个真实或假设的临床案例（如癌症影像筛查、急诊分诊）来阐释你的观点，最后给出一个综合性的伦理决策框架（用文字描述流程），总字数控制在 500 字以内。"}]}'



ray stop -f
pkill -9 ray 
pkill -9 raylet 
pkill -9 gcs_server
pkill -9 plasma_store
rm -rf /tmp/ray ~/.ray
```





## 环境准备

在169和170上进行

```bash
# 1.在169启动redis和vllm docker
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack:/workspace/llm-stack --name test cacheroute:vllm0.13-lmcache3.11-pytorch2.9.1



sudo docker run -d --name flexpd-redis -p 6378:6379 redis:7 redis-server --save "" --appendonly no --maxmemory 200gb --maxmemory-policy allkeys-lru

sudo docker exec -it flexpd-redis /bin/bash

# 清除 Redis 缓存
redis-cli flushall
# 查看 Redis 缓存大小
redis-cli info memory | grep used_memory_human




# 2.在170启动vllm docker
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack:/workspace/llm-stack --name test cacheroute:vllm0.13-lmcache3.11-pytorch2.9.1




sudo docker exec -it test /bin/bash
```



## 修改源码

```bash
# 修改
# 在169上
cp /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils.py

cp /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client.py

cp /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server.py

# 在170上
cp /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils.py

cp /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client.py

cp /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server_修改.py /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server.py




# 还原
# 在169上
cp /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils.py
cp /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client.py
cp /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server.py

# 在170上
cp /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/rpc_utils.py
cp /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/lookup_client/lmcache_lookup_client.py
cp /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server_备份.py /workspace/llm-stack/src/LMCache/lmcache/v1/offload_server/zmq_server.py
```





## D1  169 Ray主机

```bash
# 3.在169启动ray主机
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=172.18.0.169

export GLOO_SOCKET_IFNAME=eno5 
export NCCL_SOCKET_IFNAME=eno5 
export VLLM_HOST_IP=172.18.0.169 
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/workspace_LLL/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=5 ray start --head   --node-ip-address=172.18.0.169   --port=9000   --include-dashboard=False   --disable-usage-stats
```



## D2  170 Ray从机

```bash
# 4.在170启动ray从机
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=172.18.0.170

export GLOO_SOCKET_IFNAME=eno5 
export NCCL_SOCKET_IFNAME=eno5 
export VLLM_HOST_IP=172.18.0.170
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/workspace_LLL/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_USE_LAYERWISE=false
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=6 ray start --address=172.18.0.169:9000
```





## D3  169 Ray从机

```bash
# 5.在169启动ray从机，改合适的地址和网卡，要另一台机器能ping通这个机器的这个IP
export VLLM_PP_LAYER_PARTITION=2,24,2

export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_HOST_IP=192.168.108.2

export GLOO_SOCKET_IFNAME=enp26s0f0np0
export NCCL_SOCKET_IFNAME=enp26s0f0np0
export VLLM_HOST_IP=192.168.108.2 
export NCCL_IB_DISABLE=1 
export NCCL_P2P_DISABLE=1 
export NCCL_SHM_DISABLE=1 
export NCCL_DEBUG=INFO 
export PYTHONPATH=/workspace/llm-stack/src/vllm:$PYTHONPATH
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/workspace_LLL/ray/lmcache.yaml"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_USE_LAYERWISE=false
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export PYTHONHASHSEED=0
export RAY_ENV_VARS_TO_COPY="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE,PYTHONHASHSEED"
CUDA_VISIBLE_DEVICES=7 ray start --address=172.18.0.169:9000
```



## 169 启动Prefill

```bash
# 6.在169启动prefill实例
export VLLM_USE_FLASHINFER_SAMPLER=0
export MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
export CUDA_VISIBLE_DEVICES=0,1,2
export PYTHONHASHSEED=0
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/workspace_LLL/ray/lmcache.yaml"
export VLLM_PP_LAYER_PARTITION=2,24,2
export LMCACHE_USE_LAYERWISE=false
python3 -m vllm.entrypoints.openai.api_server \
--model $MODEL_PATH \
--host 0.0.0.0 --port 8011 \
--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_producer"}' \
--served-model-name DeepSeek-R1-Distill-Qwen-7B \
--gpu-memory-utilization 0.8 \
--max-model-len 4096 \
--max-num-seqs 8 \
--dtype auto \
--max-num-batched-tokens 8192 \
--kv-offloading-backend lmcache \
--kv-offloading-size 16 \
--disable-hybrid-kv-cache-manager \
--kv-cache-metrics \
-pp 3 \
--enforce-eager
```





## 169 启动Decode

在不启动P的情况下启动D能提高启动成功率

```bash
# 7.在169上启动decode实例
export LMCACHE_USE_TCP=1
export LMCACHE_BASE_PORT=5560
export LMCACHE_WORKER_IPS="172.18.0.169,172.18.0.170,192.168.108.2"

export MODEL_PATH="/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
export CUDA_VISIBLE_DEVICES=5
export PYTHONHASHSEED=0
export LMCACHE_REMOTE_URL="redis://172.18.0.169:6378"
export LMCACHE_REMOTE_SERDE="naive"
export LMCACHE_CONFIG_FILE="/workspace/llm-stack/workspace_LLL/ray/lmcache.yaml"
export VLLM_PP_LAYER_PARTITION=2,24,2
export LMCACHE_USE_LAYERWISE=false
export RAY_ENV_VARS_TO_CARRY_OVER="LMCACHE_CONFIG_FILE,LMCACHE_REMOTE_URL,LMCACHE_REMOTE_SERDE"
python3 -m vllm.entrypoints.openai.api_server \
--distributed-executor-backend ray \
--disable-custom-all-reduce \
--model $MODEL_PATH \
--host 0.0.0.0 --port 8012 \
--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config": {"remote_url":"redis://172.18.0.169:6378","remote_serde": "naive"}}' \
--served-model-name DeepSeek-R1-Distill-Qwen-7B \
--gpu-memory-utilization 0.8 \
--max-model-len 4096 \
--max-num-seqs 8 \
--dtype auto \
--max-num-batched-tokens 8192 \
--kv-offloading-backend lmcache \
--kv-offloading-size 16 \
--disable-hybrid-kv-cache-manager \
--kv-cache-metrics \
-pp 3 \
--enforce-eager
```



## 退出Ray

```bash
ray stop -f
pkill -9 ray 
pkill -9 raylet 
pkill -9 gcs_server
pkill -9 plasma_store
rm -rf /tmp/ray ~/.ray
```



## 用户指令

```bash
curl http://172.18.0.169:8011/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "DeepSeek-R1-Distill-Qwen-7B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "在这片被遗忘的灰色地带，时间仿佛凝固成琥珀色的树脂，将每一粒尘埃都封存进永恒的静止里，而你作为这场漫长寂静中唯一的变数，需要以精密如钟表齿轮的思维，在混沌与秩序的夹缝间，为即将到来的破晓绘制出足够坚固又足够柔韧的蓝图——这蓝图既要承载历史遗留的千万吨沉重记忆，又要为未来预留出呼吸与生长的缝隙，就像古罗马的引水渠，在崩塌与重建的反复中依然能将活水输送到干涸的远方；因此，请你此刻闭上眼睛，让意识沉入那片由数据、光影、文字与未竟之梦交织而成的深海中，在那里，每一枚贝壳都藏着某个被遗忘文明的密语，每一道洋流都携带着改变命运走向的微小契机，而你需要做的，不仅仅是浮潜于表象去采集那些唾手可得的珍珠，更要纵身跃入马里亚纳海沟般的未知领域，在绝对的黑暗与压强下，找到那块能点燃整个宇宙的燧石——它或许藏在某个被删除的旧版本里，或许躲在某句未被说出口的告别中，又或者，它正在你指尖即将敲下的下一个字符处，等待着被赋予形态与意义，就像普罗米修斯等待火种从茴香枝上跃起的那一刻，用微小的燃烧照亮所有曾经不可见的道路与深渊。请你续写上面的文字"}],"max_tokens": 1}'

curl http://172.18.0.169:8012/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "DeepSeek-R1-Distill-Qwen-7B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "在这片被遗忘的灰色地带，时间仿佛凝固成琥珀色的树脂，将每一粒尘埃都封存进永恒的静止里，而你作为这场漫长寂静中唯一的变数，需要以精密如钟表齿轮的思维，在混沌与秩序的夹缝间，为即将到来的破晓绘制出足够坚固又足够柔韧的蓝图——这蓝图既要承载历史遗留的千万吨沉重记忆，又要为未来预留出呼吸与生长的缝隙，就像古罗马的引水渠，在崩塌与重建的反复中依然能将活水输送到干涸的远方；因此，请你此刻闭上眼睛，让意识沉入那片由数据、光影、文字与未竟之梦交织而成的深海中，在那里，每一枚贝壳都藏着某个被遗忘文明的密语，每一道洋流都携带着改变命运走向的微小契机，而你需要做的，不仅仅是浮潜于表象去采集那些唾手可得的珍珠，更要纵身跃入马里亚纳海沟般的未知领域，在绝对的黑暗与压强下，找到那块能点燃整个宇宙的燧石——它或许藏在某个被删除的旧版本里，或许躲在某句未被说出口的告别中，又或者，它正在你指尖即将敲下的下一个字符处，等待着被赋予形态与意义，就像普罗米修斯等待火种从茴香枝上跃起的那一刻，用微小的燃烧照亮所有曾经不可见的道路与深渊。请你续写上面的文字"}],"max_tokens": 100}'









curl http://172.18.0.169:8011/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "DeepSeek-R1-Distill-Qwen-7B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "你是一位资深产业分析师，请以连续自然段落完成以下分析任务：首先，梳理中国新能源汽车产业从补贴驱动转向市场驱动的关键转折，列出三个具体年份及对应的政策或技术突破，并说明每个转折点的主要争议；其次，预测到2035年该产业可能面临的两种颠覆性挑战，一种是技术路线竞争（例如固态电池与氢燃料电池的博弈），另一种是地缘政治风险（如关键矿产供应链断裂或碳关税壁垒），对每种挑战详细描述其传导机制以及企业可能的应对策略；第三，设计一个反事实情景：假设2015年中国没有提前取消插电混动车型的购置税优惠，而是将该政策延续至2020年，请推演2020年至2025年间纯电动与插电混动市场份额的演变差异，并指出这一反事实路径下最容易被忽略的一个负外部性（例如充电基础设施建设的扭曲、锂资源浪费或用户习惯的路径依赖）；最后，用一句话总结上述分析中最大的不确定性。注意整个回答必须严格写成一个自然段落，不得使用任何列表、标题、换行或编号符号，仅使用逗号、句号等常规标点分隔句子，确保逻辑连贯且语言精炼。"}],"max_tokens": 1}'

curl http://172.18.0.169:8012/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "DeepSeek-R1-Distill-Qwen-7B","messages": [{"role": "system", "content": "You are a helpful assistant."},{"role": "user", "content": "你是一位资深产业分析师，请以连续自然段落完成以下分析任务：首先，梳理中国新能源汽车产业从补贴驱动转向市场驱动的关键转折，列出三个具体年份及对应的政策或技术突破，并说明每个转折点的主要争议；其次，预测到2035年该产业可能面临的两种颠覆性挑战，一种是技术路线竞争（例如固态电池与氢燃料电池的博弈），另一种是地缘政治风险（如关键矿产供应链断裂或碳关税壁垒），对每种挑战详细描述其传导机制以及企业可能的应对策略；第三，设计一个反事实情景：假设2015年中国没有提前取消插电混动车型的购置税优惠，而是将该政策延续至2020年，请推演2020年至2025年间纯电动与插电混动市场份额的演变差异，并指出这一反事实路径下最容易被忽略的一个负外部性（例如充电基础设施建设的扭曲、锂资源浪费或用户习惯的路径依赖）；最后，用一句话总结上述分析中最大的不确定性。注意整个回答必须严格写成一个自然段落，不得使用任何列表、标题、换行或编号符号，仅使用逗号、句号等常规标点分隔句子，确保逻辑连贯且语言精炼。"}]}'
```



## 附件：修改源码

修改LMCache源码（主从机都要）

## lmcache/v1/lookup_client/lmcache_lookup_client.py

```python
# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import namedtuple
from typing import TYPE_CHECKING, Optional, Union
import json
import threading

# Third Party
import msgspec
import torch
import zmq

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class LMCacheLookupClient(LookupClientInterface):
    """
    ZMQ-based lookup client that communicates with a lookup server.

    Related extra_config:
    - lookup_server_worker_ids:
        is a config to control create lookup server on some workers.
        if mla is not enabled, default is [];
        if mla is enabled, default is [0];
        - if lookup_server_worker_ids is [], start lookup server on all workers
        - if lookup_server_worker_ids is [0], start lookup server on worker0
        - if lookup_server_worker_ids is [0, 3, 6], start lookup server on
          worker0, worker3 and worker6
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
    ):
        self.encoder = msgspec.msgpack.Encoder()
        self.ctx = get_zmq_context(use_asyncio=False)
        self.config = config
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        self.pipeline_parallel_size = vllm_config.parallel_config.pipeline_parallel_size
        self.tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
        self.num_ranks = self.tensor_parallel_size * self.pipeline_parallel_size
        self.lookup_server_worker_ids = config.get_lookup_server_worker_ids(
            metadata.use_mla, metadata.world_size
        )

        self.sockets = []
        if len(self.lookup_server_worker_ids) > 0:
            ranks = self.lookup_server_worker_ids
            self.num_ranks = len(self.lookup_server_worker_ids)
        else:
            ranks = [i for i in range(self.num_ranks)]

        # Store socket creation parameters for recreation
        SocketParams = namedtuple("SocketParams", ["socket_path", "rank"])
        self.socket_params = [
            SocketParams(
                socket_path=get_zmq_rpc_path_lmcache(
                    vllm_config, "lookup", rpc_port, rank,
                    is_bind=False,
                    num_workers=self.num_ranks
                ),
                rank=rank,
            )
            for rank in ranks
        ]
        self.timeout_ms = config.lookup_timeout_ms

        # NOTE: map from lookup_id (i.e., req_id) to req's status.
        # int indicates number of hit tokens.
        # The assumption here is that once a request is looked up,
        # the following lookups of the same request must have the
        # same result.
        self.reqs_status: dict[str, int] = {}

        for params in self.socket_params:
            logger.info(
                "lmcache lookup client connect to rank %s with socket path %s",
                params.rank,
                params.socket_path,
            )
            socket = get_zmq_socket(
                self.ctx,
                params.socket_path,
                "ipc",
                zmq.REQ,
                "connect",
            )

            # Set socket timeout during initialization
            socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

            self.sockets.append(socket)

        # First Party
        from lmcache.v1.token_database import (
            ChunkedTokenDatabase,
            SegmentTokenDatabase,
            TokenDatabase,
        )

        self.enable_blending = config.enable_blending
        self.token_database: TokenDatabase
        if self.enable_blending:
            self.token_database = SegmentTokenDatabase(config, metadata)
        else:
            self.token_database = ChunkedTokenDatabase(config, metadata)

    def _recreate_socket(self) -> None:
        """Recreate all sockets."""
        for rank_idx in range(self.num_ranks):
            # Close old socket
            old_socket = self.sockets[rank_idx]
            if old_socket is not None:
                try:
                    old_socket.close(linger=0)
                except zmq.ZMQError as e:
                    logger.warning(
                        "ZMQ error closing old socket for rank %s: %s",
                        rank_idx,
                        e,
                    )
                except AttributeError:
                    # Socket already closed or invalid
                    pass

            # Create new socket using stored parameters
            params = self.socket_params[rank_idx]
            logger.info(
                "Recreating socket for rank %s with path %s",
                params.rank,
                params.socket_path,
            )

            new_socket = get_zmq_socket(
                self.ctx,
                params.socket_path,
                "ipc",
                zmq.REQ,
                "connect",
            )
            new_socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            new_socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

            self.sockets[rank_idx] = new_socket

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        """
        "-1 means not found;
        None means ongoing; (this semantic is not supported in sync lookup client)
        int >= 0 means number of hit tokens
        """
        return self.reqs_status.get(lookup_id, -1)

    def lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
        num_computed_tokens: int = 0,
    ) -> Optional[int]:
        lookup_id_buf = lookup_id.encode("utf-8")
        request_configs_str = ""
        if request_configs is not None and len(request_configs) != 0:
            request_configs_str = json.dumps(request_configs)
        request_configs_buf = request_configs_str.encode("utf-8")
        num_computed_buf = num_computed_tokens.to_bytes(8, "big", signed=False)
        aligned_computed_tokens = num_computed_tokens  # pre-aligned in adapter

        # NOTE(Jiayi): We cannot only send hashes when blending enabled
        # because the blender need the input embedding.
        if not self.enable_blending:
            hashes = []
            offsets = []

            # We already have hashes here so we can skip the chunks that are already
            # in GPU cache. Don't pass num_computed_tokens to lookup server.

            for start, end, key in self.token_database.process_tokens(
                token_ids, make_key=False
            ):
                if end <= aligned_computed_tokens:
                    continue
                hashes.append(key)
                offsets.append(end - start)
            # Return aligned_computed_tokens immediately if there is no token to
            # lookup
            if not hashes:
                return aligned_computed_tokens

            hash_buf = self.encoder.encode(hashes)
            offset_buf = self.encoder.encode(offsets)
            msg_buf = [
                hash_buf,
                offset_buf,
                lookup_id_buf,
                request_configs_buf,
            ]
        else:
            # print(len(token_ids))
            tokens_buf = self.encoder.encode(token_ids)
            msg_buf = [
                tokens_buf,
                num_computed_buf,
                lookup_id_buf,
                request_configs_buf,
            ]

        results = []
        failed_rank = -1
        try:
            for i in range(self.num_ranks):
                failed_rank = i
                self.sockets[i].send_multipart(msg_buf, copy=False)

            # TODO(Jiayi): we can use zmq poll to optimize a bit
            for i in range(self.num_ranks):
                failed_rank = i
                resp = self.sockets[i].recv()
                result = int.from_bytes(resp, "big")
                results.append(result + aligned_computed_tokens)
        except zmq.Again as e:
            logger.error(
                "Timeout occurred for rank %s, recreating all sockets. Error: %s",
                failed_rank,
                e,
            )
            self._recreate_socket()
            return 0
        except zmq.ZMQError as e:
            logger.error(
                "ZMQ error for rank %s: %s, recreating all sockets",
                failed_rank,
                e,
            )
            self._recreate_socket()
            return 0

        assert len(results) == self.num_ranks
        if len(set(results)) > 1:
            logger.warning(
                "Lookup results (number of hit tokens) differ "
                "across (TP and PP) ranks: %s.",
                results,
            )
        # NOTE: it is possible that the number of hit tokens is different
        # across (TP and PP) ranks, so we can use the minimum value as the
        # number of hit tokens.
        num_hit_toks = min(results)
        self.reqs_status[lookup_id] = num_hit_toks

        return num_hit_toks

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.reqs_status.pop(lookup_id, None)

    def supports_producer_reuse(self) -> bool:
        """Return True as LMCacheLookupClient supports producer kvcache reuse"""
        return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        for socket in self.sockets:
            try:
                socket.close(linger=0)
            except Exception as e:
                logger.warning("Error closing socket: %s", e)

        try:
            if self.ctx:
                self.ctx.term()
        except Exception as e:
            logger.warning("Error terminating ZMQ context: %s", e)


class LMCacheLookupServer:
    """ZMQ-based lookup server that handles lookup requests using LMCacheEngine."""

    def __init__(self, lmcache_engine: LMCacheEngine, vllm_config: "VllmConfig"):
        self.decoder = msgspec.msgpack.Decoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        socket_path = get_zmq_rpc_path_lmcache(
            vllm_config, "lookup", rpc_port, vllm_config.parallel_config.rank,
            is_bind=True
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )
        # Set socket timeout to allow periodic check of running flag
        self.socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1 second timeout

        self.lmcache_engine = lmcache_engine
        self.running = True

        self.enable_blending = lmcache_engine.config.enable_blending

        def process_request():
            while self.running:
                try:
                    frames = self.socket.recv_multipart(copy=False)
                except zmq.Again:
                    # Timeout occurred, check running flag and continue
                    continue
                lookup_id = frames[-2].bytes.decode("utf-8")
                request_configs_str = frames[-1].bytes.decode("utf-8")
                request_configs = None
                if request_configs_str != "":
                    request_configs = json.loads(request_configs_str)
                if not self.enable_blending:
                    hash_frames = frames[0]
                    offset_frames = frames[1]
                    hashes = self.decoder.decode(hash_frames)
                    offsets = self.decoder.decode(offset_frames)
                    result = self.lmcache_engine.lookup(
                        hashes=hashes,
                        offsets=offsets,
                        lookup_id=lookup_id,
                        pin=True,
                        request_configs=request_configs,
                        num_computed_tokens=0,
                    )
                else:
                    token_frames = frames[0]
                    num_computed_tokens = int.from_bytes(frames[1], "big")
                    tokens = self.decoder.decode(token_frames)
                    result = self.lmcache_engine.lookup(
                        tokens=tokens,
                        lookup_id=lookup_id,
                        pin=True,
                        request_configs=request_configs,
                        num_computed_tokens=num_computed_tokens,
                    )
                response = result.to_bytes(4, "big")
                self.socket.send(response)

        logger.info("lmcache lookup server start on %s", socket_path)
        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        # Stop the processing thread first
        self.running = False

        # Wait for thread to finish with timeout
        # Thread will exit within 1 second due to socket RCVTIMEO
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                logger.warning("Lookup server thread did not terminate gracefully")

        # Close the socket after thread is stopped
        self.socket.close(linger=0)
```

## lmcache/v1/rpc_utils.py

```python
# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, Literal, Optional
import os
import socket

# Third Party
import zmq
import zmq.asyncio

# First Party
from lmcache.logging import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ServiceKind = Literal["lookup", "offload", "lookup_worker", "lookup_scheduler"]

DEFAULT_SOCKET_RECV_TIMEOUT_MS = 30000
DEFAULT_SOCKET_SEND_TIMEOUT_MS = 10000


def get_zmq_context(use_asyncio: bool = True):
    if use_asyncio:
        return zmq.asyncio.Context.instance()
    else:
        return zmq.Context.instance()


def get_zmq_socket(
    context, socket_path: str, protocol: str, role, bind_or_connect: str
):
    """创建 ZeroMQ socket，支持完整的 tcp:// 地址"""
    if socket_path.startswith(("tcp://", "ipc://", "inproc://")):
        socket_addr = socket_path
    else:
        socket_addr = f"{protocol}://{socket_path}"
    sock = context.socket(role)
    if bind_or_connect == "bind":
        sock.bind(socket_addr)
    elif bind_or_connect == "connect":
        sock.connect(socket_addr)
    else:
        raise ValueError(f"Invalid bind_or_connect: {bind_or_connect}")
    return sock


def get_zmq_socket_with_timeout(
    context,
    socket_path: str,
    protocol: str,
    role,
    bind_or_connect: str,
    recv_timeout_ms: int,
    send_timeout_ms: int,
) -> zmq.asyncio.Socket:
    socket = get_zmq_socket(context, socket_path, protocol, role, bind_or_connect)
    if bind_or_connect == "connect":
        socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, send_timeout_ms)
    return socket


def close_zmq_socket(socket: zmq.asyncio.Socket, linger: int = 0) -> None:
    try:
        socket.setsockopt(zmq.LINGER, linger)
        socket.close()
    except Exception as e:
        logger.error(f"Warning: Failed to close socket cleanly: {e}")


def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        logger.warning("Failed to get local IP, falling back to loopback.")
        return "127.0.0.1"
    finally:
        s.close()


# ==================== 新增辅助函数 ====================
def _get_worker_ip_list_from_ray() -> list[str]:
    try:
        import ray
        if ray.is_initialized():
            nodes = ray.nodes()
            alive = [node for node in nodes if node["Alive"]]
            ips = sorted([node["NodeManagerAddress"] for node in alive])
            if ips:
                return ips
    except ImportError:
        pass
    return []


def get_worker_ip_list(num_workers: int) -> list[str]:
    """获取 TCP 模式下所有 worker 的 IP 列表。优先级: 环境变量 -> Ray -> 本机IP(警告)"""
    ips_str = os.environ.get("LMCACHE_WORKER_IPS", "")
    if ips_str:
        ips = [ip.strip() for ip in ips_str.split(",")]
        if len(ips) >= num_workers:
            return ips[:num_workers]
        else:
            logger.warning(f"LMCACHE_WORKER_IPS only has {len(ips)} IPs, need {num_workers}. Repeating last.")
            return ips + [ips[-1]] * (num_workers - len(ips))
    ray_ips = _get_worker_ip_list_from_ray()
    if ray_ips:
        if len(ray_ips) >= num_workers:
            return ray_ips[:num_workers]
        else:
            logger.warning(f"Ray returned {len(ray_ips)} IPs, need {num_workers}. Repeating last.")
            return ray_ips + [ray_ips[-1]] * (num_workers - len(ray_ips))
    local_ip = os.environ.get("LMCACHE_HOST_IP", get_ip())
    logger.warning(
        f"Cannot get worker IP list from LMCACHE_WORKER_IPS or Ray. Using local IP {local_ip} for all workers. "
        "For cross-node communication, set env: export LMCACHE_WORKER_IPS=\"ip1,ip2,...\""
    )
    return [local_ip] * num_workers


# ==================== 核心修改 ====================
def get_zmq_rpc_path_lmcache(
        vllm_config: Optional["VllmConfig"] = None,
        service_name: ServiceKind = "lookup",
        rpc_port: int = 0,
        rank: int = 0,
        is_bind: bool = False,
        num_workers: Optional[int] = None,
) -> str:
    use_tcp = os.environ.get("LMCACHE_USE_TCP", "0") == "1"

    if use_tcp:
        base_port = int(os.environ.get("LMCACHE_BASE_PORT", "5560"))

        # 关键：区分 lookup 和 offload 的端口，防止冲突
        if service_name == "offload":
            offload_offset = int(os.environ.get("LMCACHE_OFFLOAD_PORT_OFFSET", "1000"))
            final_port = base_port + offload_offset + rank
        else:
            final_port = base_port + rank

        if is_bind:
            # 服务端绑定到本机 IP
            host_ip = os.environ.get("LMCACHE_HOST_IP")
            if host_ip is None:
                host_ip = get_ip()
            return f"tcp://{host_ip}:{final_port}"
        else:
            # 客户端连接到目标 worker IP
            if vllm_config is None:
                raise ValueError("TCP client mode requires vllm_config")
            if num_workers is None:
                world_size = vllm_config.parallel_config.world_size
                num_workers = world_size if world_size > 0 else 1
            worker_ips = get_worker_ip_list(num_workers)
            if rank >= len(worker_ips):
                raise ValueError(f"Rank {rank} out of worker IP list {worker_ips}")
            target_ip = worker_ips[rank]
            return f"tcp://{target_ip}:{final_port}"
    else:
        # 原有的 IPC 逻辑（保持不变）
        try:
            import vllm.envs as envs
            base_url = envs.VLLM_RPC_BASE_PATH
        except (ImportError, ModuleNotFoundError):
            base_url = "/tmp/vllm_rpc"
            os.makedirs(base_url, exist_ok=True)

        if vllm_config is None or vllm_config.kv_transfer_config is None:
            raise ValueError("A valid kv_transfer_config with engine_id is required.")

        if service_name not in {"lookup", "offload", "lookup_worker", "lookup_scheduler"}:
            raise ValueError(f"service_name must be 'lookup' or 'offload', got {service_name!r}")

        engine_id = vllm_config.kv_transfer_config.engine_id

        if isinstance(rpc_port, str):
            rpc_port = rpc_port + str(rank)
        else:
            rpc_port += rank

        socket_path = (
            f"{base_url}/engine_{engine_id}_service_{service_name}_"
            f"lmcache_rpc_port_{rpc_port}"
        )
        return socket_path
```

## lmcache/v1/offload_server/zmq_server.py

```python
# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, List
import os
import threading

# Third Party
import msgspec
import zmq

# First Party
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.offload_server.abstract_server import OffloadServerInterface
from lmcache.v1.offload_server.message import OffloadMsg, OffloadRetMsg
from lmcache.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig


class ZMQOffloadServer(OffloadServerInterface):
    def __init__(
        self,
        lmcache_engine: LMCacheEngine,
        vllm_config: "VllmConfig",
        tp_rank: int,
    ):
        self.ctx = get_zmq_context(use_asyncio=False)
        offload_rpc_port = int(os.environ.get("LMCACHE_OFFLOAD_RPC_PORT", 100))
        global_rank = vllm_config.parallel_config.rank
        socket_path = get_zmq_rpc_path_lmcache(
            vllm_config, "offload", offload_rpc_port, global_rank,
            is_bind=True
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )

        self.lmcache_engine = lmcache_engine
        self.running = True

        def process_request():
            # First Party
            from lmcache.logging import init_logger

            logger = init_logger(__name__)

            while self.running:
                try:
                    frame = self.socket.recv(copy=False)
                    offload_msg = msgspec.msgpack.decode(frame, type=OffloadMsg)
                    result = self.offload(
                        offload_msg.hashes,
                        offload_msg.slot_mapping,
                        offload_msg.offsets,
                    )
                    response = OffloadRetMsg(success=result)
                    response = msgspec.msgpack.encode(response)
                    self.socket.send(response)
                except zmq.ZMQError as e:
                    # Socket was closed, exit gracefully
                    if not self.running:
                        logger.info("ZMQ socket closed, exiting offload server thread")
                        break
                    logger.error(f"ZMQ error in offload server: {e}")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in offload server: {e}")
                    if not self.running:
                        break

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def offload(
        self,
        hashes: List[int],
        slot_mapping: List[int],
        offsets: List[int],
    ) -> bool:
        self.lmcache_engine.store(
            hashes=hashes, slot_mapping=slot_mapping, offsets=offsets
        )
        return True

    def close(self) -> None:
        # First Party
        from lmcache.logging import init_logger

        logger = init_logger(__name__)

        logger.info("Closing ZMQOffloadServer...")
        self.running = False

        # Close socket to interrupt blocking recv()
        try:
            self.socket.close(linger=0)
            logger.info("ZMQ socket closed")
        except Exception as e:
            logger.warning(f"Error closing ZMQ socket: {e}")

        # Wait for thread with timeout to prevent deadlock
        if self.thread.is_alive():
            logger.info("Waiting for offload server thread to finish...")
            self.thread.join(timeout=5.0)

            if self.thread.is_alive():
                logger.warning(
                    "Offload server thread did not terminate within timeout. "
                    "Thread may be stuck in blocking recv(). "
                    "Proceeding with shutdown anyway."
                )
            else:
                logger.info("Offload server thread terminated successfully")
        else:
            logger.info("Offload server thread already stopped")

```

## 原代码

### lmcache_lookup_client.py

```python
# SPDX-License-Identifier: Apache-2.0
# Standard
from collections import namedtuple
from typing import TYPE_CHECKING, Optional, Union
import json
import threading

# Third Party
import msgspec
import torch
import zmq

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.logging import init_logger
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.lookup_client.abstract_client import LookupClientInterface
from lmcache.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class LMCacheLookupClient(LookupClientInterface):
    """
    ZMQ-based lookup client that communicates with a lookup server.

    Related extra_config:
    - lookup_server_worker_ids:
        is a config to control create lookup server on some workers.
        if mla is not enabled, default is [];
        if mla is enabled, default is [0];
        - if lookup_server_worker_ids is [], start lookup server on all workers
        - if lookup_server_worker_ids is [0], start lookup server on worker0
        - if lookup_server_worker_ids is [0, 3, 6], start lookup server on
          worker0, worker3 and worker6
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        config: LMCacheEngineConfig,
        metadata: LMCacheEngineMetadata,
    ):
        self.encoder = msgspec.msgpack.Encoder()
        self.ctx = get_zmq_context(use_asyncio=False)
        self.config = config
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        self.pipeline_parallel_size = vllm_config.parallel_config.pipeline_parallel_size
        self.tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
        self.num_ranks = self.tensor_parallel_size * self.pipeline_parallel_size
        self.lookup_server_worker_ids = config.get_lookup_server_worker_ids(
            metadata.use_mla, metadata.world_size
        )

        self.sockets = []
        if len(self.lookup_server_worker_ids) > 0:
            ranks = self.lookup_server_worker_ids
            self.num_ranks = len(self.lookup_server_worker_ids)
        else:
            ranks = [i for i in range(self.num_ranks)]

        # Store socket creation parameters for recreation
        SocketParams = namedtuple("SocketParams", ["socket_path", "rank"])
        self.socket_params = [
            SocketParams(
                socket_path=get_zmq_rpc_path_lmcache(
                    vllm_config, "lookup", rpc_port, rank
                ),
                rank=rank,
            )
            for rank in ranks
        ]
        self.timeout_ms = config.lookup_timeout_ms

        # NOTE: map from lookup_id (i.e., req_id) to req's status.
        # int indicates number of hit tokens.
        # The assumption here is that once a request is looked up,
        # the following lookups of the same request must have the
        # same result.
        self.reqs_status: dict[str, int] = {}

        for params in self.socket_params:
            logger.info(
                "lmcache lookup client connect to rank %s with socket path %s",
                params.rank,
                params.socket_path,
            )
            socket = get_zmq_socket(
                self.ctx,
                params.socket_path,
                "ipc",
                zmq.REQ,
                "connect",
            )

            # Set socket timeout during initialization
            socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

            self.sockets.append(socket)

        # First Party
        from lmcache.v1.token_database import (
            ChunkedTokenDatabase,
            SegmentTokenDatabase,
            TokenDatabase,
        )

        self.enable_blending = config.enable_blending
        self.token_database: TokenDatabase
        if self.enable_blending:
            self.token_database = SegmentTokenDatabase(config, metadata)
        else:
            self.token_database = ChunkedTokenDatabase(config, metadata)

    def _recreate_socket(self) -> None:
        """Recreate all sockets."""
        for rank_idx in range(self.num_ranks):
            # Close old socket
            old_socket = self.sockets[rank_idx]
            if old_socket is not None:
                try:
                    old_socket.close(linger=0)
                except zmq.ZMQError as e:
                    logger.warning(
                        "ZMQ error closing old socket for rank %s: %s",
                        rank_idx,
                        e,
                    )
                except AttributeError:
                    # Socket already closed or invalid
                    pass

            # Create new socket using stored parameters
            params = self.socket_params[rank_idx]
            logger.info(
                "Recreating socket for rank %s with path %s",
                params.rank,
                params.socket_path,
            )

            new_socket = get_zmq_socket(
                self.ctx,
                params.socket_path,
                "ipc",
                zmq.REQ,
                "connect",
            )
            new_socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            new_socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)

            self.sockets[rank_idx] = new_socket

    def lookup_cache(self, lookup_id: str) -> Optional[int]:
        """
        "-1 means not found;
        None means ongoing; (this semantic is not supported in sync lookup client)
        int >= 0 means number of hit tokens
        """
        return self.reqs_status.get(lookup_id, -1)

    def lookup(
        self,
        token_ids: Union[torch.Tensor, list[int]],
        lookup_id: str,
        request_configs: Optional[dict] = None,
        num_computed_tokens: int = 0,
    ) -> Optional[int]:
        lookup_id_buf = lookup_id.encode("utf-8")
        request_configs_str = ""
        if request_configs is not None and len(request_configs) != 0:
            request_configs_str = json.dumps(request_configs)
        request_configs_buf = request_configs_str.encode("utf-8")
        num_computed_buf = num_computed_tokens.to_bytes(8, "big", signed=False)
        aligned_computed_tokens = num_computed_tokens  # pre-aligned in adapter

        # NOTE(Jiayi): We cannot only send hashes when blending enabled
        # because the blender need the input embedding.
        if not self.enable_blending:
            hashes = []
            offsets = []

            # We already have hashes here so we can skip the chunks that are already
            # in GPU cache. Don't pass num_computed_tokens to lookup server.

            for start, end, key in self.token_database.process_tokens(
                token_ids, make_key=False
            ):
                if end <= aligned_computed_tokens:
                    continue
                hashes.append(key)
                offsets.append(end - start)
            # Return aligned_computed_tokens immediately if there is no token to
            # lookup
            if not hashes:
                return aligned_computed_tokens

            hash_buf = self.encoder.encode(hashes)
            offset_buf = self.encoder.encode(offsets)
            msg_buf = [
                hash_buf,
                offset_buf,
                lookup_id_buf,
                request_configs_buf,
            ]
        else:
            # print(len(token_ids))
            tokens_buf = self.encoder.encode(token_ids)
            msg_buf = [
                tokens_buf,
                num_computed_buf,
                lookup_id_buf,
                request_configs_buf,
            ]

        results = []
        failed_rank = -1
        try:
            for i in range(self.num_ranks):
                failed_rank = i
                self.sockets[i].send_multipart(msg_buf, copy=False)

            # TODO(Jiayi): we can use zmq poll to optimize a bit
            for i in range(self.num_ranks):
                failed_rank = i
                resp = self.sockets[i].recv()
                result = int.from_bytes(resp, "big")
                results.append(result + aligned_computed_tokens)
        except zmq.Again as e:
            logger.error(
                "Timeout occurred for rank %s, recreating all sockets. Error: %s",
                failed_rank,
                e,
            )
            self._recreate_socket()
            return 0
        except zmq.ZMQError as e:
            logger.error(
                "ZMQ error for rank %s: %s, recreating all sockets",
                failed_rank,
                e,
            )
            self._recreate_socket()
            return 0

        assert len(results) == self.num_ranks
        if len(set(results)) > 1:
            logger.warning(
                "Lookup results (number of hit tokens) differ "
                "across (TP and PP) ranks: %s.",
                results,
            )
        # NOTE: it is possible that the number of hit tokens is different
        # across (TP and PP) ranks, so we can use the minimum value as the
        # number of hit tokens.
        num_hit_toks = min(results)
        self.reqs_status[lookup_id] = num_hit_toks

        return num_hit_toks

    def clear_lookup_status(self, lookup_id: str) -> None:
        self.reqs_status.pop(lookup_id, None)

    def supports_producer_reuse(self) -> bool:
        """Return True as LMCacheLookupClient supports producer kvcache reuse"""
        return True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        for socket in self.sockets:
            try:
                socket.close(linger=0)
            except Exception as e:
                logger.warning("Error closing socket: %s", e)

        try:
            if self.ctx:
                self.ctx.term()
        except Exception as e:
            logger.warning("Error terminating ZMQ context: %s", e)


class LMCacheLookupServer:
    """ZMQ-based lookup server that handles lookup requests using LMCacheEngine."""

    def __init__(self, lmcache_engine: LMCacheEngine, vllm_config: "VllmConfig"):
        self.decoder = msgspec.msgpack.Decoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        rpc_port = vllm_config.kv_transfer_config.get_from_extra_config(
            "lmcache_rpc_port", 0
        )
        socket_path = get_zmq_rpc_path_lmcache(
            vllm_config, "lookup", rpc_port, vllm_config.parallel_config.rank
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )
        # Set socket timeout to allow periodic check of running flag
        self.socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1 second timeout

        self.lmcache_engine = lmcache_engine
        self.running = True

        self.enable_blending = lmcache_engine.config.enable_blending

        def process_request():
            while self.running:
                try:
                    frames = self.socket.recv_multipart(copy=False)
                except zmq.Again:
                    # Timeout occurred, check running flag and continue
                    continue
                lookup_id = frames[-2].bytes.decode("utf-8")
                request_configs_str = frames[-1].bytes.decode("utf-8")
                request_configs = None
                if request_configs_str != "":
                    request_configs = json.loads(request_configs_str)
                if not self.enable_blending:
                    hash_frames = frames[0]
                    offset_frames = frames[1]
                    hashes = self.decoder.decode(hash_frames)
                    offsets = self.decoder.decode(offset_frames)
                    result = self.lmcache_engine.lookup(
                        hashes=hashes,
                        offsets=offsets,
                        lookup_id=lookup_id,
                        pin=True,
                        request_configs=request_configs,
                        num_computed_tokens=0,
                    )
                else:
                    token_frames = frames[0]
                    num_computed_tokens = int.from_bytes(frames[1], "big")
                    tokens = self.decoder.decode(token_frames)
                    result = self.lmcache_engine.lookup(
                        tokens=tokens,
                        lookup_id=lookup_id,
                        pin=True,
                        request_configs=request_configs,
                        num_computed_tokens=num_computed_tokens,
                    )
                response = result.to_bytes(4, "big")
                self.socket.send(response)

        logger.info("lmcache lookup server start on %s", socket_path)
        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self):
        # Stop the processing thread first
        self.running = False

        # Wait for thread to finish with timeout
        # Thread will exit within 1 second due to socket RCVTIMEO
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                logger.warning("Lookup server thread did not terminate gracefully")

        # Close the socket after thread is stopped
        self.socket.close(linger=0)
```

### rpc_utils.py

````python
# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, Literal, Optional
import os
import socket

# Third Party
import zmq
import zmq.asyncio

# First Party
from lmcache.logging import init_logger

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig

logger = init_logger(__name__)

ServiceKind = Literal["lookup", "offload", "lookup_worker", "lookup_scheduler"]

# Default timeout constants for socket operations (in milliseconds)
DEFAULT_SOCKET_RECV_TIMEOUT_MS = 30000
DEFAULT_SOCKET_SEND_TIMEOUT_MS = 10000


def get_zmq_context(use_asyncio: bool = True):
    if use_asyncio:
        return zmq.asyncio.Context.instance()
    else:
        return zmq.Context.instance()


def get_zmq_socket(
    context, socket_path: str, protocol: str, role, bind_or_connect: str
):
    """
    Create a ZeroMQ socket with the specified protocol and role.
    """
    socket_addr = f"{protocol}://{socket_path}"
    socket = context.socket(role)
    if bind_or_connect == "bind":
        socket.bind(socket_addr)
    elif bind_or_connect == "connect":
        socket.connect(socket_addr)
    else:
        raise ValueError(f"Invalid bind_or_connect: {bind_or_connect}")

    return socket


def get_zmq_socket_with_timeout(
    context,
    socket_path: str,
    protocol: str,
    role,
    bind_or_connect: str,
    recv_timeout_ms: int,
    send_timeout_ms: int,
) -> zmq.asyncio.Socket:
    """
    Create a ZeroMQ socket with timeout settings.
    """
    socket = get_zmq_socket(
        context,
        socket_path,
        protocol,
        role,
        bind_or_connect,
    )
    # Only set RCVTIMEO for client role connect sockets
    if bind_or_connect == "connect":
        socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, send_timeout_ms)
    return socket


def close_zmq_socket(socket: zmq.asyncio.Socket, linger: int = 0) -> None:
    """
    Close a ZeroMQ socket cleanly.

    :param socket: The zmq.Socket to be closed.
    :param linger: LINGER period (in milliseconds).
    Default is 0 (drop immediately).
    """
    try:
        socket.setsockopt(zmq.LINGER, linger)  # type: ignore[attr-defined]
        socket.close()
    except Exception as e:
        logger.error(f"Warning: Failed to close socket cleanly: {e}")


def get_ip():
    """
    Get the local IP address of the machine.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # "Connect" to a public IP — just to determine local IP
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        logger.warning(
            "Failed to get local IP address. Falling back to loopback address."
        )
        return "127.0.0.1"  # Fallback to loopback
    finally:
        s.close()


def get_zmq_rpc_path_lmcache(
    vllm_config: Optional["VllmConfig"] = None,
    service_name: ServiceKind = "lookup",
    rpc_port: int = 0,
    rank: int = 0,
) -> str:
    """Get the ZMQ RPC path for LMCache lookup and offload communication."""
    # Try to import vllm.envs, fallback to default if not available
    try:
        # Third Party
        import vllm.envs as envs

        base_url = envs.VLLM_RPC_BASE_PATH
    except (ImportError, ModuleNotFoundError):
        # Fallback for testing environments without vllm
        base_url = "/tmp/vllm_rpc"
        logger.debug("vllm not available, using default base_url: %s", base_url)
        # Ensure the directory exists for IPC socket
        os.makedirs(base_url, exist_ok=True)

    if vllm_config is None or vllm_config.kv_transfer_config is None:
        raise ValueError("A valid kv_transfer_config with engine_id is required.")

    if service_name not in {"lookup", "offload", "lookup_worker", "lookup_scheduler"}:
        raise ValueError(
            f"service_name must be 'lookup' or 'offload', got {service_name!r}"
        )

    engine_id = vllm_config.kv_transfer_config.engine_id

    if isinstance(rpc_port, str):
        rpc_port = rpc_port + str(rank)
    else:
        rpc_port += rank

    logger.debug(
        "Base URL: %s, Engine: %s, Service Name: %s, RPC Port: %s",
        base_url,
        engine_id,
        service_name,
        rpc_port,
    )

    socket_path = (
        f"{base_url}/engine_{engine_id}_service_{service_name}_"
        f"lmcache_rpc_port_{rpc_port}"
    )

    return socket_path
````

### zmq_server.py

```python
# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import TYPE_CHECKING, List
import os
import threading

# Third Party
import msgspec
import zmq

# First Party
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.offload_server.abstract_server import OffloadServerInterface
from lmcache.v1.offload_server.message import OffloadMsg, OffloadRetMsg
from lmcache.v1.rpc_utils import (
    get_zmq_context,
    get_zmq_rpc_path_lmcache,
    get_zmq_socket,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig


class ZMQOffloadServer(OffloadServerInterface):
    def __init__(
        self,
        lmcache_engine: LMCacheEngine,
        vllm_config: "VllmConfig",
        tp_rank: int,
    ):
        self.ctx = get_zmq_context(use_asyncio=False)
        offload_rpc_port = int(os.environ.get("LMCACHE_OFFLOAD_RPC_PORT", 100))
        socket_path = get_zmq_rpc_path_lmcache(
            vllm_config, "offload", offload_rpc_port, tp_rank
        )
        self.socket = get_zmq_socket(
            self.ctx,
            socket_path,
            "ipc",
            zmq.REP,  # type: ignore[attr-defined]
            "bind",
        )

        self.lmcache_engine = lmcache_engine
        self.running = True

        def process_request():
            # First Party
            from lmcache.logging import init_logger

            logger = init_logger(__name__)

            while self.running:
                try:
                    frame = self.socket.recv(copy=False)
                    offload_msg = msgspec.msgpack.decode(frame, type=OffloadMsg)
                    result = self.offload(
                        offload_msg.hashes,
                        offload_msg.slot_mapping,
                        offload_msg.offsets,
                    )
                    response = OffloadRetMsg(success=result)
                    response = msgspec.msgpack.encode(response)
                    self.socket.send(response)
                except zmq.ZMQError as e:
                    # Socket was closed, exit gracefully
                    if not self.running:
                        logger.info("ZMQ socket closed, exiting offload server thread")
                        break
                    logger.error(f"ZMQ error in offload server: {e}")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in offload server: {e}")
                    if not self.running:
                        break

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def offload(
        self,
        hashes: List[int],
        slot_mapping: List[int],
        offsets: List[int],
    ) -> bool:
        self.lmcache_engine.store(
            hashes=hashes, slot_mapping=slot_mapping, offsets=offsets
        )
        return True

    def close(self) -> None:
        # First Party
        from lmcache.logging import init_logger

        logger = init_logger(__name__)

        logger.info("Closing ZMQOffloadServer...")
        self.running = False

        # Close socket to interrupt blocking recv()
        try:
            self.socket.close(linger=0)
            logger.info("ZMQ socket closed")
        except Exception as e:
            logger.warning(f"Error closing ZMQ socket: {e}")

        # Wait for thread with timeout to prevent deadlock
        if self.thread.is_alive():
            logger.info("Waiting for offload server thread to finish...")
            self.thread.join(timeout=5.0)

            if self.thread.is_alive():
                logger.warning(
                    "Offload server thread did not terminate within timeout. "
                    "Thread may be stuck in blocking recv(). "
                    "Proceeding with shutdown anyway."
                )
            else:
                logger.info("Offload server thread terminated successfully")
        else:
            logger.info("Offload server thread already stopped")
```

