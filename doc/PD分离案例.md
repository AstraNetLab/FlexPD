# vLLM推理样例

## 启动环境

```bash
# 创建docker 容器
sudo docker run --gpus all --shm-size=16g -it --network host -v /llm-stack/workspace_LLL/llm-stack:/workspace/llm-stack --name lll vllm0.23:latest

sudo docker exec -it lll /bin/bash
```



## 启动vLLM

```bash
# 启动prefill
export CUDA_VISIBLE_DEVICES=0
export PYTHONHASHSEED=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export UCX_TLS=tcp,cuda_copy
export UCX_NET_DEVICES=eno5
export VLLM_NIXL_SIDE_CHANNEL_HOST=172.18.0.170
export VLLM_NIXL_SIDE_CHANNEL_PORT=5557
python3 -m vllm.entrypoints.openai.api_server \
--model /workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
--served-model-name DeepSeek-R1-Distill-Qwen-7B \
--host 0.0.0.0 --port 8001 \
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



# 启动decode
export CUDA_VISIBLE_DEVICES=1
export PYTHONHASHSEED=0
export UCX_TLS=tcp,cuda_copy
export UCX_NET_DEVICES=eno5
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NIXL_SIDE_CHANNEL_HOST=172.18.0.170
export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
python3 -m vllm.entrypoints.openai.api_server \
--model /workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
--served-model-name DeepSeek-R1-Distill-Qwen-7B \
--host 0.0.0.0 --port 8002 \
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
```



## 发请求给prefill

```bash
curl -s -X POST http://172.18.0.170:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: test-1" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "messages": [{"role":"user","content":"什么是深度学习"}],
    "stream": false,
    "max_tokens": 1,
    "temperature": 0.7,
    "top_p": 0.95,
    "kv_transfer_params": {
      "do_remote_decode": true,
      "do_remote_prefill": false,
      "remote_engine_id": null,
      "remote_block_ids": null,
      "remote_host": null,
      "remote_port": null
    }
  }'
```



## prefill响应

```json
{
  "id": "chatcmpl-test-1",
  "object": "chat.completion",
  "created": 1785569307,
  "model": "DeepSeek-R1-Distill-Qwen-7B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "嗯",
        "refusal": null,
        "annotations": null,
        "audio": null,
        "function_call": null,
        "tool_calls": [],
        "reasoning": null
      },
      "logprobs": null,
      "finish_reason": "length",
      "stop_reason": null,
      "token_ids": null,
      "routed_experts": null
    }
  ],
  "service_tier": null,
  "system_fingerprint": "vllm-0.23.1rc1.dev256+gcec2ec117-36d029cb",
  "usage": {
    "prompt_tokens": 8,
    "total_tokens": 9,
    "completion_tokens": 1,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": {
    "do_remote_prefill": true,
    "do_remote_decode": false,
    "remote_block_ids": [[2]],
    "remote_engine_id": "1134465a-f4d4-4bab-bcde-f6844e211211",
    "remote_request_id": "chatcmpl-test-1-a37ab7d4",
    "remote_host": "172.18.0.170",
    "remote_port": 5557,
    "tp_size": 1,
    "remote_num_tokens": 8
  }
}
```



## 发请求给decode 非流式

```bash
curl -N -X POST http://172.18.0.170:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: test-1" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "messages": [{"role":"user","content":"什么是深度学习"}],
    "stream": false,
    "max_tokens": 100,
    "temperature": 0.7,
    "top_p": 0.95,
    "kv_transfer_params": {
      "do_remote_prefill": true,
      "do_remote_decode": false,
      "remote_block_ids": [[2]],
      "remote_engine_id": "1134465a-f4d4-4bab-bcde-f6844e211211",
      "remote_request_id": "chatcmpl-test-1-a37ab7d4",
      "remote_host": "172.18.0.170",
      "remote_port": 5557,
      "tp_size": 1,
      "remote_num_tokens": 8
    }
  }'
```



## decode响应 非流式

```json
{
  "id": "chatcmpl-test-1",
  "object": "chat.completion",
  "created": 1785569784,
  "model": "DeepSeek-R1-Distill-Qwen-7B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "嗯，我现在要弄清楚什么是深度学习。我记得以前听说过机器学习，现在又听说有深度学习，好像更复杂一点。那我先从基础开始想吧。\n\n机器学习，我记得是让计算机从数据中学习，而不是编程来完成任务。比如，分类邮件是否是垃圾邮件，或者预测房价。那深度学习是不是机器学习的一个分支呢？对的，好像是这样。\n\n那么，深度学习具体是什么呢？名字里有“深度”，所以可能涉及到",
        "refusal": null,
        "annotations": null,
        "audio": null,
        "function_call": null,
        "tool_calls": [],
        "reasoning": null
      },
      "logprobs": null,
      "finish_reason": "length",
      "stop_reason": null,
      "token_ids": null,
      "routed_experts": null
    }
  ],
  "service_tier": null,
  "system_fingerprint": "vllm-0.23.1rc1.dev256+gcec2ec117-36d029cb",
  "usage": {
    "prompt_tokens": 8,
    "total_tokens": 108,
    "completion_tokens": 100,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": null
}
```



## 发请求给decode 流式

```bash
curl -N -X POST http://172.18.0.170:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Request-Id: test-1" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "messages": [{"role":"user","content":"什么是深度学习"}],
    "stream": true,
    "max_tokens": 100,
    "temperature": 0.7,
    "top_p": 0.95,
    "kv_transfer_params": {
      "do_remote_prefill": true,
      "do_remote_decode": false,
      "remote_block_ids": [[2]],
      "remote_engine_id": "1134465a-f4d4-4bab-bcde-f6844e211211",
      "remote_request_id": "chatcmpl-test-1-a37ab7d4",
      "remote_host": "172.18.0.170",
      "remote_port": 5557,
      "tp_size": 1,
      "remote_num_tokens": 8
    }
  }'
```



## decode响应  流式

```bash
data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],"prompt_token_ids":null,"prompt_text":null}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"嗯"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"我现在"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"要"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"弄"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"清楚"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"什么是"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"深度"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"学习"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"。"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"根据"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"用户"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"提供的"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"解释"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"深度"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"学习"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"是一种"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"基于"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"人工"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"神经"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"网络"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"的"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"机器"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"学习"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"方法"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"涉及到"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"大量的"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"参数"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"通常"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"通过"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"大量的"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"数据"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"和"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"计算"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"资源"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"进行"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"训练"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"。"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"它"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"在"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"模式"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"识别"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"和"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"自动"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"学习"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"方面"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"表现出"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"色"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"。\n\n"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"首先"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"我"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"需要"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"理解"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"人工"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"神经"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"网络"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"是什么"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"。"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"用户"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"提到"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"它"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"是由"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"大量"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"节点"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"（"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"神经"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"元"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"）"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"组成"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"节点"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"之间"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"有"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"连接"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"这些"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"连接"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"可以"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"调整"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"权重"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"。"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"这"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"让我"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"联"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"想到"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"生物学"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"中的"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"神经"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"元"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"，"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"它们"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"通过"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"突"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"触"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"传递"},"logprobs":null,"finish_reason":null,"token_ids":null}]}

data: {"id":"chatcmpl-test-1","object":"chat.completion.chunk","created":1785570027,"model":"DeepSeek-R1-Distill-Qwen-7B","choices":[{"index":0,"delta":{"content":"信号"},"logprobs":null,"finish_reason":"length","stop_reason":null,"token_ids":null}],"system_fingerprint":"vllm-0.23.1rc1.dev256+gcec2ec117-36d029cb"}

data: [DONE]


```

