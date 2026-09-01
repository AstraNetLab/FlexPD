# flexpd_env.py
import asyncio
import os
import random
import string
from typing import Optional, Deque, Tuple, AsyncGenerator

import aiohttp
import numpy as np
from scipy.stats import rankdata

import torch
import queue
import threading
import time
from sim_env import SimEnv
from collections import deque
import requests
import json
from fastapi import HTTPException
import redis

from prometheus_client.parser import text_string_to_metric_families

# ========================= 超参数配置 =========================
AIOHTTP_TIMEOUT = 60
MODEL_NAME = "/workspace/llm-stack/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
REDIS_URL = "redis://172.18.0.170:6378"
NUM_PREFILL = 2  # Prefill池数量
NUM_DECODE = 2  # Decode池数量
NUM_REQUESTS = 1000  # 随机生成的请求数量
SLO_TTFT = 1500
SLO_TPOT = 40
COMPRESS_FACTOR = 0.5
KV_BYTES_PER_TOKEN = 128.0  # 可根据模型调整

MAX_TOKENS = 128

COMPUTE_POOLS = [
    {
        "ip": "172.18.0.166",
        "port": 8002,
        "flops": 71.16,
        "mem_bw": 936,
        "base_put": 10278,
        "role": 1  # Prefill为0, Decode为1
    },
    {
        "ip": "172.18.0.167",
        "port": 8001,
        "flops": 71.16,
        "mem_bw": 936,
        "base_put": 5646.747,
        "role": 0
    },
    {
        "ip": "172.18.0.170",
        "port": 8001,
        "flops": 209.6,
        "mem_bw": 1792,
        "base_put": 12749.885,
        "role": 0
    },
    {
        "ip": "172.18.0.170",
        "port": 8003,
        "flops": 209.6,
        "mem_bw": 1792,
        "base_put": 12749.885,
        "role": 1
    },
]

NETWORK = {}


class FlexPDSimEnv(SimEnv):
    def __init__(self, num_requests=NUM_REQUESTS, M=NUM_PREFILL, N=NUM_DECODE):
        self.M, self.N = M, N
        self.num_requests = num_requests
        self.action_space = M * N
        self.req_idx = 0
        self.sent_count = 0  # 已发送请求数
        self.completed_count = 0  # 已完成请求数

        # 划分PD Role
        self.prefill_pools = {p.get("ip") + ":" + str(p.get("port")): p for p in COMPUTE_POOLS if p.get("role") == 0}
        self.decode_pools = {p.get("ip") + ":" + str(p.get("port")): p for p in COMPUTE_POOLS if p.get("role") == 1}
        # 断言：可用节点数量必须满足配置的 M 和 N
        assert len(self.prefill_pools) >= M, \
            f"Prefill pools count ({len(self.prefill_pools)}) < M ({M})"
        assert len(self.decode_pools) >= N, \
            f"Decode pools count ({len(self.decode_pools)}) < N ({N})"
        self._calculate_pool_ranks()

        # 变量占位
        self.p_feat = torch.randn(M, 2)
        self.d_feat = torch.randn(N, 2)
        self.net_feat = torch.randn(M, N, 1)
        self.requests = torch.randn(num_requests, 2)

        self.request_list = {}

        self.current_state = None  # 用于训练的 state
        self.next_id = 0  # 用于得到 action 的唯一ID
        self.pending = {}  # 用于缓存 action 和其对应的反馈
        self.result_q = queue.Queue()  # 也用于缓存，用于线程间

        # ========== 新增：启动吞吐量监控 ==========
        self.monitors = {}
        for addr in list(self.prefill_pools.keys()) + list(self.decode_pools.keys()):
            monitor = ThroughputMonitor(host=addr, interval=0.1, window_size=2.0)
            monitor.start()
            self.monitors[addr] = monitor
        # ==========================================

    def _update_state(self):
        if self.req_idx >= self.num_requests:
            self.current_state = None
            return

        # ----- 0. 获取排序后的地址列表（必须和动作解析完全一致）-----
        prefill_addrs = sorted(self.prefill_pools.keys())
        decode_addrs = sorted(self.decode_pools.keys())

        # ----- 1. 计算每个 Prefill 池的负载（已有） -----
        for addr in self.prefill_pools:
            p_tps, g_tps = self.monitors[addr].get_prometheus_throughput()
            base = self.prefill_pools[addr]['base_put']
            load = p_tps / base if base > 0 else 0.0
            load = min(load, 5.0)
            self.prefill_pools[addr]['load'] = load

        for addr in self.decode_pools:
            p_tps, g_tps = self.monitors[addr].get_prometheus_throughput()
            base = self.decode_pools[addr]['base_put']
            load = p_tps / base if base > 0 else 0.0
            load = min(load, 5.0)
            self.decode_pools[addr]['load'] = load

        # ----- 2. 构建 p_feat (M,3) -----
        p_feat_list = []
        # 注意：字典顺序可能不稳定，建议按固定顺序（如按 IP 排序）
        for addr in sorted(self.prefill_pools.keys()):
            pool = self.prefill_pools[addr]
            # 特征顺序：[FLOPS, LOAD, RANK]
            # feat = [pool['flops'], pool['load'], pool['rank']]
            feat = [pool['load'], pool['rank']]  # flops实际上已由rank表示，为防止数值差距过大影响收敛
            p_feat_list.append(feat)
        self.p_feat = torch.tensor(p_feat_list, dtype=torch.float32)  # (M,3)

        # ----- 3. 构建 d_feat (N,3) -----
        d_feat_list = []
        for addr in sorted(self.decode_pools.keys()):
            pool = self.decode_pools[addr]
            # 特征顺序：[MEM_BW, LOAD, RANK]
            # feat = [pool['mem_bw'], pool['load'], pool['rank']]
            feat = [pool['load'], pool['rank']]  # mem_bw实际上已由rank表示，为防止数值差距过大影响收敛
            d_feat_list.append(feat)
        self.d_feat = torch.tensor(d_feat_list, dtype=torch.float32)  # (N,3)

        # ----- 4. net_feat 暂时全零 (M,N,1) -----
        # 如果未来要填真实数据，必须嵌套循环，严格按 i, j 顺序取
        net_feat_list = []
        for i, p_addr in enumerate(prefill_addrs):
            row = []
            for j, d_addr in enumerate(decode_addrs):
                # 这里模拟或查询 p_addr 到 d_addr 的网络延迟/带宽
                # 目前用 0.0 占位
                net_value = 0.0
                row.append([net_value])  # 注意最后一维是 1
            net_feat_list.append(row)

        self.net_feat = torch.tensor(net_feat_list, dtype=torch.float32)  # (M, N, 1)

        # ----- 5. 组装状态 -----
        self.current_state = {
            'req_feat': self.requests[self.req_idx],  # 形状 (2,)
            'p_feat': self.p_feat,
            'd_feat': self.d_feat,
            'net_feat': self.net_feat
        }

    def reset(self):
        """生成或读取请求数据集"""
        # 清空 Redis
        r = redis.Redis.from_url(REDIS_URL)
        r.flushall()

        self.req_idx = 0

        # 随机生成请求
        self.requests = self._generate_batch_requests(self.num_requests)

        self._update_state()
        self.pending.clear()
        while not self.result_q.empty():
            try:
                self.result_q.get_nowait()
            except:
                break
        return self.current_state

    def get_state(self):
        """每次调用都主动刷新状态。"""
        self._update_state()  # 确保返回的是最新缓存
        return self.current_state

    def get_action_space_size(self):
        return self.action_space

    def take_action(self, action):
        """转发请求给vLLM"""
        i = action // self.N
        j = action % self.N
        assert 0 <= i < self.M and 0 <= j < self.N, f"Invalid action {action}"

        aid = self.next_id
        self.next_id += 1
        current_req_idx = self.req_idx
        state_before = self.current_state
        self.pending[aid] = (state_before, action, current_req_idx)

        req_feat = self.requests[current_req_idx]
        length = int(req_feat[0].item())
        slo_ttft = SLO_TTFT  # 毫秒
        slo_tpot = SLO_TPOT

        prefill_addrs = sorted(self.prefill_pools.keys())
        decode_addrs = sorted(self.decode_pools.keys())
        prefill_addr = prefill_addrs[i]
        decode_addr = decode_addrs[j]

        prompt = self.request_list[current_req_idx]
        output_len = MAX_TOKENS

        def worker():
            try:
                # 创建新事件循环运行异步协程
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                reward = loop.run_until_complete(
                    self._async_send_and_compute(
                        prefill_addr, decode_addr, prompt, output_len,
                        slo_ttft, slo_tpot, state_before, i, j
                    )
                )
                loop.close()
            except Exception as e:
                print(f"Worker error: {e}")
                reward = 0.0
            done = (current_req_idx == self.num_requests - 1)
            self.result_q.put((aid, reward, done))

        threading.Thread(target=worker, daemon=True).start()
        self.req_idx += 1
        self.sent_count += 1
        return aid

    def check_rewards(self):
        """检查是否有请求推理完成"""
        results = []
        while not self.result_q.empty():
            try:
                aid, reward, done = self.result_q.get_nowait()
                if aid in self.pending:
                    self.pending.pop(aid)  # 内部清理
                    self.completed_count += 1
                done = done and self.sent_count == self.completed_count
                results.append((aid, reward, done))
            except queue.Empty:
                break
        return results

    async def _async_send_and_compute(self, prefill_addr, decode_addr, prompt, output_len,
                                      slo_ttft, slo_tpot, state, prefill_idx, decode_idx) -> float:
        """
        使用 forward_request 异步发送请求，计算 TTFT 和 TPOT，返回奖励。
        """
        # ---------- 步骤 1：发送到 Prefill 池 (max_tokens=1) ----------
        p_url = f"http://{prefill_addr}/v1/completions"
        p_payload = {
            "model": MODEL_NAME,  # 可配置
            "prompt": prompt,
            "max_tokens": 1,
            "stream": True,
        }
        headers = {"Content-Type": "application/json"}
        ttft = None
        first_token = None
        start_time = time.time()

        try:
            # forward_request 返回异步生成器，按块产生字节
            async for chunk_bytes in forward_request(p_url, p_payload, use_chunked=True, extra_headers=headers):
                chunk_str = chunk_bytes.decode("utf-8", errors="ignore")
                for line in chunk_str.splitlines():
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and data["choices"]:
                                text = data["choices"][0].get("text", "")
                                if text:
                                    # if ttft is None:
                                    #     ttft = (time.time() - start_time) * 1000  # 毫秒
                                    first_token = text
                        except json.JSONDecodeError:
                            pass
        except Exception as e:
            print(f"P pool request error: {e}")
            return 0.0

        # if ttft is None or first_token is None:
        #     return 0.0

        # ---------- 步骤 2：发送到 Decode 池 (max_tokens = output_len - 1) ----------
        new_prompt = prompt + first_token
        d_url = f"http://{decode_addr}/v1/completions"
        if output_len:
            d_payload = {
                "model": MODEL_NAME,
                "prompt": new_prompt,
                "max_tokens": output_len - 1,
                "stream": True,
            }
        else:
            d_payload = {
                "model": MODEL_NAME,
                "prompt": new_prompt,
                "stream": True,
            }
        start_d = time.time()
        token_times = []  # 每个 token 的到达时间（毫秒，相对于 start_d）

        try:
            async for chunk_bytes in forward_request(d_url, d_payload, use_chunked=True, extra_headers=headers):
                chunk_str = chunk_bytes.decode("utf-8", errors="ignore")
                for line in chunk_str.splitlines():
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if "choices" in data and data["choices"]:
                                text = data["choices"][0].get("text", "")
                                if text:
                                    if ttft is None:
                                        ttft = (time.time() - start_time) * 1000
                                    token_times.append((time.time() - start_d) * 1000)
                        except json.JSONDecodeError:
                            pass
        except Exception as e:
            print(f"D pool request error: {e}")
            return 0.0

        # 检查 Prefill 是否成功获得首个 token
        if first_token is None or ttft is None:
            print(f"Prefill failed: first_token={first_token}, ttft={ttft}")
            return 0.0
        if not token_times:
            return 0.0

        # 计算 TPOT：平均间隔（至少有 2 个 token 才有意义）
        if len(token_times) > 1:
            tpot = (token_times[-1] - token_times[0]) / (len(token_times) - 1)
        else:
            tpot = 0.0  # 只有一个 token，视为 0

        # 1. 计算 TTFT 和 TPOT 的“健康度”（始终为正，范围 0~1）
        ttft_ratio = ttft / slo_ttft
        tpot_ratio = tpot / slo_tpot

        # 越界惩罚（指数衰减，即使超时也不归零，保留梯度）
        ttft_health = np.exp(-2.0 * max(0, ttft_ratio - 1))  # 没超时=1，超时1倍=0.13，超时2倍=0.018
        tpot_health = np.exp(-2.0 * max(0, tpot_ratio - 1))

        # 综合 SLO 得分（范围 0~1）
        slo_score = 0.7 * ttft_health + 0.3 * tpot_health  # TTFT 比 TPOT 更重要

        # 2. 获取适应度（确保你的 fitness 范围在 0~1 之间）
        fitness = self._calculate_fitness(state, prefill_idx, decode_idx)

        # 3. 最终奖励 = 【基线匹配度】 + 【SLO 额外加成】
        # 这样即使 SLO 完全随机（健康度为0），模型依然能从 Fitness 获得稳定的学习信号（约0.3~0.7）
        reward = fitness * (1.0 + slo_score)

        # 4. 防止数值溢出，控制在 [0, 2] 区间（你的环境上限）
        reward = max(0.0, min(2.0, reward))

        # ---------- 新增：记录 TTFT/TPOT 到调试文件 ----------
        # 文件路径可自定义，建议放在运行目录下方便查看
        with open("rl_logs/ttft_tpot_debug.txt", "a") as f:
            # 写入：时间戳, prefill地址, decode地址, TTFT(ms), TPOT(ms), SLO_TTFT, SLO_TPOT, 最终奖励
            f.write(f"{time.time():.3f}:[{prefill_addr},{decode_addr}]\n"
                    f"ttft[{ttft:.2f}],tpot[{tpot:.2f}],ttft_slo[{slo_ttft}],tpot_slo[{slo_tpot}],f[{fitness}],r[{reward}]\n")
        # ----------------------------------------------------

        return float(reward)

    def _calculate_fitness(self, state, prefill_idx, decode_idx):
        # 请求特征：req_feat[0] 是长度rank，req_feat[1] 是压缩因子（这里不用）
        req_rank = state['req_feat'][0].item()

        # Prefill 特征：p_feat[i, 0] 是负载，p_feat[i, 1] 是算力rank
        p_rank = state['p_feat'][prefill_idx, 1].item()
        p_load = state['p_feat'][prefill_idx, 0].item()

        # Decode 特征：d_feat[j, 0] 是负载，d_feat[j, 1] 是带宽rank
        d_rank = state['d_feat'][decode_idx, 1].item()
        d_load = state['d_feat'][decode_idx, 0].item()

        # 网络特征只有 RTT (net_feat[i, j, 0])，但当前全为0，忽略或保留占位
        # net_rtt = state['net_feat'][prefill_idx, decode_idx, 0].item()
        # 这里暂时不使用网络特征，设为1（不影响）
        net_score = 1.0

        # 错配：请求的rank 与 Prefill/Decode 的rank 的差距（越大越不匹配）
        mismatch = max(0.0, req_rank - p_rank) + max(0.0, req_rank - d_rank)
        # 最大错配为2.0（因为rank范围0~1），转化为匹配度（1为完美匹配）
        match_score = max(0.0, 1.0 - mismatch / 2.0)

        # 负载分数：负载越低越好（指数衰减）
        load_score = np.exp(-2.0 * (p_load + d_load))

        # 综合适应度
        fitness = match_score * load_score * net_score
        return float(fitness)

    def _calculate_pool_ranks(self):
        """
        计算每个节点的算力/带宽排名 (Percentile)。
        对于能力相同的节点，赋予相同的平均排名 (method='average')。
        """
        # 1. 提取能力值
        p_cap = [v.get('flops', 0) for k, v in self.prefill_pools.items()]
        d_cap = [v.get('mem_bw', 0) for k, v in self.decode_pools.items()]

        # 2. 计算排名 (1-based index)
        # method='average': [100, 200, 200, 300] -> [1.0, 2.5, 2.5, 4.0]
        p_pids = list(self.prefill_pools.keys())
        d_pids = list(self.decode_pools.keys())
        p_ranks = rankdata(p_cap, method='average')
        d_ranks = rankdata(d_cap, method='average')

        p_total = len(p_pids)
        d_total = len(d_pids)

        # 3. 归一化到 0~1
        # 公式: (Rank - 0.5) / N
        # 解释: r 是 1-based 的，减 0.5 等价于之前的 (i + 0.5) 逻辑
        # 例如 r=1.0 -> (1-0.5)/N = 0.5/N (即最弱节点的中心位置)
        for pid, r in zip(p_pids, p_ranks):
            norm_rank = (r - 0.5) / p_total
            self.prefill_pools[pid]["rank"] = norm_rank
        for pid, r in zip(d_pids, d_ranks):
            norm_rank = (r - 0.5) / d_total
            self.decode_pools[pid]["rank"] = norm_rank

    def _generate_batch_requests(self, n: int, min_len: int = 5, max_len: int = 1024):
        """
        生成 n 个请求，返回张量 (n, 5)
        每行: [length, SLO_TTFT, SLO_TPOT, rank, COMPRESS_FACTOR]
        """
        lengths = [random.randint(min_len, max_len) for _ in range(n)]
        ranks = rankdata(lengths, method='average')
        norm_ranks = [(r - 0.5) / n for r in ranks]

        # 构建张量，SLO和COMPRESS_FACTOR为全局常量，重复填充
        data = []
        idx = 0
        for l, r in zip(lengths, norm_ranks):
            # data.append([l, SLO_TTFT, SLO_TPOT, r, COMPRESS_FACTOR])
            data.append([r, COMPRESS_FACTOR])  # length实际上已由rank表示，为防止数值差距过大影响收敛
            self.request_list[idx] = generate_random_prompt(l)
            idx += 1
        return torch.tensor(data, dtype=torch.float32)


async def forward_request(
        url: str,
        data: dict,
        use_chunked: bool = True,
        extra_headers: Optional[dict] = None
) -> AsyncGenerator[bytes, None]:
    """
    将请求以 HTTP POST 方式转发到下游（例如 vLLM 实例），并以异步流的形式返回响应内容。

    参数：
        url : str
            下游服务的完整 URL，例如 "http://127.0.0.1:8000/v1/chat/completions"。
        data : dict
            发送给下游的 JSON 数据。
        use_chunked : bool
            是否按流式（chunked）方式返回：
                - True ：按 1024 字节一块迭代返回（适合 LLM 流式输出）。
                - False ：一次性读完响应并返回（只 yield 一次）。
        extra_headers : dict | None
            需要额外透传给下游的 HTTP 头。

    行为说明：
        - 使用 aiohttp.ClientSession 发 POST 请求。
        - 默认会在 header 中加上 "Authorization: Bearer ${OPENAI_API_KEY}"。
        - 如果状态码是 2xx 或 4xx，按 use_chunked 模式返回数据。
        - 其它状态码视为错误，抛出 HTTPException。
    """
    timeout = aiohttp.ClientTimeout(total=AIOHTTP_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        headers = {
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"
        }
        if extra_headers:
            headers.update(extra_headers)

        try:
            async with session.post(url=url, json=data, headers=headers) as response:
                if 200 <= response.status < 300 or 400 <= response.status < 500:
                    if use_chunked:
                        async for chunk_bytes in response.content.iter_chunked(1024):
                            yield chunk_bytes
                    else:
                        content = await response.read()
                        yield content
                else:
                    error_content = await response.text()
                    try:
                        error_content = json.loads(error_content)
                    except json.JSONDecodeError:
                        pass
                    # logger.error("Request failed with status %s: %s", response.status, error_content)
                    raise HTTPException(
                        status_code=response.status,
                        detail=f"Request failed with status {response.status}: {error_content}",
                    )
        except aiohttp.ClientError as e:
            # logger.error("ClientError occurred: %s", str(e))
            raise HTTPException(
                status_code=502,
                detail="Bad Gateway: Error communicating with upstream server.",
            ) from e
        except Exception as e:
            # logger.error("Unexpected error: %s", str(e))
            raise HTTPException(status_code=500, detail=str(e)) from e


def generate_random_prompt(target_tokens: int, seed: int = None, add_random_prefix: bool = True) -> str:
    """
    生成指定 token 长度（近似）的随机 prompt，开头可附加随机字符串以确保每次完全不同。

    Args:
        target_tokens: 目标 token 数量（基于字符数/4 估算，不保证精确）。
        seed: 随机种子，若为 None 则每次调用结果不同。
        add_random_prefix: 是否在开头添加随机字符串（默认 True）。

    Returns:
        随机生成的 prompt 字符串。
    """
    if seed is not None:
        random.seed(seed)

    # ---------- 词汇库（可自由扩充）----------
    common_words = [
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
        "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
        "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
        "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
        "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
        "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
        "people", "into", "year", "your", "good", "some", "could", "them", "see", "other",
        "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
        "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
        "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",
        "is", "was", "are", "were", "been", "being", "have", "has", "had", "do",
        "does", "did", "will", "would", "could", "should", "may", "might", "must", "shall"
    ]

    adjectives = [
        "beautiful", "large", "small", "complex", "simple", "bright", "dark",
        "fast", "slow", "important", "interesting", "exciting", "boring", "strange"
    ]
    adverbs = [
        "quickly", "slowly", "carefully", "roughly", "naturally", "artificially",
        "clearly", "vaguely", "surprisingly", "unexpectedly"
    ]
    nouns = [
        "technology", "nature", "history", "science", "art", "music", "literature",
        "philosophy", "economics", "politics", "culture", "sports", "health", "education",
        "travel", "food", "fashion", "business", "psychology", "environment", "space",
        "ocean", "mountains", "cities", "animals", "plants", "robots", "data", "internet"
    ]
    verbs = [
        "write", "explain", "describe", "summarize", "translate", "create", "list",
        "generate", "compose", "draft", "outline", "review", "analyze", "compare",
        "contrast", "define", "discuss", "elaborate", "evaluate", "interpret"
    ]
    conjunctions = ["and", "but", "or", "because", "although", "while", "whereas"]
    punctuation = [".", ",", "!", "?", ";", ":"]
    extra_phrases = ["in the world", "from a new perspective", "in detail", "step by step", "with examples"]

    # ---------- 辅助函数 ----------
    def estimate_tokens(text: str) -> float:
        return len(text) / 4.0

    # ---------- 生成正文（不含前缀） ----------
    def generate_body(target_body_tokens: int) -> str:
        """根据目标 token 数生成正文部分（内部使用）"""
        if target_body_tokens <= 0:
            return ""

        # 构建基础句干
        main_verb = random.choice(verbs)
        topic = random.choice(nouns)
        adj = random.choice(adjectives) if random.random() < 0.6 else ""
        adv = random.choice(adverbs) if random.random() < 0.4 else ""

        parts = [main_verb.capitalize()]
        if adv:
            parts.append(adv)
        if adj:
            parts.append(adj)
        parts.append(topic)

        if random.random() < 0.5:
            parts.append(random.choice(conjunctions))
            parts.append(random.choice(nouns))
        if random.random() < 0.5:
            parts.append(random.choice(extra_phrases))

        base_sentence = " ".join(parts) + ". "
        if random.random() < 0.5 and target_body_tokens > 10:
            second_verb = random.choice(verbs)
            second_topic = random.choice(nouns)
            base_sentence += f"{second_verb.capitalize()} {second_topic} as well. "

        text = base_sentence

        # 扩充至目标
        while estimate_tokens(text) < target_body_tokens:
            word = random.choice(common_words + adjectives + nouns + adverbs)
            if random.random() < 0.1:
                word += random.choice(punctuation)
            text += word + " "
            if random.random() < 0.15:
                text += random.choice(conjunctions) + " "

        # 裁剪至目标 1.2 倍以内
        while estimate_tokens(text) > target_body_tokens * 1.2:
            parts_list = text.rsplit(' ', 1)
            if len(parts_list) > 1:
                text = parts_list[0]
            else:
                break

        text = text.strip()
        if text and text[-1] not in ".!?":
            text += "."
        return text

    # ---------- 主逻辑 ----------
    # 1. 生成随机前缀（若启用）
    if add_random_prefix:
        prefix_len = random.randint(8, 16)
        prefix = ''.join(random.choices(string.ascii_letters + string.digits, k=prefix_len))
        prefix_tokens = len(prefix) / 4.0
        body_target = max(1, int(target_tokens - prefix_tokens))  # 确保正文至少 1 个 token
    else:
        prefix = ""
        body_target = target_tokens

    # 2. 生成正文
    body = generate_body(body_target)

    # 3. 拼接
    full_text = (prefix + " " + body) if prefix else body

    # 4. 最终微调（如果总长度超出过多，裁剪正文）
    while estimate_tokens(full_text) > target_tokens * 1.2 and body:
        # 去掉正文最后一个单词
        body_parts = body.rsplit(' ', 1)
        if len(body_parts) > 1:
            body = body_parts[0]
            full_text = (prefix + " " + body) if prefix else body
        else:
            break

    return full_text


class ThroughputMonitor:
    def __init__(self, host: str, interval: float = 0.1, window_size: float = 2.0):
        """
        :param host: vLLM 地址 (ip:port)
        :param interval: 采样间隔 (秒)，默认 0.1s
        :param window_size: 统计窗口大小 (秒)，建议 >= 1.0s 以平滑波动
        """
        self.host = host
        self.interval = interval
        self.window_size = window_size

        # 滑动窗口数据: 存储 (timestamp, prompt_tokens, generation_tokens) 的原始采样点
        # 修改：Tuple 从 (float, float) 变为 (float, float, float)
        self._history: Deque[Tuple[float, float, float]] = deque()
        self._lock = threading.Lock()

        # 线程控制
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _get_token_counts(self, metrics) -> Tuple[float, float]:
        """从 metrics 字典中分别提取 prompt 和 generation 的累积 token 数"""
        try:
            p_data = metrics.get('vllm:prompt_tokens_total', metrics.get('vllm:prompt_tokens', {})).get('samples', [])
            p_val = p_data[0]['value'] if p_data else 0.0

            g_data = metrics.get('vllm:generation_tokens_total', metrics.get('vllm:generation_tokens', {})).get(
                'samples', [])
            g_val = g_data[0]['value'] if g_data else 0.0

            return p_val, g_val
        except Exception:
            return 0.0, 0.0

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        print(f"🚀 [Monitor] Started for {self.host} | Sampling: {self.interval}s | Window: {self.window_size}s")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()
        print("🛑 [Monitor] Stopped")

    def _monitor_loop(self):
        """后台循环：仅负责高频采集原始数据"""
        while self._running:
            cycle_start = time.time()

            # 1. 获取数据
            metrics = fetch_prometheus_metrics(self.host)

            if metrics:
                p_val, g_val = self._get_token_counts(metrics)
                curr_time = time.time()

                with self._lock:
                    # 2. 存入新采样点 (Time, Prompt, Generation)
                    self._history.append((curr_time, p_val, g_val))

                    # 3. 清理过期数据
                    self._cleanup_history(curr_time)

            # 4. 控制频率
            elapsed = time.time() - cycle_start
            sleep_time = max(0, self.interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _cleanup_history(self, current_time: float):
        """内部函数：清理超出窗口时间的数据"""
        threshold = current_time - self.window_size
        while self._history and self._history[0][0] < threshold:
            self._history.popleft()

    def get_prometheus_throughput(self) -> Tuple[float, float]:
        """
        [对外接口] 计算滑动窗口内的平均吞吐量，分别返回 Prompt 和 Generation 的速率
        :return: (prompt_tokens/s, generation_tokens/s)
        """
        current_time = time.time()

        with self._lock:
            # 1. 再次清理以确保数据新鲜度
            self._cleanup_history(current_time)

            # 2. 数据点不足无法计算
            if len(self._history) < 2:
                return 0.0, 0.0

            # 3. 取首尾数据点
            # 历史数据结构: (timestamp, prompt_accum, generation_accum)
            start_time, start_p, start_g = self._history[0]
            end_time, end_p, end_g = self._history[-1]

            # 4. 计算吞吐量
            delta_p = end_p - start_p
            delta_g = end_g - start_g
            delta_time = end_time - start_time

            if delta_time <= 0:
                return 0.0, 0.0

            return delta_p / delta_time, delta_g / delta_time


def fetch_prometheus_metrics(host: str):
    """获取所有vLLM指标, 输入host为vLLM IP地址带端口"""
    url = f"http://{host}/metrics"
    try:
        response = requests.get(url)
        response.raise_for_status()

        metrics_data = {}
        for family in text_string_to_metric_families(response.text):
            metrics_data[family.name] = {
                'type': family.type,
                'samples': []
            }
            for sample in family.samples:
                metrics_data[family.name]['samples'].append({
                    'name': sample.name,
                    'value': sample.value,
                    'labels': sample.labels
                })
        return metrics_data
    except Exception as e:
        # print(f"❌ fetch {url} prometheus error: {e}")
        return None


def estimate_transfer_time_ms(token_length: int, compress_factor: float, bandwidth_mbps: float) -> float:
    """
    估算 KV 传输时间 (ms)
    :param token_length: 输入 token 数
    :param compress_factor: 压缩因子 (0~1)
    :param bandwidth_mbps: 带宽 (Mbps)
    :return: 传输时间 (ms)
    """
    if bandwidth_mbps <= 0:
        return 1e9  # 无穷大
    # KV 数据量 = token_length * compress_factor * KV_BYTES_PER_TOKEN (字节)
    total_bytes = token_length * compress_factor * KV_BYTES_PER_TOKEN
    # 带宽转换为 MB/s
    bandwidth_mb_per_sec = bandwidth_mbps / 8.0
    # 传输时间 (秒) = 字节 / (MB/s * 1024 * 1024)  ???  注意单位
    # 更精确：1 Mbps = 1,000,000 bits/s = 125,000 bytes/s
    # 因此带宽 (bytes/s) = bandwidth_mbps * 125000
    # 时间 (ms) = total_bytes / (bandwidth_mbps * 125000) * 1000
    # 为简化，我们采用上述公式，避免单位混淆
    time_ms = total_bytes / (bandwidth_mbps * 125000.0) * 1000.0
    return time_ms
