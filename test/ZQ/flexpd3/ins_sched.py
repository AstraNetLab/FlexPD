#!/usr/bin/env python3
"""
simple_scheduler.py - 基于负载和亲和性的轻量调度器
评分公式：Score = 0.6 * (1 - Load) + 0.4 * Aff
选择 Score 最高的节点。
所有候选节点数据在脚本顶部手动配置。
输出格式：带时间戳的日志 + 对齐表格 + 调度决策。
"""

import sys
from datetime import datetime

# ========================= 用户配置区域 =========================
# 候选服务节点列表
# 每个节点包含：
#   - ip: 服务地址 (IP:Port)
#   - load: 当前负载，取值范围 0~1 (越小越好)
#   - aff: 亲和性标志，0 或 1 (1 表示高亲和性，有利于调度)
CANDIDATE_NODES = [
    {"ip": "172.18.0.169:8001", "load": 0.2, "aff": 1},
    {"ip": "172.18.0.169:8002", "load": 0.5, "aff": 0},
    {"ip": "172.18.0.169:8003", "load": 0.1, "aff": 0},
    {"ip": "172.18.0.169:8004", "load": 0.8, "aff": 0},
    {"ip": "172.18.0.169:8005", "load": 0.3, "aff": 0},
]

# 如果您希望使用配对 (prefill+decode) 形式，可以调整数据结构，
# 但本脚本按独立节点处理，更简洁通用。

# ========================= 日志辅助 =========================
def log_print(msg: str) -> None:
    """输出带毫秒级时间戳和 [INFO] 前缀的日志"""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]  # 毫秒精度
    print(f"[{timestamp}] [INFO] - {msg}")

# ========================= 主程序 =========================
def main():
    log_print("轻量调度器启动")

    if not CANDIDATE_NODES:
        log_print("错误：候选节点列表为空，请检查配置。")
        sys.exit(1)

    # 计算每个节点的分数
    scored_results = []
    for idx, node in enumerate(CANDIDATE_NODES):
        load = node["load"]
        aff = node["aff"]
        # 分数公式：负载越低越好，亲和性越高越好
        score = 0.6 * (1 - load) + 0.4 * aff
        scored_results.append((idx, node["ip"], load, aff, score))
    # 按分数从高到低排序（分数高者优先）
    scored_results.sort(key=lambda x: x[4], reverse=True)
    best_node = scored_results[0]  # 最优节点

    # ---------- 输出表格 ----------
    log_print("所有候选节点评分如下：")
    log_print("\n\n\n\n\n\n\n\n\n\n")
    headers = ["ID", "IP:Port", "Load", "Aff", "Score"]
    col_widths = [4, 20, 6, 5, 10]
    sep_line = "+" + "+".join(["-" * w for w in col_widths]) + "+"
    header_line = "|" + "|".join([f"{h:^{w}}" for h, w in zip(headers, col_widths)]) + "|"

    # 每行通过 log_print 输出，保证时间戳前缀
    log_print(sep_line)
    log_print(header_line)
    log_print(sep_line)

    for idx, ip, load, aff, score in scored_results:
        row = (f"|{idx:^{col_widths[0]}}|{ip:^{col_widths[1]}}"
               f"|{load:^{col_widths[2]}.2f}|{aff:^{col_widths[3]}}"
               f"|{score:^{col_widths[4]}.4f}|")
        log_print(row)

    log_print(sep_line)

    # ---------- 输出调度决策 ----------
    log_print(f"Scheduled to IP: {best_node[1]} (Score: {best_node[4]:.4f})")
    log_print("\n\n\n\n\n\n\n\n\n\n")
    # 最后一句英文输出（不用日志前缀，直接打印，符合原要求）
    print(f"Scheduled to IP: {best_node[1]} (Score: {best_node[4]:.4f})")

    log_print("调度完成")

if __name__ == "__main__":
    main()
