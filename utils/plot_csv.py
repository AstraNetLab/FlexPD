#!/usr/bin/env python3
"""
调度器对比绘图脚本
读取三个调度器的基准测试结果 CSV，绘制：
  1. TTFT SLO 满足率 vs QPS（三条曲线）
  2. Request Goodput vs QPS（三条曲线）

使用方法：
  1. 先用 benchmark.py 分别跑三个调度器，保存 CSV
  2. 修改下方的 CSV_FILE_PATHS，指向你的三个 CSV 文件
  3. 直接运行：python3 plot_scheduler_comparison.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ==================== 配置 ====================
# 在这里填写你的三个 CSV 文件路径和对应的标签
CSV_FILE_PATHS = {
    "Random Round Robin": "results/random_round_robin_results.csv",
    "Least Load": "results/least_load_results.csv",
    "PSO Direct": "results/pso_direct_results.csv",  # 你的算法
}

# 输出图片路径
OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 颜色和标记（可自定义）
COLORS = {
    "Random Round Robin": "blue",
    "Least Load": "green",
    "PSO Direct": "red",
}
MARKERS = {
    "Random Round Robin": "o",
    "Least Load": "s",
    "PSO Direct": "^",
}


def load_csv_data(file_path: str) -> pd.DataFrame:
    """加载 CSV 文件，处理可能的不同列名"""
    df = pd.read_csv(file_path)

    # 标准化列名（处理可能的大小写差异）
    df.columns = [col.lower().strip() for col in df.columns]

    # 确保必要的列存在
    required_cols = ["qps"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"CSV 文件缺少列: {col}")

    return df


def plot_ttft_slo_comparison(dfs: dict, title: str = "TTFT SLO 满足率对比"):
    """绘制 TTFT SLO 满足率 vs QPS 曲线"""
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, df in dfs.items():
        # 确保数据按 QPS 排序
        df_sorted = df.sort_values("qps")
        x = df_sorted["qps"].values

        # 尝试不同的列名
        if "ttft_slo_rate_%" in df_sorted.columns:
            y = df_sorted["ttft_slo_rate_%"].values
        elif "avg_ttft_slo_rate" in df_sorted.columns:
            y = df_sorted["avg_ttft_slo_rate"].values * 100  # 转为百分比
        elif "ttft_slo_rate" in df_sorted.columns:
            y = df_sorted["ttft_slo_rate"].values * 100
        else:
            print(f"警告: {label} 数据中未找到 TTFT SLO 达标率列，跳过")
            continue

        ax.plot(x, y,
                label=label,
                color=COLORS.get(label, "black"),
                marker=MARKERS.get(label, "o"),
                linewidth=2,
                markersize=8)

    ax.set_xlabel("请求速率 (QPS)", fontsize=12)
    ax.set_ylabel("TTFT SLO 满足率 (%)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])

    plt.tight_layout()
    return fig


def plot_goodput_comparison(dfs: dict, title: str = "Request Goodput 对比"):
    """绘制 Request Goodput vs QPS 曲线"""
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, df in dfs.items():
        df_sorted = df.sort_values("qps")
        x = df_sorted["qps"].values

        # 尝试不同的列名
        if "request_goodput_req_s" in df_sorted.columns:
            y = df_sorted["request_goodput_req_s"].values
        elif "avg_request_goodput" in df_sorted.columns:
            y = df_sorted["avg_request_goodput"].values
        else:
            print(f"警告: {label} 数据中未找到 Goodput 列，跳过")
            continue

        ax.plot(x, y,
                label=label,
                color=COLORS.get(label, "black"),
                marker=MARKERS.get(label, "o"),
                linewidth=2,
                markersize=8)

    ax.set_xlabel("请求速率 (QPS)", fontsize=12)
    ax.set_ylabel("Request Goodput (请求/秒)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_token_goodput_comparison(dfs: dict, title: str = "Token Goodput 对比"):
    """绘制 Token Goodput vs QPS 曲线（可选）"""
    fig, ax = plt.subplots(figsize=(10, 6))

    for label, df in dfs.items():
        df_sorted = df.sort_values("qps")
        x = df_sorted["qps"].values

        if "token_goodput_tok_s" in df_sorted.columns:
            y = df_sorted["token_goodput_tok_s"].values
        elif "avg_token_goodput" in df_sorted.columns:
            y = df_sorted["avg_token_goodput"].values
        else:
            print(f"警告: {label} 数据中未找到 Token Goodput 列，跳过")
            continue

        ax.plot(x, y,
                label=label,
                color=COLORS.get(label, "black"),
                marker=MARKERS.get(label, "o"),
                linewidth=2,
                markersize=8)

    ax.set_xlabel("请求速率 (QPS)", fontsize=12)
    ax.set_ylabel("Token Goodput (token/秒)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def main():
    print("=" * 60)
    print("调度器对比绘图脚本")
    print("=" * 60)

    # 加载所有 CSV
    dfs = {}
    for label, path in CSV_FILE_PATHS.items():
        if not Path(path).exists():
            print(f"⚠️ 文件不存在: {path}，跳过 {label}")
            continue
        try:
            dfs[label] = load_csv_data(path)
            print(f"✅ 加载成功: {label} -> {path} (共 {len(dfs[label])} 行)")
        except Exception as e:
            print(f"❌ 加载失败: {label} -> {e}")

    if len(dfs) < 2:
        print("\n⚠️ 至少需要两个有效数据才能绘图，请检查 CSV 文件路径")
        return

    print("\n" + "-" * 60)
    print("开始绘制对比图...")

    # 1. TTFT SLO 满足率对比
    fig1 = plot_ttft_slo_comparison(dfs)
    fig1_path = OUTPUT_DIR / "ttft_slo_comparison.png"
    fig1.savefig(fig1_path, dpi=150, bbox_inches="tight")
    print(f"✅ TTFT SLO 对比图: {fig1_path}")

    # 2. Request Goodput 对比
    fig2 = plot_goodput_comparison(dfs)
    fig2_path = OUTPUT_DIR / "goodput_comparison.png"
    fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
    print(f"✅ Goodput 对比图: {fig2_path}")

    # 3. Token Goodput 对比（可选）
    fig3 = plot_token_goodput_comparison(dfs)
    fig3_path = OUTPUT_DIR / "token_goodput_comparison.png"
    fig3.savefig(fig3_path, dpi=150, bbox_inches="tight")
    print(f"✅ Token Goodput 对比图: {fig3_path}")

    print("\n" + "=" * 60)
    print("绘图完成！")
    print(f"图片保存至: {OUTPUT_DIR.absolute()}")
    print("=" * 60)

    # 显示数据汇总
    print("\n数据汇总:")
    print("-" * 60)
    for label, df in dfs.items():
        qps_range = f"{df['qps'].min():.1f} ~ {df['qps'].max():.1f}"
        print(f"  {label}: QPS {qps_range}, {len(df)} 个数据点")
    print("-" * 60)


if __name__ == "__main__":
    main()