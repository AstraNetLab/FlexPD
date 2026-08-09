#!/usr/bin/env python3
"""
plot_step_rewards_custom.py
读取 step_rewards.csv，提取指定行范围的数据，并以相对步数（从0开始）绘制曲线。
支持原始散点和移动平均线。
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ======================= 用户配置 =======================
CSV_PATH = "rl_logs/step_rewards.csv"   # 你的 CSV 文件路径
OUTPUT_PLOT = "step_reward_custom.png"  # 输出图片文件名

# ---------- 提取范围（按行索引，从0开始） ----------
START_ROW = 100        # 起始行（包含）
END_ROW = 30100      # 结束行（不包含），例如取前20000行
# 如果你想取第10000~30000行，则设置 START_ROW=10000, END_ROW=30000

MA_WINDOW = 100      # 移动平均窗口（设为1则不平滑）
SHOW_RAW = True      # 是否显示原始散点
# =======================================================

def main():
    # 使用局部变量，避免修改全局变量
    start = START_ROW
    end = END_ROW

    # 检查文件
    if not os.path.exists(CSV_PATH):
        print(f"错误：文件 {CSV_PATH} 不存在。")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    total_rows = len(df)
    print(f"CSV 共有 {total_rows} 行数据。")

    # 确保范围有效
    if start < 0:
        start = 0
    if end > total_rows:
        end = total_rows
    if start >= end:
        print("错误：START_ROW 必须小于 END_ROW。")
        sys.exit(1)

    # 提取指定行区间
    df_sub = df.iloc[start:end].copy()
    actual_points = len(df_sub)
    print(f"提取了第 {start} 行到第 {end-1} 行，共 {actual_points} 个数据点。")

    # 获取原始 step 值（用于参考）
    steps_original = df_sub['step'].values
    rewards = df_sub['reward'].values

    # 创建相对步数（从0开始）
    relative_steps = np.arange(actual_points)

    # 计算移动平均
    ma = None
    if MA_WINDOW > 1:
        ma_series = df_sub['reward'].rolling(window=MA_WINDOW, min_periods=1).mean()
        ma = ma_series.values

    # 绘图
    fig, ax = plt.subplots(figsize=(8,8))

    if SHOW_RAW:
        ax.scatter(relative_steps, rewards, s=1, alpha=0.3, color='blue', label='Reward (raw)')

    if ma is not None:
        ax.plot(relative_steps, ma, color='red', linewidth=2, label=f'MA{MA_WINDOW}')

    ax.set_xlabel('Step')
    ax.set_ylabel('Step Reward')
    ax.set_title(f'Step Reward Curve')
    # 添加副标题显示实际步数范围
    #if len(steps_original) > 0:
    #    ax.text(0.02, 0.98, f"Actual steps: {steps_original[0]} ~ {steps_original[-1]}",transform=ax.transAxes, verticalalignment='top', fontsize=10, color='gray')

    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150)
    print(f"图表已保存至：{OUTPUT_PLOT}")

    try:
        plt.show()
    except Exception:
        pass

if __name__ == "__main__":
    main()
