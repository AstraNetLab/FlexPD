"""AWR 训练曲线绘制。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(history: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # V loss
    if history.get("v_loss"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["v_loss"], marker='o', linewidth=2, color='blue')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("V(s) Training Loss")
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(output_dir, "v_loss.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("✅ v_loss.png")

    # PI loss
    if history.get("pi_loss"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["pi_loss"], marker='o', linewidth=2, color='red')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted CE Loss")
        ax.set_title("AWR Policy Loss")
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(output_dir, "pi_loss.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("✅ pi_loss.png")

    # Weight stats
    if history.get("weight_mean"):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history["weight_mean"], marker='o', linewidth=2, color='green', label='Mean')
        ax.plot(history["weight_max"], marker='s', linewidth=2, color='red', label='Max')
        ax.plot(history["weight_min"], marker='^', linewidth=2, color='blue', label='Min')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weight")
        ax.set_title("AWR Weight Statistics")
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(os.path.join(output_dir, "weight_stats.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("✅ weight_stats.png")

    print(f"✅ Curves saved to {output_dir}")