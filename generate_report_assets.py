import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Styling for CVPR 2-column paper
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 11,
    "lines.linewidth": 2.0,
})


def plot_q1_assets(q1a_dir="./outputs/q1a", q1b_dir="./outputs/q1b", out_dir="./report_assets"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Q1(a) Learning Curves
    global_csv = os.path.join(q1a_dir, "Global_MLP_history.csv")
    local_csv = os.path.join(q1a_dir, "Locally_Connected_Patch_MLP_history.csv")

    if os.path.exists(global_csv) and os.path.exists(local_csv):
        df_g = pd.read_csv(global_csv)
        df_l = pd.read_csv(local_csv)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
        ax1.plot(df_g["epoch"], df_g["train_loss"], "r--", label="Global MLP Train")
        ax1.plot(df_g["epoch"], df_g["val_loss"], "r-", label="Global MLP Val")
        ax1.plot(df_l["epoch"], df_l["train_loss"], "b--", label="Patch MLP Train")
        ax1.plot(df_l["epoch"], df_l["val_loss"], "b-", label="Patch MLP Val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.set_title("Q1(a): Training & Validation Loss")
        ax1.legend()

        ax2.plot(df_g["epoch"], df_g["train_acc"] * 100, "r--", label="Global MLP Train")
        ax2.plot(df_g["epoch"], df_g["val_acc"] * 100, "r-", label="Global MLP Val")
        ax2.plot(df_l["epoch"], df_l["train_acc"] * 100, "b--", label="Patch MLP Train")
        ax2.plot(df_l["epoch"], df_l["val_acc"] * 100, "b-", label="Patch MLP Val")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Q1(a): Training & Validation Accuracy")
        ax2.legend()

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig1_q1a_learning_curves.png"), dpi=300)
        plt.close()
        print("Generated fig1_q1a_learning_curves.png")

    # 2. Q1(b) Memorization vs Structure Trajectory
    mem_csv = os.path.join(q1b_dir, "memorization_trajectory.csv")
    if os.path.exists(mem_csv):
        df_mem = pd.read_csv(mem_csv)
        fig, ax = plt.subplots(figsize=(6.2, 3.3))
        ax.plot(df_mem["epoch"], df_mem["train_acc"] * 100, "m-", label="Train Acc (50% Noisy Labels)")
        ax.plot(df_mem["epoch"], df_mem["val_acc"] * 100, "g-", label="Validation Acc (100% Clean Labels)")

        peak_idx = int(df_mem["val_acc"].idxmax())
        peak_epoch = int(df_mem.loc[peak_idx, "epoch"])
        peak_val = float(df_mem.loc[peak_idx, "val_acc"] * 100)
        ax.axvline(x=peak_epoch, color="gray", linestyle=":", label=f"Peak Clean Val (Epoch {peak_epoch})")
        ax.annotate(
            f"Peak Generalization\n({peak_val:.1f}% @ Ep {peak_epoch})",
            xy=(peak_epoch, peak_val),
            xytext=(min(peak_epoch + 3, df_mem["epoch"].max() - 4), max(peak_val - 12, 15)),
            arrowprops=dict(facecolor="black", arrowstyle="->"),
            fontsize=8.5,
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Q1(b): Memorization Trajectory Under 50% Corrupted Labels")
        ax.legend(loc="upper left")
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig2_q1b_memorization_trajectory.png"), dpi=300)
        plt.close()
        print("Generated fig2_q1b_memorization_trajectory.png")


def plot_q2_assets(q2a_dir="./outputs/q2a", q2b_dir="./outputs/q2b", q2c_dir="./outputs/q2c", out_dir="./report_assets"):
    os.makedirs(out_dir, exist_ok=True)
    p2a = os.path.join(q2a_dir, "q2a_results.json")
    p2b = os.path.join(q2b_dir, "q2b_results.json")
    p2c = os.path.join(q2c_dir, "q2c_results.json")

    if os.path.exists(p2a) and os.path.exists(p2b) and os.path.exists(p2c):
        with open(p2a) as f:
            r2a = json.load(f)
        with open(p2b) as f:
            r2b = json.load(f)
        with open(p2c) as f:
            r2c = json.load(f)

        cnn_accs = [
            r2a["CNN"]["test_acc"] * 100,
            r2b["CNN_Permuted"]["test_acc"] * 100,
            r2c["CNN_Patch_Permuted"]["test_acc"] * 100,
        ]
        mlp_accs = [
            r2a["MLP"]["test_acc"] * 100,
            r2b["MLP_Permuted"]["test_acc"] * 100,
            r2c["MLP_Patch_Permuted"]["test_acc"] * 100,
        ]
        cnn_ece = [
            r2a["CNN"]["test_ece"],
            r2b["CNN_Permuted"]["test_ece"],
            r2c["CNN_Patch_Permuted"]["test_ece"],
        ]
        mlp_ece = [
            r2a["MLP"]["test_ece"],
            r2b["MLP_Permuted"]["test_ece"],
            r2c["MLP_Patch_Permuted"]["test_ece"],
        ]

        labels = ["Clean\nCIFAR-10", "Pixel\nPermuted", "8x8 Patch\nPermuted"]
        x = np.arange(len(labels))
        width = 0.35

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
        b1 = ax1.bar(x - width / 2, cnn_accs, width, label="Matched CNN (~539k)", color="#2b5c8f")
        b2 = ax1.bar(x + width / 2, mlp_accs, width, label="Matched MLP (~538k)", color="#d95f02")
        ax1.set_ylabel("Official Test Accuracy (%)")
        ax1.set_title("Q2(a-c): Test Accuracy Under Perturbations")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, max(cnn_accs + mlp_accs) + 12)
        ax1.legend()
        for rect in b1 + b2:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

        e1 = ax2.bar(x - width / 2, cnn_ece, width, label="Matched CNN", color="#2b5c8f")
        e2 = ax2.bar(x + width / 2, mlp_ece, width, label="Matched MLP", color="#d95f02")
        ax2.set_ylabel("Expected Calibration Error (ECE)")
        ax2.set_title("Q2(c): Calibration Error Across Conditions")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylim(0, max(cnn_ece + mlp_ece) * 1.25 + 0.02)
        ax2.legend()
        for rect in e1 + e2:
            h = rect.get_height()
            ax2.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig3_q2_conditions_bar.png"), dpi=300)
        plt.close()
        print("Generated fig3_q2_conditions_bar.png")


def plot_q3_assets(q3b_dir="./outputs/q3b", q3c_dir="./outputs/q3c", out_dir="./report_assets"):
    os.makedirs(out_dir, exist_ok=True)
    p3b = os.path.join(q3b_dir, "q3b_results.json")
    p3c = os.path.join(q3c_dir, "linear_probe_comparison.csv")

    if os.path.exists(p3b) and os.path.exists(p3c):
        with open(p3b) as f:
            r3b = json.load(f)
        df3c = pd.read_csv(p3c)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.3))

        # Left: Reconstruction MSE vs Linear Probe Test Accuracy
        x = np.arange(len(df3c))
        ax1_twin = ax1.twinx()
        bars = ax1.bar(x - 0.18, df3c["linear_probe_test_acc"] * 100, 0.36, color="#1b9e77", label="Linear Probe Acc (%)")
        line = ax1_twin.plot(x + 0.18, df3c["clean_test_mse"], "ko-", linewidth=2, label="Test Recon MSE")
        ax1.set_xticks(x)
        ax1.set_xticklabels(df3c["model"], rotation=15)
        ax1.set_ylabel("Linear Probe Test Acc (%)", color="#1b9e77")
        ax1_twin.set_ylabel("Clean Test Recon MSE", color="black")
        ax1.set_title("Q3(a,c): Reconstruction MSE vs. Linear Probe")
        ax1.set_ylim(0, max(df3c["linear_probe_test_acc"] * 100) + 12)
        for rect in bars:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

        # Right: Q3(b) Downstream Classifier Accuracy Recovery
        conds = ["Clean\nInput", "Noisy\n(σ=0.3)", "Clean AE\nRecon", "Denoising\nAE Recon"]
        accs = [
            r3b["acc_clean"] * 100,
            r3b["acc_corrupted"] * 100,
            r3b["acc_clean_ae_recon"] * 100,
            r3b["acc_dae_recon"] * 100,
        ]
        colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77"]
        b_q3b = ax2.bar(np.arange(4), accs, width=0.55, color=colors)
        ax2.set_xticks(np.arange(4))
        ax2.set_xticklabels(conds)
        ax2.set_ylabel("Fixed CNN Test Accuracy (%)")
        ax2.set_title("Q3(b): DAE Downstream Classification Recovery")
        ax2.set_ylim(0, max(accs) + 14)
        for rect in b_q3b:
            h = rect.get_height()
            ax2.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig4_q3_autoencoder_analysis.png"), dpi=300)
        plt.close()
        print("Generated fig4_q3_autoencoder_analysis.png")


def plot_q4_assets(q4a_dir="./outputs/q4a", q4b_dir="./outputs/q4b", q4c_dir="./outputs/q4c", out_dir="./report_assets"):
    os.makedirs(out_dir, exist_ok=True)
    svm_csv = os.path.join(q4a_dir, "svm_sweep_results.csv")

    if os.path.exists(svm_csv):
        df = pd.read_csv(svm_csv)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2))

        for kernel, group in df.groupby("kernel"):
            group = group.sort_values("C")
            ax1.plot(group["C"], group["val_acc"] * 100, marker="o", label=f"Kernel: {kernel}")
            ax2.plot(group["C"], group["sv_fraction"], marker="s", label=f"Kernel: {kernel}")

        ax1.set_xscale("log")
        ax1.set_xlabel("Regularization Parameter C (log scale)")
        ax1.set_ylabel("Validation Accuracy (%)")
        ax1.set_title("Q4(a): SVM Validation Accuracy vs C")
        ax1.legend()

        ax2.set_xscale("log")
        ax2.set_xlabel("Regularization Parameter C (log scale)")
        ax2.set_ylabel("Support Vector Fraction ($N_{SV}/N_{train}$)")
        ax2.set_title("Q4(a): Support Vector Fraction vs C")
        ax2.legend()

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig5_q4a_svm_sweep.png"), dpi=300)
        plt.close()
        print("Generated fig5_q4a_svm_sweep.png")

    cm_csv = os.path.join(q4b_dir, "test_confusion_matrix.csv")
    cont_csv = os.path.join(q4c_dir, "test_contingency_table.csv")
    if os.path.exists(cm_csv) and os.path.exists(cont_csv):
        df_cm = pd.read_csv(cm_csv, index_col=0)
        df_cont = pd.read_csv(cont_csv, index_col=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
        im1 = ax1.imshow(df_cm.values, cmap="Blues")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        ax1.set_xticks(range(len(df_cm.columns)))
        ax1.set_yticks(range(len(df_cm.index)))
        ax1.set_xticklabels(df_cm.columns, rotation=45, ha="right", fontsize=7.5)
        ax1.set_yticklabels(df_cm.index, fontsize=7.5)
        ax1.set_xlabel("Predicted Class")
        ax1.set_ylabel("True Class")
        ax1.set_title("Q4(b): Best SVM Test Confusion Matrix")

        im2 = ax2.imshow(df_cont.values, cmap="Greens")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        ax2.set_xticks(range(len(df_cont.columns)))
        ax2.set_yticks(range(len(df_cont.index)))
        ax2.set_xticklabels(df_cont.columns, rotation=45, ha="right", fontsize=7.5)
        ax2.set_yticklabels(df_cont.index, fontsize=7.5)
        ax2.set_xlabel("True CIFAR-10 Class")
        ax2.set_ylabel("K-Means Cluster (k=10)")
        ax2.set_title("Q4(c): Test Cluster-to-Class Contingency Matrix")

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig6_q4bc_confusion_and_contingency.png"), dpi=300)
        plt.close()
        print("Generated fig6_q4bc_confusion_and_contingency.png")


def main():
    plot_q1_assets()
    plot_q2_assets()
    plot_q3_assets()
    plot_q4_assets()


if __name__ == "__main__":
    main()
