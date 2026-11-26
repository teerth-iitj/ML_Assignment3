import argparse
import json
import os
import platform
import subprocess
import sys
import time
import torch

from dataset import extract_seed_from_roll_number


def run_cmd(cmd: str, log_path: str, master_log_handle):
    header = "\n" + "=" * 75 + f"\nRUNNING: {cmd}\n" + "=" * 75 + "\n"
    print(header, end="")
    master_log_handle.write(header)
    master_log_handle.flush()

    t0 = time.time()
    process = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    with open(log_path, "w", encoding="utf-8") as stage_log:
        for line in process.stdout:
            print(line, end="")
            stage_log.write(line)
            master_log_handle.write(line)
    ret = process.wait()
    elapsed = time.time() - t0
    footer = f"\n[Finished in {elapsed:.2f}s | exit code={ret}]\n"
    print(footer, end="")
    master_log_handle.write(footer)
    master_log_handle.flush()

    if ret != 0:
        print(f"Command failed with return code {ret}: {cmd}")
        sys.exit(ret)


def save_config(args, seed):
    os.makedirs("./outputs", exist_ok=True)
    cfg = {
        "student_name": "Teerth Bhardwaj",
        "roll_number": args.roll_number,
        "seed": seed,
        "dataset": "CIFAR-10",
        "split_file": "./split_indices.json",
        "train_size": 45000,
        "val_size": 5000,
        "test_size": 10000,
        "epochs": args.epochs,
        "device": args.device,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "reproduction_command": f"python run_all.py --roll_number {args.roll_number} --epochs {args.epochs} --device {args.device}",
    }
    with open("./outputs/config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def main():
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Master Question-Wise Execution Script for ML Assignment 3")
    parser.add_argument("--roll_number", type=str, default="M26CSE010", help="Student complete roll number")
    parser.add_argument("--data_dir", type=str, default="./data", help="Path to CIFAR-10 data")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs for training neural models")
    parser.add_argument("--device", type=str, default=default_device, help="Execution device (cuda or cpu)")
    parser.add_argument(
        "--question",
        type=str,
        default="all",
        choices=["all", "q1a", "q1b", "q2a", "q2b", "q2c", "q3a", "q3b", "q3c", "q4a", "q4b", "q4c", "plots"],
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[Info] CUDA requested but unavailable; falling back to CPU.")
        args.device = "cpu"

    seed = extract_seed_from_roll_number(args.roll_number)
    save_config(args, seed)
    os.makedirs("./logs", exist_ok=True)

    python_exec = sys.executable
    master_log_path = "./logs/full_run.log"

    with open(master_log_path, "w", encoding="utf-8") as master_log:
        if args.question in ["all", "q1a"]:
            run_cmd(
                f'"{python_exec}" q1a_mlp_inductive_bias.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q1a.log",
                master_log,
            )

        if args.question in ["all", "q1b"]:
            run_cmd(
                f'"{python_exec}" q1b_mlp_memorization.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q1b.log",
                master_log,
            )

        if args.question in ["all", "q2a"]:
            run_cmd(
                f'"{python_exec}" q2a_fair_cnn_vs_mlp.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q2a.log",
                master_log,
            )

        if args.question in ["all", "q2b"]:
            run_cmd(
                f'"{python_exec}" q2b_spatial_disturbance.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q2b.log",
                master_log,
            )

        if args.question in ["all", "q2c"]:
            run_cmd(
                f'"{python_exec}" q2c_confidence_analysis.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q2c.log",
                master_log,
            )

        if args.question in ["all", "q3a"]:
            run_cmd(
                f'"{python_exec}" q3a_autoencoder_bottlenecks.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q3a.log",
                master_log,
            )

        if args.question in ["all", "q3b"]:
            run_cmd(
                f'"{python_exec}" q3b_denoising_downstream.py --roll_number {args.roll_number} --data_dir {args.data_dir} --epochs {args.epochs} --device {args.device}',
                "./logs/q3b.log",
                master_log,
            )

        if args.question in ["all", "q3c"]:
            run_cmd(
                f'"{python_exec}" q3c_representation_vs_reconstruction.py --roll_number {args.roll_number} --data_dir {args.data_dir} --device {args.device}',
                "./logs/q3c.log",
                master_log,
            )

        if args.question in ["all", "q4a"]:
            run_cmd(
                f'"{python_exec}" q4a_svm_sweep.py --roll_number {args.roll_number} --data_dir {args.data_dir} --device {args.device}',
                "./logs/q4a.log",
                master_log,
            )

        if args.question in ["all", "q4b"]:
            run_cmd(
                f'"{python_exec}" q4b_boundary_analysis.py',
                "./logs/q4b.log",
                master_log,
            )

        if args.question in ["all", "q4c"]:
            run_cmd(
                f'"{python_exec}" q4c_clustering_analysis.py',
                "./logs/q4c.log",
                master_log,
            )

        if args.question in ["all", "plots"]:
            run_cmd(
                f'"{python_exec}" generate_report_assets.py',
                "./logs/plots.log",
                master_log,
            )

    print("\n[SUCCESS] Completed execution of requested questions! Logs saved in ./logs/")


if __name__ == "__main__":
    main()
