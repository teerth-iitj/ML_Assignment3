import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import pandas as pd

from dataset import get_cifar10_dataloaders, set_global_seed
from q3_autoencoders.models import ConvAutoencoder, count_parameters
from q3_autoencoders.train_cae import train_autoencoder

def main():
    parser = argparse.ArgumentParser(description="Q3(a) 3 Autoencoders with Clearly Separated Bottleneck Capacities")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q3a")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    train_l, val_l, test_l, seed = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json"
    )
    set_global_seed(seed)

    # 3 clearly separated bottleneck sizes: 32 (small), 128 (medium), 512 (large)
    bottlenecks = [32, 128, 512]
    results = {}

    print(f"\n=======================================================")
    print(f"  Q3(a) CONVOLUTIONAL AUTOENCODER BOTTLENECK SWEEP")
    print(f"=======================================================")

    for b_dim in bottlenecks:
        print(f"\n--- Training CAE with Bottleneck Dim = {b_dim} ---")
        model = ConvAutoencoder(bottleneck_dim=b_dim).to(device)
        res = train_autoencoder(
            model, train_l, val_l, test_l, args.epochs, args.lr, device,
            os.path.join(args.output_dir, f"cae_b{b_dim}")
        )
        results[f"CAE_{b_dim}"] = {
            "bottleneck_dim": b_dim,
            "parameters": res["params"],
            "val_mse": res["best_val_mse"],
            "test_mse": res["test_mse"]
        }
        pd.DataFrame(res["history"]).to_csv(os.path.join(args.output_dir, f"cae_b{b_dim}_history.csv"), index=False)

    print("\n================== Q3(a) SUMMARY ==================")
    for k, v in results.items():
        print(f"{k:<10} | Params: {v['parameters']:,} | Val MSE: {v['val_mse']:.5f} | Test MSE: {v['test_mse']:.5f}")

    with open(os.path.join(args.output_dir, "q3a_results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
