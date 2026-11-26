import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from dataset import get_cifar10_dataloaders, extract_seed_from_roll_number, set_global_seed
from q2_cnn_vs_mlp.models import MatchedCNN, MatchedMLP, count_parameters
from q2_cnn_vs_mlp.spatial_perturb import FixedPixelPermutation
from q2_cnn_vs_mlp.train_all_conditions import apply_transform_to_loaders, train_single_model

def main():
    parser = argparse.ArgumentParser(description="Q2(b) Spatially Disturbed CIFAR-10 (Fixed Pixel Permutation)")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q2b")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    seed = extract_seed_from_roll_number(args.roll_number)
    set_global_seed(seed)

    print(f"\n=======================================================")
    print(f"  Q2(b) SPATIAL DISTURBANCE: Fixed 1024 Pixel Permutation")
    print(f"  Pre-Stated Expectation:")
    print(f"  - MLP: Invariant to coordinate ordering (accuracy delta ~0%)")
    print(f"  - CNN: Destroys 2D local adjacency (accuracy collapses)")
    print(f"=======================================================")

    train_l, val_l, test_l, _ = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json"
    )

    # Apply identical fixed pixel permutation across train, val, and test
    perturb = FixedPixelPermutation(seed=seed)
    train_l, val_l, test_l = apply_transform_to_loaders(train_l, val_l, test_l, perturb)

    # Train CNN on permuted data
    print("\n--- Training Matched CNN on Permuted CIFAR-10 ---")
    cnn = MatchedCNN(num_classes=10).to(device)
    cnn_res = train_single_model(cnn, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "cnn_permuted"))

    # Train MLP on permuted data
    print("\n--- Training Matched MLP on Permuted CIFAR-10 ---")
    mlp = MatchedMLP(in_features=3072, hidden_dims=[170, 85], num_classes=10).to(device)
    mlp_res = train_single_model(mlp, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "mlp_permuted"))

    results = {
        "CNN_Permuted": {
            "val_acc": cnn_res["best_val_acc"],
            "test_acc": cnn_res["test_acc"],
            "test_ece": cnn_res["test_ece"]
        },
        "MLP_Permuted": {
            "val_acc": mlp_res["best_val_acc"],
            "test_acc": mlp_res["test_acc"],
            "test_ece": mlp_res["test_ece"]
        }
    }
    with open(os.path.join(args.output_dir, "q2b_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Q2(b) results to {os.path.join(args.output_dir, 'q2b_results.json')}")

if __name__ == "__main__":
    main()
