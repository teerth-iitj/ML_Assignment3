import os
import sys
import argparse
import json
import torch

from dataset import get_cifar10_dataloaders, set_global_seed
from q2_cnn_vs_mlp.models import MatchedCNN, MatchedMLP, count_parameters
from q2_cnn_vs_mlp.train_all_conditions import train_single_model


def main():
    parser = argparse.ArgumentParser(description="Q2(a) Parameter-Matched CNN vs MLP Fair Comparison")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q2a")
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
        split_file="./split_indices.json",
    )
    set_global_seed(seed)

    cnn = MatchedCNN(num_classes=10).to(device)
    mlp = MatchedMLP(in_features=3072, hidden_dims=[170, 85], num_classes=10).to(device)

    print("\n=======================================================")
    print("  Q2(a) FAIR COMPARISON (Matched Parameter Budget)")
    print("=======================================================")
    print(f"CNN Parameters: {count_parameters(cnn):,}")
    print(f"MLP Parameters: {count_parameters(mlp):,}")

    print("\n--- Training Matched CNN ---")
    cnn_res = train_single_model(cnn, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "cnn"))

    print("\n--- Training Matched MLP ---")
    mlp_res = train_single_model(mlp, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "mlp"))

    print("\n================== RESULTS ==================")
    print(f"Matched CNN | Val Acc: {cnn_res['best_val_acc']*100:.2f}% | Test Acc: {cnn_res['test_acc']*100:.2f}% | Test ECE: {cnn_res['test_ece']:.4f}")
    print(f"Matched MLP | Val Acc: {mlp_res['best_val_acc']*100:.2f}% | Test Acc: {mlp_res['test_acc']*100:.2f}% | Test ECE: {mlp_res['test_ece']:.4f}")

    results = {
        "CNN": {
            "params": count_parameters(cnn),
            "val_acc": cnn_res["best_val_acc"],
            "test_acc": cnn_res["test_acc"],
            "test_ece": cnn_res["test_ece"],
            "confidence_correct": cnn_res["confidence_correct"],
            "confidence_error": cnn_res["confidence_error"],
        },
        "MLP": {
            "params": count_parameters(mlp),
            "val_acc": mlp_res["best_val_acc"],
            "test_acc": mlp_res["test_acc"],
            "test_ece": mlp_res["test_ece"],
            "confidence_correct": mlp_res["confidence_correct"],
            "confidence_error": mlp_res["confidence_error"],
        },
    }
    with open(os.path.join(args.output_dir, "q2a_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
