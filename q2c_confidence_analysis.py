import os
import sys
import argparse
import json
import torch

from dataset import get_cifar10_dataloaders, extract_seed_from_roll_number, set_global_seed
from q2_cnn_vs_mlp.models import MatchedCNN, MatchedMLP, count_parameters
from q2_cnn_vs_mlp.spatial_perturb import FixedPatchPermutation
from q2_cnn_vs_mlp.train_all_conditions import apply_transform_to_loaders, train_single_model


def main():
    parser = argparse.ArgumentParser(description="Q2(c) 3rd Condition: Patch Permutation & Confidence/ECE Analysis")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q2c")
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

    print("\n=======================================================")
    print("  Q2(c) 3RD CONDITION: 8x8 Patch Permutation & ECE")
    print("  Testing Local Receptive Fields vs. Global 2D Layout")
    print("=======================================================")

    train_l, val_l, test_l, _ = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json",
    )

    # Scramble 16 patches (8x8): local 2D pixel structure is 100% kept, global geometry scrambled
    patch_perturb = FixedPatchPermutation(patch_size=8, seed=seed)
    train_l, val_l, test_l = apply_transform_to_loaders(train_l, val_l, test_l, patch_perturb)

    print("\n--- Training Matched CNN on 8x8 Patch-Permuted CIFAR-10 ---")
    cnn = MatchedCNN(num_classes=10).to(device)
    cnn_res = train_single_model(cnn, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "cnn_patch"))

    print("\n--- Training Matched MLP on 8x8 Patch-Permuted CIFAR-10 ---")
    mlp = MatchedMLP(in_features=3072, hidden_dims=[170, 85], num_classes=10).to(device)
    mlp_res = train_single_model(mlp, train_l, val_l, test_l, args.epochs, args.lr, device, os.path.join(args.output_dir, "mlp_patch"))

    print("\n--- Confidence and Calibration Analysis (Patch Permuted) ---")
    print(f"CNN | Test Acc: {cnn_res['test_acc']*100:.2f}% | ECE: {cnn_res['test_ece']:.4f} | Conf(Correct): {cnn_res['confidence_correct']:.4f} | Conf(Error): {cnn_res['confidence_error']:.4f}")
    print(f"MLP | Test Acc: {mlp_res['test_acc']*100:.2f}% | ECE: {mlp_res['test_ece']:.4f} | Conf(Correct): {mlp_res['confidence_correct']:.4f} | Conf(Error): {mlp_res['confidence_error']:.4f}")

    summary = {
        "CNN_Patch_Permuted": {k: v for k, v in cnn_res.items() if k != "history"},
        "MLP_Patch_Permuted": {k: v for k, v in mlp_res.items() if k != "history"},
    }
    with open(os.path.join(args.output_dir, "q2c_results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
