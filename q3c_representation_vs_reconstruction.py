import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import pandas as pd

from dataset import get_cifar10_dataloaders, set_global_seed
from q3_autoencoders.models import ConvAutoencoder
from q3_autoencoders.train_cae import _eval_mse
from q3_autoencoders.linear_probe import extract_latent_features, train_and_eval_linear_probe


def main():
    parser = argparse.ArgumentParser(description="Q3(c) Class Information in Representations vs Reconstruction Quality")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q3c")
    parser.add_argument("--q3a_dir", type=str, default="./outputs/q3a")
    parser.add_argument("--q3b_dir", type=str, default="./outputs/q3b")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    print("\n=======================================================")
    print("  Q3(c) LINEAR PROBE: Class Information vs Reconstruction")
    print("=======================================================")

    train_l, val_l, test_l, seed = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=256,
        split_file="./split_indices.json",
    )
    set_global_seed(seed)

    models_to_test = [
        {"name": "CAE_b32", "bottleneck": 32, "ckpt": os.path.join(args.q3a_dir, "cae_b32_best.pth")},
        {"name": "CAE_b128", "bottleneck": 128, "ckpt": os.path.join(args.q3a_dir, "cae_b128_best.pth")},
        {"name": "CAE_b512", "bottleneck": 512, "ckpt": os.path.join(args.q3a_dir, "cae_b512_best.pth")},
        {"name": "DAE_b128", "bottleneck": 128, "ckpt": os.path.join(args.q3b_dir, "dae_best.pth")},
    ]

    summary = []
    mse_criterion = nn.MSELoss()

    for item in models_to_test:
        name = item["name"]
        b_dim = item["bottleneck"]
        ckpt = item["ckpt"]

        ae = ConvAutoencoder(bottleneck_dim=b_dim).to(device)
        if os.path.exists(ckpt):
            ae.load_state_dict(torch.load(ckpt, map_location=device))
        else:
            print(f"Notice: Checkpoint {ckpt} not found. Running with initialized weights.")

        clean_val_mse = _eval_mse(ae, val_l, mse_criterion, device)
        clean_test_mse = _eval_mse(ae, test_l, mse_criterion, device)

        print(f"\nExtracting frozen latent features for {name} (Dim={b_dim})...")
        train_feats, train_y = extract_latent_features(ae, train_l, device)
        val_feats, val_y = extract_latent_features(ae, val_l, device)
        test_feats, test_y = extract_latent_features(ae, test_l, device)

        val_acc, test_acc = train_and_eval_linear_probe(
            train_feats, train_y, val_feats, val_y, test_feats, test_y,
            in_features=b_dim, epochs=25, lr=1e-2, device=device,
        )
        print(
            f"[{name}] Clean Test MSE: {clean_test_mse:.5f} | "
            f"Linear Probe Val Acc: {val_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%"
        )

        summary.append({
            "model": name,
            "bottleneck_dim": b_dim,
            "clean_val_mse": float(clean_val_mse),
            "clean_test_mse": float(clean_test_mse),
            "linear_probe_val_acc": float(val_acc),
            "linear_probe_test_acc": float(test_acc),
        })

    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(args.output_dir, "linear_probe_comparison.csv"), index=False)
    with open(os.path.join(args.output_dir, "q3c_results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
