import os
import sys
import argparse
import json
import torch
import torch.nn as nn

from dataset import get_cifar10_dataloaders, set_global_seed
from q3_autoencoders.models import ConvAutoencoder
from q2_cnn_vs_mlp.models import MatchedCNN
from q3_autoencoders.train_dae import train_denoising_autoencoder, evaluate_classifier_on_inputs

def main():
    parser = argparse.ArgumentParser(description="Q3(b) Denoising Autoencoder & Downstream Classification Impact")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q3b")
    parser.add_argument("--cnn_checkpoint", type=str, default="./outputs/q2a/cnn_best.pth")
    parser.add_argument("--clean_ae_checkpoint", type=str, default="./outputs/q3a/cae_b128_best.pth")
    parser.add_argument("--bottleneck_dim", type=int, default=128)
    parser.add_argument("--noise_sigma", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"\n=======================================================")
    print(f"  Q3(b) DENOISING AUTOENCODER & CLASSIFIER EVALUATION")
    print(f"  Corruption: Additive Gaussian Noise (sigma={args.noise_sigma})")
    print(f"=======================================================")

    train_l, val_l, test_l, seed = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json"
    )
    set_global_seed(seed)

    # 1. Train Denoising Autoencoder
    dae = ConvAutoencoder(bottleneck_dim=args.bottleneck_dim).to(device)
    dae_save_path = os.path.join(args.output_dir, "dae_best.pth")
    train_denoising_autoencoder(dae, train_l, val_l, args.epochs, args.lr, args.noise_sigma, device, dae_save_path)

    # 2. Fixed CNN classifier from Q2
    classifier = MatchedCNN(num_classes=10).to(device)
    if os.path.exists(args.cnn_checkpoint):
        classifier.load_state_dict(torch.load(args.cnn_checkpoint, map_location=device))
        print("Loaded fixed CNN classifier from", args.cnn_checkpoint)
    else:
        print("Warning: CNN checkpoint not found! Initializing randomly or train Q2(a) first.")

    # 3. Clean AE baseline from Q3(a)
    clean_ae = ConvAutoencoder(bottleneck_dim=args.bottleneck_dim).to(device)
    if os.path.exists(args.clean_ae_checkpoint):
        clean_ae.load_state_dict(torch.load(args.clean_ae_checkpoint, map_location=device))
        print("Loaded clean CAE baseline from", args.clean_ae_checkpoint)

    # 4. Compare Classification on the 4 conditions
    acc_clean = evaluate_classifier_on_inputs(classifier, test_l, "clean", None, 0.0, device)
    acc_corrupt = evaluate_classifier_on_inputs(classifier, test_l, "corrupted", None, args.noise_sigma, device)
    acc_clean_ae_recon = evaluate_classifier_on_inputs(classifier, test_l, "recon", clean_ae, args.noise_sigma, device)
    acc_dae_recon = evaluate_classifier_on_inputs(classifier, test_l, "recon", dae, args.noise_sigma, device)

    print("\n================== CLASSIFIER EVALUATION ==================")
    print(f"1. Clean Images:                             {acc_clean*100:.2f}%")
    print(f"2. Corrupted Images (Gaussian sigma={args.noise_sigma}): {acc_corrupt*100:.2f}%")
    print(f"3. Reconstructions from Clean Autoencoder:    {acc_clean_ae_recon*100:.2f}%")
    print(f"4. Reconstructions from Denoising AE:         {acc_dae_recon*100:.2f}%")

    results = {
        "corruption": f"Additive Gaussian Noise (sigma={args.noise_sigma})",
        "acc_clean": float(acc_clean),
        "acc_corrupted": float(acc_corrupt),
        "acc_clean_ae_recon": float(acc_clean_ae_recon),
        "acc_dae_recon": float(acc_dae_recon),
        "denoising_recovers_information": bool(acc_dae_recon > acc_corrupt)
    }

    with open(os.path.join(args.output_dir, "q3b_results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
