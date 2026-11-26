import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from dataset import get_cifar10_dataloaders, set_global_seed
from q1_mlp.models import HighCapacityMLP, count_parameters

def main():
    parser = argparse.ArgumentParser(description="Q1(b) MLP Memorization vs Useful Structure Trajectory")
    parser.add_argument("--roll_number", type=str, default="M26CSE010", help="Student complete roll number")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q1b")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--corrupt_prob", type=float, default=0.5, help="Fraction of randomized labels (default: 0.5)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"\n=======================================================")
    print(f"  Q1(b) EXPERIMENT: Fitting Non-Generalizing Examples")
    print(f"  Label Noise Fraction: {args.corrupt_prob*100:.0f}%")
    print(f"=======================================================")

    # 50% randomized labels on training set, 0% on validation and test sets
    train_loader, val_loader, test_loader, seed = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json",
        label_corrupt_prob=args.corrupt_prob
    )
    set_global_seed(seed)

    model = HighCapacityMLP(in_features=3072, hidden_dims=[1024, 512, 256], num_classes=10).to(device)
    print(f"HighCapacityMLP Total Parameters: {count_parameters(model):,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            total_correct += preds.eq(labels).sum().item()
            total_samples += labels.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # Evaluate on 100% CLEAN validation set
        model.eval()
        val_loss, val_correct, val_samples = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_samples += labels.size(0)

        val_loss = val_loss / val_samples
        val_acc = val_correct / val_samples

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_val_model.pth"))

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Acc (50% Noisy): {train_acc*100:.2f}% | Val Acc (Clean): {val_acc*100:.2f}%")

    df = pd.DataFrame(history)
    df.to_csv(os.path.join(args.output_dir, "memorization_trajectory.csv"), index=False)

    # Evaluate on final test set
    test_correct, test_samples = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)
            test_correct += preds.eq(labels).sum().item()
            test_samples += labels.size(0)

    final_test_acc = test_correct / test_samples
    print(f"\nPeak Clean Val Acc (Structure Phase): {best_val_acc*100:.2f}%")
    print(f"Final Train Acc (Memorization Phase):  {train_acc*100:.2f}%")
    print(f"Final Test Accuracy:                   {final_test_acc*100:.2f}%")

    summary = {
        "parameters": count_parameters(model),
        "peak_clean_val_acc": float(best_val_acc),
        "final_train_acc": float(train_acc),
        "final_clean_val_acc": float(val_acc),
        "final_test_acc": float(final_test_acc)
    }
    with open(os.path.join(args.output_dir, "q1b_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
