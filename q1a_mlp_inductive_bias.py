import os
import sys
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from dataset import get_cifar10_dataloaders, set_global_seed
from q1_mlp.models import StandardMLP, LocallyConnectedPatchMLP, count_parameters

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total

def main():
    parser = argparse.ArgumentParser(description="Q1(a) MLP Inductive Bias vs Overparameterization")
    parser.add_argument("--roll_number", type=str, default="M26CSE010", help="Student complete roll number")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q1a")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    train_loader, val_loader, test_loader, seed = get_cifar10_dataloaders(
        data_dir=args.data_dir,
        roll_number=args.roll_number,
        batch_size=args.batch_size,
        split_file="./split_indices.json"
    )
    set_global_seed(seed)

    # Model A: Global Standard MLP (~580k params)
    model_global = StandardMLP(hidden_dims=[180, 110, 60], dropout=0.1).to(device)
    # Model B: Locally-Connected Patch MLP (No weight sharing, ~580k params)
    model_local = LocallyConnectedPatchMLP(patch_size=8, patch_out_dim=64, hidden_dims=[310, 190], dropout=0.1).to(device)

    models = {
        "Global_MLP": model_global,
        "Locally_Connected_Patch_MLP": model_local
    }

    print(f"\n=======================================================")
    print(f"  Q1(a) EXPERIMENT: Global MLP vs. Locally Connected MLP")
    print(f"=======================================================")
    print(f"Global MLP Parameters:            {count_parameters(model_global):,}")
    print(f"Locally Connected MLP Parameters: {count_parameters(model_local):,}")

    criterion = nn.CrossEntropyLoss()
    summary = {}

    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = 0.0
        best_state = None
        history = []

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc
            })

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict().copy()

            if epoch % 5 == 0 or epoch == args.epochs:
                print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train: {train_acc*100:.2f}% | Val: {val_acc*100:.2f}%")

        # Save history CSV
        df = pd.DataFrame(history)
        df.to_csv(os.path.join(args.output_dir, f"{name}_history.csv"), index=False)

        # Evaluate selected model ONCE on test set
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(args.output_dir, f"{name}_best.pth"))
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"[{name}] Best Val Acc: {best_val_acc*100:.2f}% | Final Test Acc: {test_acc*100:.2f}%")

        summary[name] = {
            "parameters": count_parameters(model),
            "best_val_acc": float(best_val_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc)
        }

    with open(os.path.join(args.output_dir, "q1a_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Q1(a) results to {os.path.join(args.output_dir, 'q1a_results.json')}")

if __name__ == "__main__":
    main()
