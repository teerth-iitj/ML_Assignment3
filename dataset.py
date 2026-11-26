import os
import json
import re
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from sklearn.model_selection._split import StratifiedShuffleSplit

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def set_global_seed(seed: int):
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_seed_from_roll_number(roll_number_str: str) -> int:
    """
    Extracts all numeric characters from the roll number string in order.
    Example: 'CS21B042' -> 21042, '2023101054' -> 2023101054.
    """
    digits = re.findall(r'\d', str(roll_number_str))
    if not digits:
        raise ValueError(f"No numeric characters found in roll number: {roll_number_str}")
    seed = int("".join(digits))
    return seed

def get_or_create_split_indices(
    dataset_targets,
    seed: int,
    split_path: str = "split_indices.json",
    train_size: int = 45000,
    val_size: int = 5000
):
    """
    Creates or loads a stratified split of 45,000 train and 5,000 validation indices.
    """
    if os.path.exists(split_path):
        with open(split_path, "r") as f:
            data = json.load(f)
            train_idx = data["train_indices"]
            val_idx = data["val_indices"]
            print(f"Loaded existing stratified split from {split_path}")
            return train_idx, val_idx

    print(f"Creating stratified split with seed={seed} (train={train_size}, val={val_size})...")
    targets = np.array(dataset_targets)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, train_size=train_size, random_state=seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(targets)), targets))
    
    train_idx = train_idx.tolist()
    val_idx = val_idx.tolist()

    # Save split for reproducibility
    os.makedirs(os.path.dirname(os.path.abspath(split_path)), exist_ok=True)
    with open(split_path, "w") as f:
        json.dump({
            "seed": seed,
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "train_indices": train_idx,
            "val_indices": val_idx
        }, f, indent=2)
    print(f"Saved split indices to {split_path}")
    return train_idx, val_idx

class CustomSubset(Dataset):
    """
    A Dataset subset that applies a specific transform and optional label override.
    """
    def __init__(self, subset_dataset, transform=None, label_corrupt_prob=0.0, seed=42):
        self.dataset = subset_dataset
        self.transform = transform
        self.label_corrupt_prob = label_corrupt_prob
        self.num_classes = 10
        
        # Precompute corrupted labels if requested (for Q1b memorization)
        if isinstance(self.dataset, Subset) and hasattr(self.dataset.dataset, "targets"):
            base_targets = self.dataset.dataset.targets
            orig_labels = [int(base_targets[idx]) for idx in self.dataset.indices]
        elif hasattr(self.dataset, "targets"):
            orig_labels = [int(t) for t in self.dataset.targets]
        else:
            orig_labels = [int(self.dataset[i][1]) for i in range(len(self.dataset))]

        self.labels = []
        rng = np.random.RandomState(seed)
        for orig_label in orig_labels:
            if label_corrupt_prob > 0.0 and rng.rand() < label_corrupt_prob:
                corrupted = int(rng.randint(0, self.num_classes))
                self.labels.append(corrupted)
            else:
                self.labels.append(orig_label)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

def get_cifar10_dataloaders(
    data_dir: str = "./data",
    roll_number: str = "M26CSE010",
    batch_size: int = 128,
    num_workers: int = 2,
    normalize: bool = True,
    split_file: str = "./split_indices.json",
    label_corrupt_prob: float = 0.0
):
    """
    Prepares standard Train (45k), Validation (5k), and Test (10k) DataLoaders.
    Strictly adheres to:
    - 45,000 train / 5,000 val stratified split.
    - Official 10,000 test set untouched during model selection.
    """
    seed = extract_seed_from_roll_number(roll_number)

    transform_list = [transforms.ToTensor()]
    if normalize:
        transform_list.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    base_transform = transforms.Compose(transform_list)

    # Base dataset without transform for subset wrapping
    raw_trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
    raw_testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True)

    train_idx, val_idx = get_or_create_split_indices(
        raw_trainset.targets, seed=seed, split_path=split_file
    )

    # Train subset (optional label corruption for Q1b)
    train_subset_raw = Subset(raw_trainset, train_idx)
    train_dataset = CustomSubset(
        train_subset_raw, 
        transform=base_transform, 
        label_corrupt_prob=label_corrupt_prob, 
        seed=seed
    )

    # Validation subset (always clean labels!)
    val_subset_raw = Subset(raw_trainset, val_idx)
    val_dataset = CustomSubset(val_subset_raw, transform=base_transform, label_corrupt_prob=0.0)

    # Test dataset (always clean!)
    test_dataset = CustomSubset(raw_testset, transform=base_transform, label_corrupt_prob=0.0)

    effective_workers = 0 if (os.name == "nt" and not torch.cuda.is_available()) else num_workers
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=effective_workers, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=effective_workers, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=effective_workers, pin_memory=use_pin_memory)

    return train_loader, val_loader, test_loader, seed
