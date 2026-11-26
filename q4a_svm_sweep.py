import os
import sys
import argparse
import numpy as np

from q4_svm_clustering.extract_features import main as extract_main
from q4_svm_clustering.svm_grid_search import run_svm_sweep

def main():
    parser = argparse.ArgumentParser(description="Q4(a) SVM C and Kernel Sweep with SV Fraction Tracking")
    parser.add_argument("--roll_number", type=str, default="M26CSE010")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs/q4a")
    parser.add_argument("--features_npz", type=str, default="./outputs/q4/extracted_features.npz")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Ensure features exist
    if not os.path.exists(args.features_npz):
        print(f"Features file {args.features_npz} not found. Running feature extraction...")
        os.makedirs(os.path.dirname(args.features_npz), exist_ok=True)
        from q4_svm_clustering.extract_features import main as run_extract
        sys.argv = ["extract_features.py", "--roll_number", args.roll_number, "--data_dir", args.data_dir, "--output_dir", os.path.dirname(args.features_npz), "--device", args.device]
        run_extract()

    print(f"\n=======================================================")
    print(f"  Q4(a) SVM SWEEP: 5 C Values x 3 Kernels (Linear, RBF, Poly)")
    print(f"=======================================================")

    data = np.load(args.features_npz)
    run_svm_sweep(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        args.output_dir
    )

if __name__ == "__main__":
    main()
