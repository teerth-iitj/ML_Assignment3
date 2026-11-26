import os
import sys
import argparse
import joblib
import numpy as np

from q4_svm_clustering.boundary_analysis import analyze_difficult_pairs

def main():
    parser = argparse.ArgumentParser(description="Q4(b) Hard Class Pairs, Support Vectors & Boundary Analysis")
    parser.add_argument("--features_npz", type=str, default="./outputs/q4/extracted_features.npz")
    parser.add_argument("--svm_model", type=str, default="./outputs/q4a/best_svm_model.joblib")
    parser.add_argument("--scaler", type=str, default="./outputs/q4a/scaler.joblib")
    parser.add_argument("--output_dir", type=str, default="./outputs/q4b")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.features_npz) or not os.path.exists(args.svm_model):
        print("Please run q4a_svm_sweep.py first to train the SVM model.")
        sys.exit(1)

    print(f"\n=======================================================")
    print(f"  Q4(b) DECISION BOUNDARY & SUPPORT VECTOR ANALYSIS")
    print(f"=======================================================")

    data = np.load(args.features_npz)
    svm_model = joblib.load(args.svm_model)
    scaler = joblib.load(args.scaler)

    analyze_difficult_pairs(
        svm_model, scaler,
        data["X_train"], data["y_train"],
        data["X_test"], data["y_test"],
        args.output_dir
    )

if __name__ == "__main__":
    main()
