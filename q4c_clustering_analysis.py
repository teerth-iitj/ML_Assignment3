import os
import sys
import argparse
import numpy as np

from q4_svm_clustering.clustering_analysis import run_clustering_and_compare

def main():
    parser = argparse.ArgumentParser(description="Q4(c) Clustering Analysis: ARI, NMI, Contingency Table & SVM Disagreement")
    parser.add_argument("--features_npz", type=str, default="./outputs/q4/extracted_features.npz")
    parser.add_argument("--svm_model", type=str, default="./outputs/q4a/best_svm_model.joblib")
    parser.add_argument("--output_dir", type=str, default="./outputs/q4c")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.features_npz) or not os.path.exists(args.svm_model):
        print("Please run q4a_svm_sweep.py first so that features and the best SVM model exist.")
        sys.exit(1)

    print(f"\n=======================================================")
    print(f"  Q4(c) UNSUPERVISED CLUSTERING & SVM DISAGREEMENT")
    print(f"=======================================================")

    data = np.load(args.features_npz)
    run_clustering_and_compare(
        data["X_train"], data["y_train"],
        data["X_val"], data["y_val"],
        data["X_test"], data["y_test"],
        args.svm_model,
        args.output_dir
    )

if __name__ == "__main__":
    main()
