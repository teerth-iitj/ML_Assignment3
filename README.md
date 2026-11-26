# Machine Learning Assignment 3: CIFAR-10 Experiments
**MLPs, CNNs, Autoencoders, SVMs, and Clustering on CIFAR-10**  
*CVPR Format Technical Report & Exact Question-Wise Reproduction Codebase*

---


## 🚀 Execution Commands

### 1. Run Everything End-to-End
```bash
python run_all.py --roll_number 26010 --epochs 30 --device cuda
```

### 2. Run Any Specific Question Individually
```bash
# Question 1:
python q1a_mlp_inductive_bias.py --roll_number 26010
python q1b_mlp_memorization.py --roll_number 26010

# Question 2:
python q2a_fair_cnn_vs_mlp.py --roll_number 26010
python q2b_spatial_disturbance.py --roll_number 26010
python q2c_confidence_analysis.py --roll_number 26010

# Question 3:
python q3a_autoencoder_bottlenecks.py --roll_number 26010
python q3b_denoising_downstream.py --roll_number 26010
python q3c_representation_vs_reconstruction.py --roll_number 26010

# Question 4:
python q4a_svm_sweep.py --roll_number 26010
python q4b_boundary_analysis.py
python q4c_clustering_analysis.py
# (or equivalently: python clustering_analysis_4c.py)

# Generate publication plots:
python generate_report_assets.py
```
