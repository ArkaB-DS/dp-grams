# DP-GRAMS

Code for **Differentially Private Gradient Ascent for Mode Seeking (DP-GRAMS)**, with applications to private mode estimation, modal regression, and modal clustering.

This repository accompanies the paper:

> *Differentially Private Nonparametric Modal Learning with Applications to Regression and Clustering*

The code includes private and non-private implementations of mean-shift-style mode estimation, partial mean shift for modal regression, and modal clustering pipelines on synthetic and real datasets.

## Repository structure

```text
DP-GRAMS/
├── main_scripts/
│   ├── dp_grams.py              # Main DP-GRAMS implementation
│   ├── dp_grams_beta.py         # Higher-order/smoothness variants
│   ├── ms.py                    # Non-private mean shift
│   ├── bandwidth.py             # Bandwidth utilities
│   ├── merge.py                 # Mode/centroid merging utilities
│   └── mode_matching_mse.py     # Mode matching error computation
│
├── synthetic_data_apps/
│   ├── bivariate_4mix_with_init.py
│   ├── bivariate_5mix.py
│   ├── modal_reg_sin.py
│   ├── modal_reg_3.py
│   ├── dp_pms.py
│   ├── pms.py
│   └── kernel_order4_compare.py
│
├── real_data_scripts/
│   ├── blobs_compare_centroids.py
│   ├── digits_compare_centroids.py
│   ├── mnist_compare_centroids_subsampled.py
│   ├── geneCancer_grid.py
│   ├── dp_grams_c.py
│   └── PCA/helper scripts
│
├── results/                     # Generated figures, tables, and summaries
├── requirements.txt
└── README.md
