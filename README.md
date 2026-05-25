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
```

## Installation

Clone the repository and install the required Python packages.

```bash
git clone https://github.com/ArkaB-DS/DP-GRAMS.git
cd DP-GRAMS

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The main dependencies are `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `statsmodels`, and `diffprivlib`.

## What is included

### Private mode estimation

The core implementation of DP-GRAMS is in:

```text
main_scripts/dp_grams.py
```

The corresponding non-private mean shift baseline is in:

```text
main_scripts/ms.py
```

Synthetic mode-estimation experiments include:

```bash
python synthetic_data_apps/bivariate_4mix_with_init.py
python synthetic_data_apps/bivariate_5mix.py
```

These scripts reproduce the Gaussian-mixture and heavier-tailed mixture experiments from the paper.

### Private modal regression

The modal regression experiments use private partial mean shift.

```bash
python synthetic_data_apps/modal_reg_sin.py
python synthetic_data_apps/modal_reg_3.py
```

Supporting implementations are in:

```text
synthetic_data_apps/pms.py
synthetic_data_apps/dp_pms.py
```

### Private modal clustering

The clustering pipeline is implemented in:

```text
real_data_scripts/dp_grams_c.py
```

Example real-data and benchmark scripts include:

```bash
python real_data_scripts/blobs_compare_centroids.py
python real_data_scripts/digits_compare_centroids.py
python real_data_scripts/mnist_compare_centroids_subsampled.py
python real_data_scripts/geneCancer_grid.py
```

These scripts compare DP-GRAMS-C with non-private mean shift, `k`-means, and DP-`k`-means baselines.

## Outputs

Most scripts save figures, CSV summaries, and text summaries under `results/`, with subfolders corresponding to each experiment.

Typical outputs include:

- mode-estimation visualizations,
- privacy--utility curves,
- runtime summaries,
- clustering metrics such as ARI, NMI, and centroid MSE,
- modal-regression oracle MSE tables.

## Notes

- Random seeds are set inside the experiment scripts for reproducibility.
- Some real-data experiments may require downloading or locally preparing the corresponding datasets before running.
- DP-`k`-means baselines require `diffprivlib`.
- Larger experiments, especially MNIST and Cancer RNA-Seq scripts, may take longer than the small synthetic examples.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@article{bhattacharjee2026dpgrams,
  title   = {Differentially Private Nonparametric Modal Learning with Applications to Regression and Clustering},
  author  = {Bhattacharjee, Arkajyoti and Auddy, Arnab},
  year    = {2026},
  note    = {Manuscript}
}
```

## License

No license file is currently included. Please contact the authors before reusing or redistributing substantial parts of the code.
