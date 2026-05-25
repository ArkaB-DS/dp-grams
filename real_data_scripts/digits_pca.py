# digits_pca.py

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


RESULTS_DIR = "results/digits_pca"
N_COMPONENTS = 50
STANDARDIZE = True
RANDOM_STATE = 41


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main():
    ensure_dir(RESULTS_DIR)

    digits = load_digits()
    X = np.asarray(digits.data, dtype=float)
    y = np.asarray(digits.target, dtype=int)

    n, d = X.shape
    n_components = min(N_COMPONENTS, d, n)

    print(f"[data] Loaded sklearn digits dataset: X shape = {X.shape}, y shape = {y.shape}")
    print("[data] Using full dataset, no subsampling.")
    print(f"[pca] Requested first {N_COMPONENTS} PCs; using n_components = {n_components}")

    if STANDARDIZE:
        print("[scale] Fitting StandardScaler on full digits data...")
        scaler = StandardScaler()
        X_pca_input = scaler.fit_transform(X)
    else:
        print("[scale] STANDARDIZE=False; PCA uses raw pixel values.")
        X_pca_input = X.copy()

    print("[pca] Fitting PCA...")
    pca = PCA(
        n_components=n_components,
        svd_solver="full",
        random_state=RANDOM_STATE,
    )
    pca.fit(X_pca_input)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    pcs = np.arange(1, n_components + 1)

    csv_path = os.path.join(
        RESULTS_DIR,
        "digits_pca_first50_explained_variance.csv",
    )
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "pc",
            "explained_variance_ratio",
            "cumulative_explained_variance",
        ])
        for pc, evr, cum in zip(pcs, explained, cumulative):
            writer.writerow([int(pc), float(evr), float(cum)])

    print(f"[saved] Explained variance CSV -> {csv_path}")

    txt_path = os.path.join(RESULTS_DIR, "digits_pca_first50_summary.txt")
    with open(txt_path, "w") as f:
        f.write("Digits PCA summary\n")
        f.write("------------------\n")
        f.write("Dataset: sklearn.datasets.load_digits\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"y shape: {y.shape}\n")
        f.write(f"Standardized: {STANDARDIZE}\n")
        f.write(f"n_components: {n_components}\n")
        f.write(f"Cumulative variance first 10 PCs: {cumulative[min(9, n_components - 1)]:.8f}\n")
        f.write(f"Cumulative variance first 20 PCs: {cumulative[min(19, n_components - 1)]:.8f}\n")
        f.write(f"Cumulative variance first 50 PCs: {cumulative[-1]:.8f}\n")

    print(f"[saved] Summary TXT -> {txt_path}")

    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    ax1.plot(
        pcs,
        explained,
        marker="o",
        linewidth=1.8,
        markersize=4,
        label="Individual EVR",
    )
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.set_title("Digits PCA Scree Plot: First 50 Components")
    ax1.set_xticks(np.arange(1, n_components + 1, 5))
    ax1.grid(True, alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(
        pcs,
        cumulative,
        marker="s",
        linewidth=1.5,
        markersize=3.5,
        linestyle="--",
        label="Cumulative EVR",
    )
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0.0, 1.02)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="center right",
        frameon=True,
    )

    fig.tight_layout()

    png_path = os.path.join(RESULTS_DIR, "digits_pca_scree_first50.png")
    pdf_path = os.path.join(RESULTS_DIR, "digits_pca_scree_first50.pdf")

    fig.savefig(png_path, dpi=160)
    fig.savefig(pdf_path, dpi=160)

    print(f"[saved] Scree plot PNG -> {png_path}")
    print(f"[saved] Scree plot PDF -> {pdf_path}")

    plt.show()
    plt.close(fig)

    print("\n[cumulative variance]")
    for k in [2, 3, 5, 10, 20, 30, 40, 50]:
        if k <= n_components:
            print(f"  first {k:2d} PCs: {cumulative[k - 1]:.6f}")


if __name__ == "__main__":
    main()