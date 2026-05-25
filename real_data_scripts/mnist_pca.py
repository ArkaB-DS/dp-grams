#!/usr/bin/env python3
"""
mnist_pca.py

Purpose:
    Load the full MNIST dataset, run PCA on all 70,000 images,
    and plot a scree plot for the FIRST 50 principal components.

Important:
    - PCA is computed on the full dataset.
    - The plot is both saved and displayed.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
REQUIRED_KEYS = {"x_train", "y_train", "x_test", "y_test"}


def is_valid_mnist_npz(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False

    if not zipfile.is_zipfile(path):
        return False

    try:
        with np.load(path, allow_pickle=False) as data:
            if not REQUIRED_KEYS.issubset(set(data.files)):
                return False
            if data["x_train"].shape != (60000, 28, 28):
                return False
            if data["y_train"].shape != (60000,):
                return False
            if data["x_test"].shape != (10000, 28, 28):
                return False
            if data["y_test"].shape != (10000,):
                return False
    except Exception:
        return False

    return True


def download_mnist_npz(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix="mnist_",
        suffix=".npz",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        print(f"[data] Downloading MNIST from: {MNIST_NPZ_URL}", flush=True)
        print(f"[data] Temporary file: {tmp_path}", flush=True)

        urllib.request.urlretrieve(MNIST_NPZ_URL, tmp_path)

        if not is_valid_mnist_npz(tmp_path):
            raise RuntimeError(
                "Downloaded file is not a valid MNIST .npz file."
            )

        tmp_path.replace(path)
        print(f"[data] Saved valid MNIST file to: {path}", flush=True)

    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Could not download MNIST. Check your internet connection and rerun."
        ) from exc

    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def ensure_mnist_npz(path: Path, force_download: bool = False) -> None:
    if force_download and path.exists():
        print(f"[data] Force-download requested; deleting: {path}", flush=True)
        path.unlink()

    if is_valid_mnist_npz(path):
        print(f"[data] Using valid existing file: {path}", flush=True)
        return

    if path.exists():
        bad_path = path.with_suffix(path.suffix + ".bad")
        print(f"[data] Existing file is invalid/corrupt: {path}", flush=True)
        print(f"[data] Moving bad file to: {bad_path}", flush=True)

        if bad_path.exists():
            bad_path.unlink()

        path.replace(bad_path)

    download_mnist_npz(path)


def load_full_mnist(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as data:
        x_train = data["x_train"]
        x_test = data["x_test"]

    X = np.concatenate([x_train, x_test], axis=0)
    X = X.reshape(X.shape[0], -1).astype(np.float64) / 255.0

    print(f"[data] Loaded full MNIST matrix with shape: {X.shape}", flush=True)
    return X


def pca_scree_from_covariance(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, d = X.shape

    print("[pca] Centering full MNIST data...", flush=True)
    X_centered = X - np.mean(X, axis=0)

    print("[pca] Building covariance matrix...", flush=True)
    cov = (X_centered.T @ X_centered) / float(n - 1)

    print("[pca] Eigendecomposing covariance matrix...", flush=True)
    eigvals = np.linalg.eigvalsh(cov)

    eigvals = eigvals[::-1]
    eigvals = np.maximum(eigvals, 0.0)

    explained_ratio = eigvals / np.sum(eigvals)

    print("[pca] PCA scree values computed.", flush=True)
    return eigvals, explained_ratio


def plot_scree_first_k(
    explained_variance: np.ndarray,
    explained_ratio: np.ndarray,
    out_path: Path,
    k_plot: int = 50,
) -> None:
    k_plot = min(int(k_plot), len(explained_ratio))

    components = np.arange(1, k_plot + 1)
    ratio_first = explained_ratio[:k_plot]
    cumulative_first = np.cumsum(ratio_first)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    line1 = ax1.plot(
        components,
        ratio_first * 100.0,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label="Individual explained variance",
    )

    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Individual explained variance (%)")
    ax1.set_title(f"MNIST PCA Scree Plot — First {k_plot} Components")
    ax1.set_xticks(np.arange(0, k_plot + 1, 5))
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()

    line2 = ax2.plot(
        components,
        cumulative_first * 100.0,
        linestyle="--",
        linewidth=1.8,
        label=f"Cumulative explained variance (first {k_plot})",
    )

    ax2.set_ylabel("Cumulative explained variance within first 50 PCs (%)")
    ax2.set_ylim(0, 101)

    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")

    print(f"[plot] Saved scree plot to: {out_path}", flush=True)

    # Per your rule: always display the plot
    plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run PCA on full MNIST and plot scree plot for first 50 PCs."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/mnist"),
        help="Directory where mnist.npz is stored or downloaded.",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/mnist_pca/mnist_pca_scree_first50.png"),
        help="Output path for the scree plot.",
    )

    parser.add_argument(
        "--k-plot",
        type=int,
        default=50,
        help="Number of leading principal components to display.",
    )

    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Replace existing cached mnist.npz even if it looks valid.",
    )

    args = parser.parse_args()

    mnist_path = args.data_dir / "mnist.npz"

    ensure_mnist_npz(
        path=mnist_path,
        force_download=args.force_download,
    )

    X = load_full_mnist(mnist_path)
    explained_variance, explained_ratio = pca_scree_from_covariance(X)

    plot_scree_first_k(
        explained_variance=explained_variance,
        explained_ratio=explained_ratio,
        out_path=args.out,
        k_plot=args.k_plot,
    )

    print("[done] MNIST PCA scree plot complete.", flush=True)


if __name__ == "__main__":
    main()