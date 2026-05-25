# gene_pca50.py

import csv
import json
import os
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
BASE_RNG_SEED = 12
PCA_COMPONENTS = 50
PCA_WHITEN = False

DATA_ROOT = Path("data/uci_gene_expression_rnaseq").resolve()
DATA_ROOT.mkdir(parents=True, exist_ok=True)

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/401/gene+expression+cancer+rna+seq.zip"
UCI_ZIP_PATH = DATA_ROOT / "gene_expression_cancer_rna_seq.zip"
EXTRACT_DIR = DATA_ROOT / "extracted"
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path("results/gene_pca50").resolve()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Download / extraction helpers
# ---------------------------------------------------------------------
def download_if_needed(url: str, out_path: Path):
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[download] Found existing archive: {out_path}")
        return
    print(f"[download] Fetching: {url}")
    urllib.request.urlretrieve(url, out_path)
    print(f"[download] Saved -> {out_path}")


def unzip_if_needed(zip_path: Path, extract_dir: Path):
    marker = extract_dir / ".unzipped_ok"
    if marker.exists():
        print(f"[extract] Zip already extracted: {extract_dir}")
        return
    print(f"[extract] Unzipping -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok")
    print("[extract] Unzip done.")


def untar_all_archives(extract_dir: Path):
    marker = extract_dir / ".untar_ok"
    if marker.exists():
        print(f"[extract] Tar archives already extracted: {extract_dir}")
        return

    archives = (
        list(extract_dir.rglob("*.tar.gz"))
        + list(extract_dir.rglob("*.tgz"))
        + list(extract_dir.rglob("*.tar"))
    )

    for arch in archives:
        print(f"[extract] Untarring: {arch.name}")
        mode = "r:gz" if arch.name.endswith((".tar.gz", ".tgz")) else "r"
        with tarfile.open(arch, mode) as tf:
            tf.extractall(arch.parent)

    marker.write_text("ok")
    print("[extract] Tar extraction done.")


def find_data_and_labels_csv(extract_dir: Path):
    data_csvs = list(extract_dir.rglob("data.csv"))
    label_csvs = list(extract_dir.rglob("labels.csv"))
    if data_csvs and label_csvs:
        return data_csvs[0], label_csvs[0]
    raise FileNotFoundError("Could not find data.csv and labels.csv after extraction.")


# ---------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------
def load_gene_dataset(extract_dir: Path):
    data_csv, labels_csv = find_data_and_labels_csv(extract_dir)
    print(f"[data] Using data file:   {data_csv}")
    print(f"[data] Using labels file: {labels_csv}")

    raw = np.genfromtxt(
        data_csv,
        delimiter=",",
        dtype=None,
        encoding="utf-8",
        skip_header=1,
    )

    if raw.dtype.names is not None:
        fields = list(raw.dtype.names)
        numeric_fields = fields[1:]
        X = np.vstack([raw[name].astype(float) for name in numeric_fields]).T
        sample_ids = np.array(raw[fields[0]], dtype=str)
    else:
        raw = np.asarray(raw)
        sample_ids = raw[:, 0].astype(str)
        X = raw[:, 1:].astype(float)

    y_raw = np.genfromtxt(
        labels_csv,
        delimiter=",",
        dtype=str,
        encoding="utf-8",
        skip_header=1,
    )
    if y_raw.ndim == 0:
        y_raw = np.array([str(y_raw)])
    if y_raw.ndim > 1:
        y_raw = y_raw[:, -1]
    y_raw = np.array([s.strip() for s in y_raw], dtype=str)

    class_names = sorted(set(y_raw.tolist()))
    name_to_int = {name: i for i, name in enumerate(class_names)}
    y = np.array([name_to_int[name] for name in y_raw], dtype=int)

    return X, y, y_raw, class_names, sample_ids


# ---------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------
def save_pca_scores_csv(path: Path, X_pca: np.ndarray, y: np.ndarray, y_raw: np.ndarray, sample_ids: np.ndarray):
    header = ["sample_id", "label", "label_id"] + [f"PC{j}" for j in range(1, X_pca.shape[1] + 1)]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(X_pca.shape[0]):
            writer.writerow([sample_ids[i], y_raw[i], int(y[i])] + X_pca[i].tolist())
    print(f"[saved] PCA scores -> {path}")


def save_explained_variance_csv(path: Path, pca: PCA):
    evr = np.asarray(pca.explained_variance_ratio_, dtype=float)
    eig = np.asarray(pca.explained_variance_, dtype=float)
    cumulative = np.cumsum(evr)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["component", "explained_variance", "explained_variance_ratio", "cumulative_explained_variance_ratio"])
        for j in range(len(evr)):
            writer.writerow([j + 1, eig[j], evr[j], cumulative[j]])
    print(f"[saved] Explained variance -> {path}")


def plot_scree(path_png: Path, path_pdf: Path, pca: PCA):
    evr = np.asarray(pca.explained_variance_ratio_, dtype=float)
    cumulative = np.cumsum(evr)
    x = np.arange(1, len(evr) + 1)

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.plot(x, evr, marker="o", linewidth=1.8, markersize=4, label="Individual EVR")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.grid(True, alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(x, cumulative, marker="s", linestyle="--", linewidth=1.8, markersize=4, label="Cumulative EVR")
    ax2.set_ylabel("Cumulative explained variance")
    ax2.set_ylim(0.0, 1.02)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="center right")

    fig.suptitle("Gene Expression PCA Scree Plot: First 50 Components")
    fig.tight_layout()
    fig.savefig(path_png, dpi=160, bbox_inches="tight")
    fig.savefig(path_pdf, dpi=160, bbox_inches="tight")
    plt.show()
    print(f"[saved] Scree plot PNG -> {path_png}")
    print(f"[saved] Scree plot PDF -> {path_pdf}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    download_if_needed(UCI_ZIP_URL, UCI_ZIP_PATH)
    unzip_if_needed(UCI_ZIP_PATH, EXTRACT_DIR)
    untar_all_archives(EXTRACT_DIR)

    X_raw, y, y_raw, class_names, sample_ids = load_gene_dataset(EXTRACT_DIR)
    n, d = X_raw.shape
    print(f"[data] X_raw shape = {X_raw.shape}")
    print(f"[data] classes = {class_names}")

    if PCA_COMPONENTS > min(n, d):
        raise ValueError(
            f"PCA_COMPONENTS={PCA_COMPONENTS} exceeds min(n, d)={min(n, d)}."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    print(f"[pca] Standardized X shape = {X_scaled.shape}")

    pca_50 = PCA(n_components=PCA_COMPONENTS, whiten=PCA_WHITEN, random_state=BASE_RNG_SEED)
    X_pca50 = pca_50.fit_transform(X_scaled)
    print(f"[pca] PCA-50 shape = {X_pca50.shape}")
    print(f"[pca] PCA_WHITEN = {PCA_WHITEN}")
    print(f"[pca] Cumulative EVR at 50 = {np.sum(pca_50.explained_variance_ratio_):.6f}")

    save_pca_scores_csv(
        RESULTS_DIR / "gene_pca50_scores.csv",
        X_pca50,
        y,
        y_raw,
        sample_ids,
    )
    save_explained_variance_csv(
        RESULTS_DIR / "gene_pca50_explained_variance.csv",
        pca_50,
    )
    plot_scree(
        RESULTS_DIR / "gene_pca50_scree_plot.png",
        RESULTS_DIR / "gene_pca50_scree_plot.pdf",
        pca_50,
    )

    np.savez_compressed(
        RESULTS_DIR / "gene_pca50_artifacts.npz",
        X_pca50=X_pca50,
        y=y,
        y_raw=y_raw,
        class_names=np.array(class_names, dtype=str),
        sample_ids=sample_ids,
        explained_variance=pca_50.explained_variance_,
        explained_variance_ratio=pca_50.explained_variance_ratio_,
        singular_values=pca_50.singular_values_,
        mean_scaled=pca_50.mean_,
        components=pca_50.components_,
    )
    print(f"[saved] NPZ artifacts -> {RESULTS_DIR / 'gene_pca50_artifacts.npz'}")

    with open(RESULTS_DIR / "gene_pca50_class_mapping.json", "w") as f:
        json.dump({name: i for i, name in enumerate(class_names)}, f, indent=2, sort_keys=True)
    print(f"[saved] Class mapping -> {RESULTS_DIR / 'gene_pca50_class_mapping.json'}")


if __name__ == "__main__":
    main()
