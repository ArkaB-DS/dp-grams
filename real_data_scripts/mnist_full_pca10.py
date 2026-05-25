from __future__ import annotations

import csv
import datetime
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from diffprivlib.models import KMeans as DPKMeans
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from real_data_scripts.dp_grams_c import dpms_private
from main_scripts.mode_matching_mse import mode_matching_mse
from main_scripts.ms import mean_shift
from main_scripts.merge import merge_modes_agglomerative
from main_scripts.bandwidth import silverman_bandwidth

# ---------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------
merge_n_clusters = 10
ms_T = 10
ms_p = 0.1  

delta = 1e-5
base_rng_seed = 41
n_runs = 20

PUBLIC_CANDIDATE_N = 1000
PCA_DIM = 5
PCA_WHITEN = True

results_dir = f"results/mnist_public_candidate_pca{PCA_DIM}_whiten{int(PCA_WHITEN)}"
os.makedirs(results_dir, exist_ok=True)

sns.set(style="whitegrid", context="talk")

eps_modes_list = [0.05, 0.1, 0.2, 0.5, 1.0]

MAX_WORKERS = 1

clip_grid = [0.01, 0.05, 0.1, 0.25]
m_frac_grid = [0.01, 0.05, 0.1, 0.2]
n_runs_hparam = 20
epsilon_hparam = 1.0

# Explicit DP-GRAMS-C defaults for this experiment.
DEFAULT_CLIP_MULTIPLIER = 0.1
DEFAULT_KAPPA_INIT = 4.0
DEFAULT_INIT_EPSILON_FRAC = 0.1
DEFAULT_ETA = 1.0
DEFAULT_BETA_DAP = 3.0
DEFAULT_C_RHO = 2.0
DEFAULT_DAP_SCORE_MULTIPLIER = 1.0
DEFAULT_DAP_GRID_MULTIPLIER = 1.0  # 
DEFAULT_R = None

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def compute_metrics(y_true: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)
    return float(ari), float(nmi)


def timed(func, *args, **kwargs):
    start = time.time()
    out = func(*args, **kwargs)
    return out, time.time() - start


def relabel_clusters(y_true: np.ndarray, y_pred: np.ndarray, n_clusters: int = 10) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=range(n_clusters))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping.get(label, label) for label in y_pred], dtype=int)


def stratified_public_run_split_indices(
    y: np.ndarray,
    n_public: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fixed stratified public/run split.

    Returns
    -------
    public_idx:
        Indices of the public auxiliary candidate set.
    run_idx:
        Indices of the remaining run/evaluation set.
    """
    y = np.asarray(y)
    classes = np.unique(y)
    n_classes = len(classes)

    n_per_class = int(n_public) // n_classes
    remainder = int(n_public) % n_classes

    public_parts = []

    for j, c in enumerate(classes):
        idx_c = np.where(y == c)[0]
        take = n_per_class + (1 if j < remainder else 0)
        if take > len(idx_c):
            raise ValueError(f"Requested {take} public samples for class {c}, but only {len(idx_c)} available.")
        chosen = rng.choice(idx_c, size=take, replace=False)
        public_parts.append(chosen)

    public_idx = np.concatenate(public_parts)
    rng.shuffle(public_idx)

    public_mask = np.zeros(y.shape[0], dtype=bool)
    public_mask[public_idx] = True
    run_idx = np.where(~public_mask)[0]

    rng.shuffle(run_idx)
    return public_idx.astype(int), run_idx.astype(int)


def fit_dpkmeans(X_input: np.ndarray, epsilon: float, random_state: int, n_clusters: int):
    model = DPKMeans(
        n_clusters=n_clusters,
        epsilon=float(epsilon),
        random_state=int(random_state),
    )
    try:
        model.fit(X_input)
        return model
    except Exception:
        mins_local = X_input.min(axis=0)
        maxs_local = X_input.max(axis=0)
        model = DPKMeans(
            n_clusters=n_clusters,
            epsilon=float(epsilon),
            bounds=(mins_local, maxs_local),
            random_state=int(random_state),
        )
        model.fit(X_input)
        return model


def make_2d_view(
    X_in: np.ndarray,
    centers_list: List[np.ndarray],
    true_means_in: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    X_in = np.asarray(X_in, dtype=float)
    true_means_in = np.asarray(true_means_in, dtype=float)

    if X_in.shape[1] >= 2:
        pca2 = PCA(n_components=2, random_state=int(seed))
        X_2d = pca2.fit_transform(X_in)
        true_means_2d = pca2.transform(true_means_in)
        centers_2d_list = [pca2.transform(np.asarray(m, dtype=float)) for m in centers_list]
    else:
        X_2d = np.column_stack([X_in[:, 0], np.zeros(X_in.shape[0])])
        true_means_2d = np.column_stack([true_means_in[:, 0], np.zeros(true_means_in.shape[0])])
        centers_2d_list = [
            np.column_stack([np.asarray(m, dtype=float)[:, 0], np.zeros(np.asarray(m).shape[0])])
            for m in centers_list
        ]

    return X_2d, true_means_2d, centers_2d_list


def inverse_pca_centers(pca_shared: PCA, centers: np.ndarray, d_scaled: int) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.empty((0, d_scaled), dtype=float)
    return pca_shared.inverse_transform(np.atleast_2d(centers))


def centroid_mse_scaled(
    pca_shared: PCA,
    centers_repr: np.ndarray,
    true_means_scaled: np.ndarray,
) -> float:
    centers_scaled = inverse_pca_centers(
        pca_shared=pca_shared,
        centers=centers_repr,
        d_scaled=true_means_scaled.shape[1],
    )
    return float(mode_matching_mse(true_means_scaled.copy(), centers_scaled.copy()))


def candidate_scoring_diagnostic(n_candidates: int, n_run: int, d: int) -> Dict[str, float]:
    pairs = int(n_candidates) * int(n_run)
    dense_gib = float(pairs) * 8.0 / float(1024 ** 3)
    coord_ops = int(pairs) * int(d)
    return {
        "n_candidates": int(n_candidates),
        "n_run": int(n_run),
        "d": int(d),
        "pairs": int(pairs),
        "dense_gib": float(dense_gib),
        "coord_ops": int(coord_ops),
    }


def init_info_summary(init_info) -> Dict[str, object]:
    """Safely extract known DP-GRAMS init-info diagnostics if present."""
    if init_info is None:
        return {}
    keys = [
        "d_ambient",
        "candidate_source",
        "R_used",
        "h_dap_used",
        "h_score_used",
        "k",
        "epsilon_init",
        "eps_draw",
    ]
    out = {}
    for key in keys:
        if hasattr(init_info, key):
            value = getattr(init_info, key)
            try:
                if isinstance(value, np.generic):
                    value = value.item()
            except Exception:
                pass
            out[key] = value
    return out


def write_dict_rows_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def standard_error(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


# ---------------------------------------------------------------------
# DP-GRAMS-C wrapper and workers
# ---------------------------------------------------------------------
def run_dpgrams_c_public_candidates(
    data: np.ndarray,
    candidate_points: np.ndarray,
    epsilon_modes: float,
    h: float,
    rng: np.random.Generator,
    *,
    k_est: int,
    clip_multiplier: float = DEFAULT_CLIP_MULTIPLIER,
    m: Optional[int] = None,
    return_info: bool = False,
):
    """
    Single DP-GRAMS-C call with public auxiliary candidate points.

    Important:
        candidate_points is the fixed 1k public MNIST auxiliary set in the
        shared PCA representation. These are not run/evaluation data points and no grid is
        built for MNIST initialization.
    """
    return dpms_private(
        data=data,
        epsilon_modes=float(epsilon_modes),
        delta=delta,
        h=float(h),
        rng=rng,
        k_est=int(k_est),
        clip_multiplier=float(clip_multiplier),
        m=m,
        kappa_init=DEFAULT_KAPPA_INIT,
        init_epsilon_frac=DEFAULT_INIT_EPSILON_FRAC,
        eta=DEFAULT_ETA,
        beta_dap=DEFAULT_BETA_DAP,
        c_rho=DEFAULT_C_RHO,
        dap_score_multiplier=DEFAULT_DAP_SCORE_MULTIPLIER,
        dap_grid_multiplier=DEFAULT_DAP_GRID_MULTIPLIER,
        R=DEFAULT_R,
        candidate_points=candidate_points,
        return_info=return_info,
    )


def dpms_single_run(
    run: int,
    X: np.ndarray,
    y_true: np.ndarray,
    eps_modes: float,
    candidate_points: np.ndarray,
    merge_n_clusters: int,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    h_shared: float,
    clip_multiplier: float = DEFAULT_CLIP_MULTIPLIER,
    m: Optional[int] = None,
    base_seed: int = 41,
):
    seed = int(base_seed + run)
    rng_run = np.random.default_rng(seed)

    print(f"[{now_str()}] [DPMS worker] start run={run} eps={eps_modes} seed={seed}", flush=True)
    t0 = time.time()

    modes_dpms_run, labels_dpms_run = run_dpgrams_c_public_candidates(
        data=X,
        candidate_points=candidate_points,
        epsilon_modes=eps_modes,
        h=h_shared,
        rng=rng_run,
        k_est=merge_n_clusters,
        clip_multiplier=clip_multiplier,
        m=m,
        return_info=False,
    )
    runtime = time.time() - t0

    labels_dpms_run = relabel_clusters(y_true, labels_dpms_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels_dpms_run)
    mse = centroid_mse_scaled(pca_shared, modes_dpms_run, true_means_scaled)

    print(
        f"[{now_str()}] [DPMS worker] end   run={run} eps={eps_modes} "
        f"ARI={ari:.4f} MSE={mse:.4f} time={runtime:.2f}s",
        flush=True,
    )

    return modes_dpms_run, labels_dpms_run, (ari, nmi), float(mse), float(runtime), int(seed)


def dpkm_single_run(
    run: int,
    X: np.ndarray,
    y_true: np.ndarray,
    eps_modes: float,
    merge_n_clusters: int,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    base_seed: int = 41,
):
    seed = int(base_seed + 1000 + run)
    print(f"[{now_str()}] [DP-KMeans worker] start run={run} eps={eps_modes} seed={seed}", flush=True)
    t0 = time.time()

    dp_kmeans_run = fit_dpkmeans(
        X,
        eps_modes,
        seed,
        merge_n_clusters,
    )
    runtime = time.time() - t0

    labels_dpkm_run = (
        dp_kmeans_run.labels_.astype(int)
        if hasattr(dp_kmeans_run, "labels_")
        else dp_kmeans_run.predict(X).astype(int)
    )
    labels_dpkm_run = relabel_clusters(y_true, labels_dpkm_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels_dpkm_run)

    modes_dpkm_run = dp_kmeans_run.cluster_centers_
    mse = centroid_mse_scaled(pca_shared, modes_dpkm_run, true_means_scaled)

    print(
        f"[{now_str()}] [DP-KMeans worker] end   run={run} eps={eps_modes} "
        f"ARI={ari:.4f} MSE={mse:.4f} time={runtime:.2f}s",
        flush=True,
    )

    return modes_dpkm_run, labels_dpkm_run, (ari, nmi), float(mse), float(runtime), int(seed)


def run_tasks(tasks: Iterable[Tuple], worker_func, max_workers: int):
    """Run worker tasks sequentially if max_workers <= 1, otherwise via ProcessPoolExecutor."""
    tasks = list(tasks)
    if int(max_workers) <= 1:
        for args in tasks:
            yield args[0], worker_func(*args)
        return

    with ProcessPoolExecutor(max_workers=int(max_workers)) as executor:
        futures = {executor.submit(worker_func, *args): args[0] for args in tasks}
        for fut in as_completed(futures):
            run_id = futures[fut]
            yield run_id, fut.result()


# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------
def plot_clustering_comparison(
    X: np.ndarray,
    true_means: np.ndarray,
    algorithms: List[str],
    labels_list: List[np.ndarray],
    modes_list: List[np.ndarray],
    out_path: str,
) -> None:
    print(f"[{now_str()}] Generating clustering comparison plot...", flush=True)

    X_2d, true_means_2d, modes_2d_list = make_2d_view(
        X,
        modes_list,
        true_means,
        seed=base_rng_seed,
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    palette = sns.color_palette("tab10", merge_n_clusters)
    global_handles, global_labels = [], []

    for ax, alg, labels_pred, modes_2d in zip(axes, algorithms, labels_list, modes_2d_list):
        for i, color in enumerate(palette):
            sc = ax.scatter(
                X_2d[labels_pred == i, 0],
                X_2d[labels_pred == i, 1],
                c=[color],
                s=3,
                alpha=0.45,
            )
            if len(global_handles) < merge_n_clusters:
                global_handles.append(sc)
                global_labels.append(f"Cluster {i}")

        true_sc = ax.scatter(
            true_means_2d[:, 0],
            true_means_2d[:, 1],
            marker="X",
            c="magenta",
            s=120,
            linewidths=2,
        )
        if "True means" not in global_labels:
            global_handles.append(true_sc)
            global_labels.append("True means")

        modes_sc = ax.scatter(
            modes_2d[:, 0],
            modes_2d[:, 1],
            marker="X",
            c="blue",
            s=80,
            linewidths=2,
        )
        if "Estimated modes" not in global_labels:
            global_handles.append(modes_sc)
            global_labels.append("Estimated modes")

        ax.set_title(alg, fontsize=14)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")

    legend = fig.legend(
        global_handles,
        global_labels,
        fontsize=9,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, 0.02),
        title="Cluster Assignments & Centroids",
    )
    plt.setp(legend.get_title(), fontsize=11, fontweight="bold")

    fig.suptitle("Clustering Comparsion on MNIST Dataset", fontsize=18, y=0.95)
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(out_path, dpi=120)
    plt.show()
    plt.close(fig)
    print(f"[{now_str()}] Clustering comparison saved to: {out_path}", flush=True)


def plot_privacy_utility(
    metric: str,
    eps_values: List[float],
    dpms_metrics: Dict[str, List[float]],
    dpkm_metrics: Dict[str, List[float]],
    dpms_err: Dict[str, List[float]],
    dpkm_err: Dict[str, List[float]],
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        eps_values,
        dpms_metrics[metric],
        yerr=dpms_err[metric],
        marker="o",
        linestyle="-",
        linewidth=2,
        markersize=7,
        capsize=3,
        label="DP-GRAMS-C",
    )
    ax.errorbar(
        eps_values,
        dpkm_metrics[metric],
        yerr=dpkm_err[metric],
        marker="s",
        linestyle="-",
        linewidth=2,
        markersize=7,
        capsize=3,
        label="DP-KMeans",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"$\epsilon_{\mathrm{modes}}$")
    ax.set_ylabel(metric)
    ax.set_title(f"Privacy-Utility: {metric} (MNIST)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.show()
    plt.close(fig)
    print(f"[{now_str()}] Privacy-utility ({metric}) figure saved to: {out_path}", flush=True)


def plot_sweep_metric(
    x_values: List[float],
    mean_values: List[float],
    se_values: List[float],
    x_label: str,
    y_label: str,
    title: str,
    out_path: str,
    log_x: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        x_values,
        mean_values,
        yerr=se_values,
        marker="o",
        linestyle="-",
        linewidth=2,
        markersize=7,
        capsize=3,
    )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.show()
    plt.close(fig)
    print(f"[{now_str()}] Saved plot -> {out_path}", flush=True)


# ---------------------------------------------------------------------
# Main experiment routines
# ---------------------------------------------------------------------
def single_run_comparison(
    X: np.ndarray,
    y_true: np.ndarray,
    Z_public: np.ndarray,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    true_means_repr: np.ndarray,
    h_shared: float,
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray], List[float], Dict[str, Tuple[float, float]], Dict[str, float], object, float]:
    print(f"[{now_str()}] Running single-run baselines on full run set...", flush=True)

    # 1) Mean Shift baseline using the same public candidate points as initial modes.
    rng_ms = np.random.default_rng(base_rng_seed)
    (raw_ms_modes, ms_time) = timed(
        mean_shift,
        X,
        initial_modes=Z_public,
        T=ms_T,
        bandwidth=h_shared,
        p=ms_p,
        seed=rng_ms,
    )
    ms_merged_modes = merge_modes_agglomerative(
        raw_ms_modes,
        n_clusters=merge_n_clusters,
        random_state=base_rng_seed,
    )
    dists_ms = np.linalg.norm(X[:, None, :] - ms_merged_modes[None, :, :], axis=2)
    labels_ms = np.argmin(dists_ms, axis=1)
    labels_ms = relabel_clusters(y_true, labels_ms, merge_n_clusters)

    # 2) DP-GRAMS-C using public candidate points.
    rng_dpms = np.random.default_rng(base_rng_seed)
    (((modes_dpms, labels_dpms), h_used, init_info), dpms_time) = timed(
        run_dpgrams_c_public_candidates,
        data=X,
        candidate_points=Z_public,
        epsilon_modes=1.0,
        h=h_shared,
        rng=rng_dpms,
        k_est=merge_n_clusters,
        clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
        m=None,
        return_info=True,
    )
    labels_dpms = relabel_clusters(y_true, labels_dpms, merge_n_clusters)

    # 3) Non-private KMeans, standard init, no public candidate advantage.
    kmeans = KMeans(
        n_clusters=merge_n_clusters,
        random_state=base_rng_seed,
        n_init=10,
    )
    (labels_km, km_time) = timed(kmeans.fit_predict, X)
    modes_km = kmeans.cluster_centers_
    labels_km = relabel_clusters(y_true, labels_km.astype(int), merge_n_clusters)

    # 4) DP-KMeans, standard diffprivlib init, fixed random_state only.
    (dp_kmeans, dpkm_time) = timed(
        fit_dpkmeans,
        X,
        1.0,
        base_rng_seed,
        merge_n_clusters,
    )
    labels_dpkm = (
        dp_kmeans.labels_.astype(int)
        if hasattr(dp_kmeans, "labels_")
        else dp_kmeans.predict(X).astype(int)
    )
    modes_dpkm = dp_kmeans.cluster_centers_
    labels_dpkm = relabel_clusters(y_true, labels_dpkm, merge_n_clusters)

    algorithms = ["MS Clustering", "DP-GRAMS-C", "KMeans", "DP-KMeans"]
    labels_list = [labels_ms, labels_dpms, labels_km, labels_dpkm]
    modes_list = [ms_merged_modes, modes_dpms, modes_km, modes_dpkm]
    runtimes = [ms_time, dpms_time, km_time, dpkm_time]

    metrics: Dict[str, Tuple[float, float]] = {}
    mse_centroids: Dict[str, float] = {}

    for alg, labels, modes in zip(algorithms, labels_list, modes_list):
        metrics[alg] = compute_metrics(y_true, labels)
        mse_centroids[alg] = centroid_mse_scaled(pca_shared, modes, true_means_scaled)

    return algorithms, labels_list, modes_list, runtimes, metrics, mse_centroids, init_info, float(h_used)


def save_single_run_outputs(
    algorithms: List[str],
    runtimes: List[float],
    metrics: Dict[str, Tuple[float, float]],
    mse_centroids: Dict[str, float],
    init_info,
    h_shared: float,
    h_used: float,
    diag: Dict[str, float],
    pca_cumvar: float,
    n_full: int,
    n_public: int,
    n_run: int,
) -> None:
    single_csv = os.path.join(results_dir, "clustering_metrics_single_run.csv")
    with open(single_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "ARI", "NMI", "MSE", "Runtime(s)"])
        for alg, rt in zip(algorithms, runtimes):
            ari, nmi = metrics[alg]
            writer.writerow([alg, ari, nmi, mse_centroids[alg], rt])
    print(f"[{now_str()}] Single-run clustering metrics saved to {single_csv}", flush=True)

    single_txt = os.path.join(results_dir, "clustering_metrics_single_run.txt")
    info = init_info_summary(init_info)
    with open(single_txt, "w") as f:
        f.write("MNIST public-candidate DP-GRAMS-C simulation\n")
        f.write("================================================\n")
        f.write(f"Full MNIST n = {n_full}\n")
        f.write(f"Public auxiliary candidate n = {n_public}\n")
        f.write(f"Run/evaluation n = {n_run}\n")
        f.write(f"Representation: StandardScaler + PCA-{PCA_DIM}, whiten={PCA_WHITEN}\n")
        f.write(f"PCA cumulative explained variance = {pca_cumvar:.8f}\n")
        f.write("Candidate strategy: public MNIST auxiliary candidate points\n")
        f.write("No grid is built for MNIST initialization in this script.\n")
        f.write("Run/evaluation data points are not passed as candidate points.\n")
        f.write("MS uses the same 1k public candidate points as initial modes.\n")
        f.write("KMeans and DP-KMeans use standard fixed-seed initialization, no public init advantage.\n")
        f.write("\nCandidate scoring diagnostic\n")
        f.write(f"candidate_points x run_n = {diag['n_candidates']} x {diag['n_run']}\n")
        f.write(f"candidate-data pairs = {diag['pairs']}\n")
        f.write(f"dense distance matrix estimate = {diag['dense_gib']:.6f} GiB\n")
        f.write(f"coordinate operations proxy = {diag['coord_ops']}\n")
        f.write("\nDP-GRAMS-C settings\n")
        f.write(f"delta = {delta}\n")
        f.write(f"kappa_init = {DEFAULT_KAPPA_INIT}\n")
        f.write(f"init_epsilon_frac = {DEFAULT_INIT_EPSILON_FRAC}\n")
        f.write(f"clip_multiplier = {DEFAULT_CLIP_MULTIPLIER}\n")
        f.write(f"eta = {DEFAULT_ETA}\n")
        f.write(f"beta_dap = {DEFAULT_BETA_DAP}\n")
        f.write(f"c_rho = {DEFAULT_C_RHO}\n")
        f.write(f"dap_score_multiplier = {DEFAULT_DAP_SCORE_MULTIPLIER}\n")
        f.write(f"dap_grid_multiplier = {DEFAULT_DAP_GRID_MULTIPLIER}\n")
        f.write("DAP grid is not used because candidate_points is supplied.\n")
        f.write(f"candidate_points = public auxiliary set, shape=({diag['n_candidates']}, {diag['d']})\n")
        f.write(f"Shared bandwidth h = {float(h_shared):.8f}\n")
        f.write(f"DP-GRAMS h_used = {float(h_used):.8f}\n")
        if info:
            f.write("\nDP-GRAMS init_info diagnostics present in object\n")
            for key, value in info.items():
                f.write(f"{key}: {value}\n")
        f.write("\nMetrics\n")
        for alg, rt in zip(algorithms, runtimes):
            ari, nmi = metrics[alg]
            f.write(f"{alg}: ARI={ari:.4f}, NMI={nmi:.4f}, MSE={mse_centroids[alg]:.6f}, Runtime={rt:.4f}s\n")
    print(f"[{now_str()}] Single-run clustering metrics text saved to {single_txt}", flush=True)

    print("\nSingle-run metrics (public-candidate PCA-10 whitened; MSE in standardized 784D):")
    print(f"{'Alg':<18} {'ARI':>6} {'NMI':>6} {'MSE_centroids':>14} {'Runtime(s)':>12}")
    for alg, rt in zip(algorithms, runtimes):
        ari, nmi = metrics[alg]
        print(f"{alg:<18} {ari:6.3f} {nmi:6.3f} {mse_centroids[alg]:14.6f} {rt:12.4f}")


def privacy_utility_experiments(
    X: np.ndarray,
    y_true: np.ndarray,
    Z_public: np.ndarray,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    h_shared: float,
) -> None:
    print(
        f"[{now_str()}] Starting privacy-utility experiments "
        f"({len(eps_modes_list)} eps x {n_runs} runs) on run set...",
        flush=True,
    )

    dpms_perrun_csv = os.path.join(results_dir, "dpms_per_run_results.csv")
    dpkm_perrun_csv = os.path.join(results_dir, "dpkm_per_run_results.csv")

    with open(dpms_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Eps_modes", "Run", "Seed", "ARI", "NMI", "MSE", "Runtime_s", "timestamp"])
    with open(dpkm_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Algorithm", "Eps_modes", "Run", "Seed", "ARI", "NMI", "MSE", "Runtime_s", "timestamp"])

    dpms_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpkm_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpms_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpkm_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpms_times_mean, dpms_times_se = [], []
    dpkm_times_mean, dpkm_times_se = [], []

    for eps in eps_modes_list:
        print(f"\n[{now_str()}] === epsilon_modes = {eps} (run n={X.shape[0]}) ===", flush=True)

        # DP-GRAMS-C
        ari_list, nmi_list, mse_list, runtimes_list = [], [], [], []
        tasks = [
            (
                run,
                X,
                y_true,
                eps,
                Z_public,
                merge_n_clusters,
                pca_shared,
                true_means_scaled,
                h_shared,
                DEFAULT_CLIP_MULTIPLIER,
                None,
                base_rng_seed,
            )
            for run in range(n_runs)
        ]
        for run_id, result in run_tasks(tasks, dpms_single_run, MAX_WORKERS):
            try:
                _, _, (ari, nmi), mse, runtime, seed = result
            except Exception as e:
                print(f"[{now_str()}] [ERROR] DPMS run {run_id}, eps={eps}: {e}", flush=True)
                continue

            ari_list.append(ari)
            nmi_list.append(nmi)
            mse_list.append(mse)
            runtimes_list.append(runtime)

            with open(dpms_perrun_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["DP-GRAMS-C", eps, run_id, seed, ari, nmi, mse, runtime, now_str()])

        for key, arr in zip(["ARI", "NMI", "MSE"], [ari_list, nmi_list, mse_list]):
            if arr:
                dpms_metrics[key].append(float(np.mean(arr)))
                dpms_err[key].append(standard_error(arr))
            else:
                dpms_metrics[key].append(np.nan)
                dpms_err[key].append(np.nan)
        dpms_times_mean.append(float(np.mean(runtimes_list)) if runtimes_list else np.nan)
        dpms_times_se.append(standard_error(runtimes_list))

        # DP-KMeans
        ari_list, nmi_list, mse_list, runtimes_list = [], [], [], []
        tasks = [
            (
                run,
                X,
                y_true,
                eps,
                merge_n_clusters,
                pca_shared,
                true_means_scaled,
                base_rng_seed,
            )
            for run in range(n_runs)
        ]
        for run_id, result in run_tasks(tasks, dpkm_single_run, MAX_WORKERS):
            try:
                _, _, (ari, nmi), mse, runtime, seed = result
            except Exception as e:
                print(f"[{now_str()}] [ERROR] DP-KMeans run {run_id}, eps={eps}: {e}", flush=True)
                continue

            ari_list.append(ari)
            nmi_list.append(nmi)
            mse_list.append(mse)
            runtimes_list.append(runtime)

            with open(dpkm_perrun_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["DP-KMeans", eps, run_id, seed, ari, nmi, mse, runtime, now_str()])

        for key, arr in zip(["ARI", "NMI", "MSE"], [ari_list, nmi_list, mse_list]):
            if arr:
                dpkm_metrics[key].append(float(np.mean(arr)))
                dpkm_err[key].append(standard_error(arr))
            else:
                dpkm_metrics[key].append(np.nan)
                dpkm_err[key].append(np.nan)
        dpkm_times_mean.append(float(np.mean(runtimes_list)) if runtimes_list else np.nan)
        dpkm_times_se.append(standard_error(runtimes_list))

    agg_csv = os.path.join(results_dir, "privacy_utility_metrics.csv")
    with open(agg_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Eps_modes", "Algorithm", "ARI", "NMI", "MSE", "SE_ARI", "SE_NMI", "SE_MSE",
            "Mean_Runtime(s)", "SE_Runtime(s)", "public_candidate_n", "pca_dim", "pca_whiten",
            "candidate_strategy",
        ])
        for i, eps in enumerate(eps_modes_list):
            writer.writerow([
                eps, "DP-GRAMS-C",
                dpms_metrics["ARI"][i], dpms_metrics["NMI"][i], dpms_metrics["MSE"][i],
                dpms_err["ARI"][i], dpms_err["NMI"][i], dpms_err["MSE"][i],
                dpms_times_mean[i], dpms_times_se[i], PUBLIC_CANDIDATE_N, PCA_DIM, PCA_WHITEN,
                "public_candidate_points",
            ])
            writer.writerow([
                eps, "DP-KMeans",
                dpkm_metrics["ARI"][i], dpkm_metrics["NMI"][i], dpkm_metrics["MSE"][i],
                dpkm_err["ARI"][i], dpkm_err["NMI"][i], dpkm_err["MSE"][i],
                dpkm_times_mean[i], dpkm_times_se[i], PUBLIC_CANDIDATE_N, PCA_DIM, PCA_WHITEN,
                "not_applicable",
            ])
    print(f"[{now_str()}] Aggregated privacy-utility metrics saved to: {agg_csv}", flush=True)

    for metric in ["ARI", "NMI", "MSE"]:
        out_path = os.path.join(results_dir, f"mnist_public_candidate_privacy_utility_{metric.lower()}.pdf")
        plot_privacy_utility(metric, eps_modes_list, dpms_metrics, dpkm_metrics, dpms_err, dpkm_err, out_path)


def _run_dpgrams_c_hparam_single(
    run: int,
    X: np.ndarray,
    y_true: np.ndarray,
    Z_public: np.ndarray,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    h_shared: float,
    epsilon_modes: float,
    clip_multiplier: float,
    m: Optional[int],
    base_seed: int,
):
    seed = int(base_seed + run)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    modes_run, labels_run = run_dpgrams_c_public_candidates(
        data=X,
        candidate_points=Z_public,
        epsilon_modes=epsilon_modes,
        h=h_shared,
        rng=rng,
        k_est=merge_n_clusters,
        clip_multiplier=clip_multiplier,
        m=m,
        return_info=False,
    )
    runtime = time.time() - t0

    if modes_run.size == 0:
        return float("nan"), float("nan"), float("nan"), float(runtime), seed

    labels_run = relabel_clusters(y_true, labels_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels_run)
    mse = centroid_mse_scaled(pca_shared, modes_run, true_means_scaled)
    return float(mse), float(ari), float(nmi), float(runtime), seed


def sweep_clip_multiplier(
    X: np.ndarray,
    y_true: np.ndarray,
    Z_public: np.ndarray,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    h_shared: float,
) -> List[Dict[str, float]]:
    print(f"\n[{now_str()}] Running DP-GRAMS-C clip multiplier sweep...", flush=True)
    results = []

    for cm in clip_grid:
        mses, aris, nmis, times = [], [], [], []
        for run in range(n_runs_hparam):
            mse, ari, nmi, rt, _ = _run_dpgrams_c_hparam_single(
                run=run + int(1000 * cm),
                X=X,
                y_true=y_true,
                Z_public=Z_public,
                pca_shared=pca_shared,
                true_means_scaled=true_means_scaled,
                h_shared=h_shared,
                epsilon_modes=epsilon_hparam,
                clip_multiplier=float(cm),
                m=None,
                base_seed=12345,
            )
            mses.append(mse)
            aris.append(ari)
            nmis.append(nmi)
            times.append(rt)

        row = {
            "clip_multiplier": float(cm),
            "mean_mse": float(np.nanmean(mses)),
            "se_mse": standard_error(mses),
            "mean_ari": float(np.nanmean(aris)),
            "se_ari": standard_error(aris),
            "mean_nmi": float(np.nanmean(nmis)),
            "se_nmi": standard_error(nmis),
            "mean_time": float(np.nanmean(times)),
            "se_time": standard_error(times),
        }
        results.append(row)
        print(
            f"[{now_str()}] C*={cm}: ARI={row['mean_ari']:.4f}, NMI={row['mean_nmi']:.4f}, "
            f"MSE={row['mean_mse']:.4f}, time={row['mean_time']:.2f}s",
            flush=True,
        )

    results.sort(key=lambda r: r["clip_multiplier"])
    return results


def sweep_minibatch(
    X: np.ndarray,
    y_true: np.ndarray,
    Z_public: np.ndarray,
    pca_shared: PCA,
    true_means_scaled: np.ndarray,
    h_shared: float,
) -> List[Dict[str, float]]:
    print(f"\n[{now_str()}] Running DP-GRAMS-C minibatch sweep...", flush=True)
    results = []
    n_samples = int(X.shape[0])
    m_grid = sorted(set(max(1, int(frac * n_samples)) for frac in m_frac_grid))

    for m_val in m_grid:
        mses, aris, nmis, times = [], [], [], []
        for run in range(n_runs_hparam):
            mse, ari, nmi, rt, _ = _run_dpgrams_c_hparam_single(
                run=run + int(10 * m_val),
                X=X,
                y_true=y_true,
                Z_public=Z_public,
                pca_shared=pca_shared,
                true_means_scaled=true_means_scaled,
                h_shared=h_shared,
                epsilon_modes=epsilon_hparam,
                clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
                m=int(m_val),
                base_seed=54321,
            )
            mses.append(mse)
            aris.append(ari)
            nmis.append(nmi)
            times.append(rt)

        row = {
            "m": int(m_val),
            "m_frac": float(m_val / n_samples),
            "mean_mse": float(np.nanmean(mses)),
            "se_mse": standard_error(mses),
            "mean_ari": float(np.nanmean(aris)),
            "se_ari": standard_error(aris),
            "mean_nmi": float(np.nanmean(nmis)),
            "se_nmi": standard_error(nmis),
            "mean_time": float(np.nanmean(times)),
            "se_time": standard_error(times),
        }
        results.append(row)
        print(
            f"[{now_str()}] m={m_val}: ARI={row['mean_ari']:.4f}, NMI={row['mean_nmi']:.4f}, "
            f"MSE={row['mean_mse']:.4f}, time={row['mean_time']:.2f}s",
            flush=True,
        )

    results.sort(key=lambda r: r["m"])
    return results


def save_and_plot_hparam_sweeps(clip_results: List[Dict[str, float]], m_results: List[Dict[str, float]]) -> None:
    clip_csv = os.path.join(results_dir, "dpgrams_c_vs_clip_multiplier.csv")
    write_dict_rows_csv(
        clip_csv,
        clip_results,
        ["clip_multiplier", "mean_mse", "se_mse", "mean_ari", "se_ari", "mean_nmi", "se_nmi", "mean_time", "se_time"],
    )
    print(f"[{now_str()}] Clip sweep CSV saved to {clip_csv}", flush=True)

    clip_txt = os.path.join(results_dir, "dpgrams_c_vs_clip_multiplier.txt")
    with open(clip_txt, "w") as f:
        header = (
            f"{'clip_mult':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
            f"{'mean_ari':>10} | {'se_ari':>10} | {'mean_nmi':>10} | {'se_nmi':>10} | "
            f"{'mean_t':>10} | {'se_t':>10}"
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for r in clip_results:
            f.write(
                f"{r['clip_multiplier']:10.3f} | {r['mean_mse']:10.4f} | {r['se_mse']:10.4f} | "
                f"{r['mean_ari']:10.4f} | {r['se_ari']:10.4f} | {r['mean_nmi']:10.4f} | {r['se_nmi']:10.4f} | "
                f"{r['mean_time']:10.4f} | {r['se_time']:10.4f}\n"
            )
    print(f"[{now_str()}] Clip sweep TXT saved to {clip_txt}", flush=True)

    clip_x = [r["clip_multiplier"] for r in clip_results]
    plot_sweep_metric(
        clip_x,
        [r["mean_mse"] for r in clip_results],
        [r["se_mse"] for r in clip_results],
        r"Clip Multiplier ($C^*$)",
        "Centroid MSE",
        r"DP-GRAMS-C on MNIST: MSE vs $C^*$",
        os.path.join(results_dir, "mnist_dpgrams_c_mse_vs_clip_multiplier.pdf"),
        log_x=True,
    )
    plot_sweep_metric(
        clip_x,
        [r["mean_ari"] for r in clip_results],
        [r["se_ari"] for r in clip_results],
        r"Clip Multiplier ($C^*$)",
        "ARI",
        r"DP-GRAMS-C on MNIST: ARI vs $C^*$",
        os.path.join(results_dir, "mnist_dpgrams_c_ari_vs_clip_multiplier.pdf"),
        log_x=True,
    )
    plot_sweep_metric(
        clip_x,
        [r["mean_nmi"] for r in clip_results],
        [r["se_nmi"] for r in clip_results],
        r"Clip Multiplier ($C^*$)",
        "NMI",
        r"DP-GRAMS-C on MNIST: NMI vs $C^*$",
        os.path.join(results_dir, "mnist_dpgrams_c_nmi_vs_clip_multiplier.pdf"),
        log_x=True,
    )

    m_csv = os.path.join(results_dir, "dpgrams_c_vs_minibatch.csv")
    write_dict_rows_csv(
        m_csv,
        m_results,
        ["m", "m_frac", "mean_mse", "se_mse", "mean_ari", "se_ari", "mean_nmi", "se_nmi", "mean_time", "se_time"],
    )
    print(f"[{now_str()}] Minibatch sweep CSV saved to {m_csv}", flush=True)

    m_txt = os.path.join(results_dir, "dpgrams_c_vs_minibatch.txt")
    with open(m_txt, "w") as f:
        header = (
            f"{'m':>10} | {'m_frac':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
            f"{'mean_ari':>10} | {'se_ari':>10} | {'mean_nmi':>10} | {'se_nmi':>10} | "
            f"{'mean_t':>10} | {'se_t':>10}"
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for r in m_results:
            f.write(
                f"{r['m']:10d} | {r['m_frac']:10.4f} | {r['mean_mse']:10.4f} | {r['se_mse']:10.4f} | "
                f"{r['mean_ari']:10.4f} | {r['se_ari']:10.4f} | {r['mean_nmi']:10.4f} | {r['se_nmi']:10.4f} | "
                f"{r['mean_time']:10.4f} | {r['se_time']:10.4f}\n"
            )
    print(f"[{now_str()}] Minibatch sweep TXT saved to {m_txt}", flush=True)

    m_x = [r["m"] for r in m_results]
    plot_sweep_metric(
        m_x,
        [r["mean_mse"] for r in m_results],
        [r["se_mse"] for r in m_results],
        "Minibatch size m",
        "Centroid MSE",
        "DP-GRAMS-C on MNIST: MSE vs minibatch size",
        os.path.join(results_dir, "mnist_dpgrams_c_mse_vs_minibatch.pdf"),
        log_x=True,
    )
    plot_sweep_metric(
        m_x,
        [r["mean_ari"] for r in m_results],
        [r["se_ari"] for r in m_results],
        "Minibatch size m",
        "ARI",
        "DP-GRAMS-C on MNIST: ARI vs minibatch size",
        os.path.join(results_dir, "mnist_dpgrams_c_ari_vs_minibatch.pdf"),
        log_x=True,
    )
    plot_sweep_metric(
        m_x,
        [r["mean_nmi"] for r in m_results],
        [r["se_nmi"] for r in m_results],
        "Minibatch size m",
        "NMI",
        "DP-GRAMS-C on MNIST: NMI vs minibatch size",
        os.path.join(results_dir, "mnist_dpgrams_c_nmi_vs_minibatch.pdf"),
        log_x=True,
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    # ------------------------------------------------------------
    # Load full MNIST
    # ------------------------------------------------------------
    print(f"[{now_str()}] Loading FULL MNIST dataset...", flush=True)
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X_raw_full = mnist.data.astype(np.float32)
    y_full = mnist.target.astype(int)
    n_full, d_raw = X_raw_full.shape
    print(f"[{now_str()}] Full MNIST shape: {X_raw_full.shape}", flush=True)

    # ------------------------------------------------------------
    # Fixed public/run split
    # ------------------------------------------------------------
    print(f"[{now_str()}] Creating fixed stratified public/run split...", flush=True)
    rng_split = np.random.default_rng(base_rng_seed)
    public_idx, run_idx = stratified_public_run_split_indices(
        y_full,
        n_public=PUBLIC_CANDIDATE_N,
        rng=rng_split,
    )
    y_public = y_full[public_idx].copy()
    y_true = y_full[run_idx].copy()
    print(f"[{now_str()}] Public candidate set size: {len(public_idx)}", flush=True)
    print(f"[{now_str()}] Run/evaluation set size: {len(run_idx)}", flush=True)

    # ------------------------------------------------------------
    # Standardize + PCA-10 whitened representation on full public MNIST
    # ------------------------------------------------------------
    print(f"[{now_str()}] Fitting StandardScaler on full MNIST...", flush=True)
    scaler = StandardScaler()
    X_scaled_full = scaler.fit_transform(X_raw_full)

    print(f"[{now_str()}] Fitting PCA-{PCA_DIM} with whiten={PCA_WHITEN} on standardized full MNIST...", flush=True)
    pca_shared = PCA(
        n_components=PCA_DIM,
        whiten=PCA_WHITEN,
        random_state=base_rng_seed,
        svd_solver="randomized",
    )
    X_repr_full = pca_shared.fit_transform(X_scaled_full)
    pca_cumvar = float(np.sum(pca_shared.explained_variance_ratio_))
    print(f"[{now_str()}] PCA representation shape: {X_repr_full.shape}", flush=True)
    print(f"[{now_str()}] PCA cumulative explained variance ({PCA_DIM} comps): {pca_cumvar:.6f}", flush=True)

    Z_public = np.asarray(X_repr_full[public_idx], dtype=float).copy()
    X = np.asarray(X_repr_full[run_idx], dtype=float).copy()

    true_means_scaled = np.array([
        X_scaled_full[run_idx[y_true == c]].mean(axis=0)
        for c in range(merge_n_clusters)
    ])
    true_means_repr = np.array([
        X[y_true == c].mean(axis=0)
        for c in range(merge_n_clusters)
    ])

    # Free large arrays no longer needed after constructing true means and representations.
    del X_repr_full
    del X_scaled_full
    del X_raw_full

    diag = candidate_scoring_diagnostic(
        n_candidates=Z_public.shape[0],
        n_run=X.shape[0],
        d=X.shape[1],
    )
    print("\n[public-candidate diagnostic]", flush=True)
    print(f"candidate_points shape = {Z_public.shape}", flush=True)
    print(f"run data shape         = {X.shape}", flush=True)
    print(f"candidate-data pairs  = {diag['pairs']:,}", flush=True)
    print(f"dense distance matrix ≈ {diag['dense_gib']:.3f} GiB", flush=True)
    print(f"coordinate-op proxy   = {diag['coord_ops']:,}", flush=True)

    # ------------------------------------------------------------
    # Bandwidth
    # ------------------------------------------------------------
    h_shared = silverman_bandwidth(X)
    print(f"[{now_str()}] [DEBUG] shared bandwidth h = {h_shared:.6e}", flush=True)

    # ------------------------------------------------------------
    # Single-run baselines
    # ------------------------------------------------------------
    (
        algorithms,
        labels_list,
        modes_list,
        runtimes,
        metrics,
        mse_centroids,
        init_info,
        h_used,
    ) = single_run_comparison(
        X=X,
        y_true=y_true,
        Z_public=Z_public,
        pca_shared=pca_shared,
        true_means_scaled=true_means_scaled,
        true_means_repr=true_means_repr,
        h_shared=h_shared,
    )

    save_single_run_outputs(
        algorithms=algorithms,
        runtimes=runtimes,
        metrics=metrics,
        mse_centroids=mse_centroids,
        init_info=init_info,
        h_shared=h_shared,
        h_used=h_used,
        diag=diag,
        pca_cumvar=pca_cumvar,
        n_full=n_full,
        n_public=Z_public.shape[0],
        n_run=X.shape[0],
    )

    plot_clustering_comparison(
        X=X,
        true_means=true_means_repr,
        algorithms=algorithms,
        labels_list=labels_list,
        modes_list=modes_list,
        out_path=os.path.join(results_dir, "mnist_public_candidate_clustering_comparison.pdf"),
    )

    # ------------------------------------------------------------
    # Privacy-utility experiments
    # ------------------------------------------------------------
    privacy_utility_experiments(
        X=X,
        y_true=y_true,
        Z_public=Z_public,
        pca_shared=pca_shared,
        true_means_scaled=true_means_scaled,
        h_shared=h_shared,
    )

    # ------------------------------------------------------------
    # Hyperparameter sweeps
    # ------------------------------------------------------------
    print(
        f"\n[{now_str()}] Starting DP-GRAMS-C hyperparameter sweeps "
        f"at epsilon={epsilon_hparam} with {n_runs_hparam} reps per configuration...",
        flush=True,
    )
    clip_results = sweep_clip_multiplier(
        X=X,
        y_true=y_true,
        Z_public=Z_public,
        pca_shared=pca_shared,
        true_means_scaled=true_means_scaled,
        h_shared=h_shared,
    )
    m_results = sweep_minibatch(
        X=X,
        y_true=y_true,
        Z_public=Z_public,
        pca_shared=pca_shared,
        true_means_scaled=true_means_scaled,
        h_shared=h_shared,
    )
    save_and_plot_hparam_sweeps(clip_results, m_results)

    print(f"\n[{now_str()}] All MNIST public-candidate experiments completed. Results in: {results_dir}", flush=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
