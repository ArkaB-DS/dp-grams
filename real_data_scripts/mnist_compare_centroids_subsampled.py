# mnist_compare_centroids_subsampled_pca3_whiten_grid.py

import numpy as np
import os
import sys
import time
import csv
import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor, as_completed
from diffprivlib.models import KMeans as DPKMeans

# ---------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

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
subsample_n = 3000

# New output directory so old MNIST results are not overwritten.
results_dir = "results/mnist_subsample_centroid_comparison_pca3_whiten_grid"
os.makedirs(results_dir, exist_ok=True)

sns.set(style="whitegrid", context="talk")

eps_modes_list = [0.001, 0.01, 0.1, 1.0]
MAX_WORKERS = 3

# Keep the original subsampling-effect sweep structure.
subsample_sizes_hparam = [1000, 3000, 6000, 10000]
clip_grid_subsample = [0.01, 0.05, 0.1, 0.25]
m_frac_grid_subsample = [0.01, 0.05, 0.1, 0.2]
n_runs_subsample_effect = 20
epsilon_subsample_effect = 1.0

# ---------------------------------------------------------------------
# Explicit shared representation settings
# ---------------------------------------------------------------------
# This replaces effective-d PCA with fixed PCA-3 whitening.
# The purpose is to keep DAP grid feasible and predictable.
PCA_DIM = 3
PCA_WHITEN = True

# ---------------------------------------------------------------------
# Explicit DP-GRAMS-C / DAP-grid settings
# ---------------------------------------------------------------------
# Important: candidate_points remains None. This means DP-GRAMS-C uses the
# public DAP candidate grid through dp_grams, not data points as candidates.
DEFAULT_DAP_INIT_STRATEGY = "grid"
DEFAULT_CANDIDATE_POINTS = None
DEFAULT_R = None
DEFAULT_BETA_DAP = 3.0
DEFAULT_C_RHO = 2.0
DEFAULT_DAP_SCORE_MULTIPLIER = 10.0
DEFAULT_KAPPA_INIT = 4.0
DEFAULT_INIT_EPSILON_FRAC = 0.2
DEFAULT_CLIP_MULTIPLIER = 0.1
DEFAULT_ETA = 1.0

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def compute_metrics(y_true, labels):
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)
    return ari, nmi


def timed(func, *args, **kwargs):
    start = time.time()
    out = func(*args, **kwargs)
    return out, time.time() - start


def relabel_clusters(y_true, y_pred, n_clusters=10):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_clusters))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping.get(label, label) for label in y_pred], dtype=int)


def stratified_subsample(X, y, n_total=20000, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    X = np.asarray(X)
    y = np.asarray(y)
    classes = np.unique(y)
    n_classes = len(classes)

    n_per_class = n_total // n_classes
    indices = []

    for c in classes:
        idx_c = np.where(y == c)[0]
        if len(idx_c) <= n_per_class:
            chosen = idx_c
        else:
            chosen = rng.choice(idx_c, size=n_per_class, replace=False)
        indices.append(chosen)

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X[indices], y[indices]


def estimate_grid_size(d, h_dap_used, R_used):
    """
    Arithmetic-only diagnostic matching the public-box DAP grid size.
    This does not build the grid and does not touch DP-GRAMS internals.
    """
    d = int(d)
    h_dap_used = float(max(1e-12, h_dap_used))
    R_used = float(R_used)

    lo_idx = int(np.floor(-R_used / h_dap_used))
    hi_idx = int(np.ceil(R_used / h_dap_used))
    axis_count = int(hi_idx - lo_idx + 1)
    grid_count = int(axis_count ** d)
    return axis_count, grid_count


def dap_grid_diagnostic(X_repr):
    """
    Compute the DAP-grid diagnostic implied by the current wrapper settings:
      h_dap = (log(n) / n)^(1 / (d + 2 beta_dap))
      R     = max(max_abs_coordinate, h_dap) when R=None
    """
    X_repr = np.asarray(X_repr, dtype=float)
    n, d = X_repr.shape
    h_dap = (np.log(max(3, n)) / float(n)) ** (
        1.0 / (float(d) + 2.0 * float(DEFAULT_BETA_DAP))
    )
    R_used = float(max(np.max(np.abs(X_repr)), h_dap))
    axis_count, grid_count = estimate_grid_size(d, h_dap, R_used)
    h_score = float(DEFAULT_DAP_SCORE_MULTIPLIER) * float(h_dap)
    dense_cdist_gib = float(grid_count) * float(n) * 8.0 / (1024.0 ** 3)
    grid_gib = float(grid_count) * float(d) * 8.0 / (1024.0 ** 3)
    return {
        "n": int(n),
        "d": int(d),
        "h_dap": float(h_dap),
        "h_score": float(h_score),
        "R": float(R_used),
        "axis_count": int(axis_count),
        "grid_count": int(grid_count),
        "grid_gib": float(grid_gib),
        "dense_cdist_gib": float(dense_cdist_gib),
    }


def print_dap_grid_diagnostic(prefix, diag):
    print(
        f"[{now_str()}] [dap-grid] {prefix}: "
        f"n={diag['n']}, d={diag['d']}, "
        f"R≈{diag['R']:.6f}, h_dap≈{diag['h_dap']:.6f}, "
        f"h_score≈{diag['h_score']:.6f}, axis≈{diag['axis_count']:,}, "
        f"grid≈{diag['grid_count']:,}, grid_mem≈{diag['grid_gib']:.3f} GiB, "
        f"dense_cdist≈{diag['dense_cdist_gib']:.3f} GiB"
    )


def build_shared_representation(X_raw_input, scaler, seed):
    """
    Build the shared clustering representation for MNIST.

    Old script:
        standardized pixels -> effective-d PCA, no whitening

    New script:
        standardized pixels -> fixed PCA-3, whiten=True

    This function does not touch DP-GRAMS internals and does not pass data
    points as DAP candidates. It only builds the representation on which all
    clustering methods operate.
    """
    X_scaled_input = scaler.transform(X_raw_input)

    max_pca_dim = min(X_scaled_input.shape[0], X_scaled_input.shape[1])
    if PCA_DIM > max_pca_dim:
        raise ValueError(
            f"PCA_DIM={PCA_DIM} exceeds max feasible PCA dimension {max_pca_dim}."
        )

    pca_shared = PCA(
        n_components=PCA_DIM,
        random_state=seed,
        whiten=PCA_WHITEN,
    )
    X_repr = pca_shared.fit_transform(X_scaled_input)

    pca_info = {
        "pca_dim": int(PCA_DIM),
        "pca_whiten": bool(PCA_WHITEN),
        "cumvar": float(np.sum(pca_shared.explained_variance_ratio_)),
        "explained_variance_ratio": pca_shared.explained_variance_ratio_.copy(),
        "explained_variance": pca_shared.explained_variance_.copy(),
    }

    return X_repr, pca_shared, pca_info


def fit_dpkmeans(X_input, epsilon, random_state, n_clusters):
    model = DPKMeans(
        n_clusters=n_clusters,
        epsilon=epsilon,
        random_state=random_state,
    )
    try:
        model.fit(X_input)
        return model
    except Exception:
        mins_local = X_input.min(axis=0)
        maxs_local = X_input.max(axis=0)
        model = DPKMeans(
            n_clusters=n_clusters,
            epsilon=epsilon,
            bounds=(mins_local, maxs_local),
            random_state=random_state,
        )
        model.fit(X_input)
        return model


def make_2d_view(X_in, centers_list, true_means_in, seed):
    X_in = np.asarray(X_in, dtype=float)
    true_means_in = np.asarray(true_means_in, dtype=float)

    if X_in.shape[1] >= 2:
        pca2 = PCA(n_components=2, random_state=seed)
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


def run_dpgrams_c_mnist(
    data,
    epsilon_modes,
    h,
    rng,
    *,
    k_est,
    clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
    m=None,
    return_info=False,
):
    """
    Single DP-GRAMS-C call with all DAP-grid settings explicit.

    Important:
        candidate_points is None.
        dap_init_strategy is "grid".

    Therefore DAP uses public grid points, not data points.
    """
    return dpms_private(
        data=data,
        epsilon_modes=float(epsilon_modes),
        delta=delta,
        h=h,
        rng=rng,
        k_est=k_est,
        clip_multiplier=float(clip_multiplier),
        m=m,
        kappa_init=DEFAULT_KAPPA_INIT,
        init_epsilon_frac=DEFAULT_INIT_EPSILON_FRAC,
        eta=DEFAULT_ETA,
        beta_dap=DEFAULT_BETA_DAP,
        c_rho=DEFAULT_C_RHO,
        dap_score_multiplier=DEFAULT_DAP_SCORE_MULTIPLIER,
        dap_init_strategy=DEFAULT_DAP_INIT_STRATEGY,
        R=DEFAULT_R,
        candidate_points=DEFAULT_CANDIDATE_POINTS,
        return_info=return_info,
    )


def centers_to_standardized_784(pca_shared, centers):
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.empty((0, 784), dtype=float)
    return pca_shared.inverse_transform(np.atleast_2d(centers))


# ---------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------
def dpms_single_run(
    run,
    X,
    y_true,
    eps_modes,
    merge_n_clusters,
    pca_shared,
    true_means_scaled,
    h_shared,
    base_seed=41,
):
    seed = base_seed + run
    rng_run = np.random.default_rng(seed)

    print(f"[{now_str()}] [DPMS worker] start run={run} eps={eps_modes} seed={seed}")
    t0 = time.time()

    modes_dpms_run, labels_dpms_run = run_dpgrams_c_mnist(
        data=X,
        epsilon_modes=eps_modes,
        h=h_shared,
        rng=rng_run,
        k_est=merge_n_clusters,
        clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
        m=None,
        return_info=False,
    )
    runtime = time.time() - t0

    labels_dpms_run = relabel_clusters(y_true, labels_dpms_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels_dpms_run)

    modes_scaled = centers_to_standardized_784(pca_shared, modes_dpms_run)
    mse = mode_matching_mse(true_means_scaled.copy(), modes_scaled.copy())

    print(
        f"[{now_str()}] [DPMS worker] end   run={run} eps={eps_modes} "
        f"ARI={ari:.4f} MSE={mse:.4f} time={runtime:.2f}s"
    )

    return modes_dpms_run, labels_dpms_run, (ari, nmi), float(mse), float(runtime), int(seed)


def dpkm_single_run(
    run,
    X,
    y_true,
    eps_modes,
    merge_n_clusters,
    pca_shared,
    true_means_scaled,
    base_seed=41,
):
    seed = base_seed + 1000 + run
    t0 = time.time()
    print(f"[{now_str()}] [DP-KMeans worker] start run={run} eps={eps_modes} seed={seed}")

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
        else dp_kmeans_run.predict(X)
    )
    labels_dpkm_run = relabel_clusters(y_true, labels_dpkm_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels_dpkm_run)

    modes_dpkm_run = dp_kmeans_run.cluster_centers_
    modes_scaled = centers_to_standardized_784(pca_shared, modes_dpkm_run)
    mse = mode_matching_mse(true_means_scaled.copy(), modes_scaled.copy())

    print(
        f"[{now_str()}] [DP-KMeans worker] end   run={run} eps={eps_modes} "
        f"ARI={ari:.4f} MSE={mse:.4f} time={runtime:.2f}s"
    )

    return modes_dpkm_run, labels_dpkm_run, (ari, nmi), float(mse), float(runtime), int(seed)


# ---------------------------------------------------------------------
# Helpers for subsampling-effect sweeps
# ---------------------------------------------------------------------
def dpms_hparam_single_subsample(
    X_raw_full,
    y_full,
    subsample_n,
    epsilon_modes,
    clip_multiplier,
    m,
    scaler,
    true_means_scaled,
    run,
    base_seed=12345,
):
    rng = np.random.default_rng(base_seed + run)

    X_raw_sub, y_sub = stratified_subsample(
        X_raw_full,
        y_full,
        n_total=subsample_n,
        rng=rng
    )

    X_sub, pca_shared_sub, pca_info_sub = build_shared_representation(
        X_raw_sub,
        scaler,
        seed=base_seed + 1000 + run,
    )
    h_sub = silverman_bandwidth(X_sub)

    if run == 0:
        diag_sub = dap_grid_diagnostic(X_sub)
        print_dap_grid_diagnostic(f"sweep n_sub={subsample_n}", diag_sub)
        print(
            f"[{now_str()}] [pca] sweep n_sub={subsample_n}: "
            f"dim={pca_info_sub['pca_dim']}, whiten={pca_info_sub['pca_whiten']}, "
            f"cumvar={pca_info_sub['cumvar']:.6f}"
        )

    rng_dp = np.random.default_rng(base_seed + 2000 + run)

    t0 = time.time()
    modes_dpms_run, labels_dpms_run = run_dpgrams_c_mnist(
        data=X_sub,
        epsilon_modes=epsilon_modes,
        h=h_sub,
        rng=rng_dp,
        k_est=merge_n_clusters,
        clip_multiplier=clip_multiplier,
        m=m,
        return_info=False,
    )
    runtime = time.time() - t0

    if modes_dpms_run.size == 0:
        return np.nan, np.nan, np.nan, float(runtime)

    labels_dpms_run = relabel_clusters(y_sub, labels_dpms_run, merge_n_clusters)
    ari, nmi = compute_metrics(y_sub, labels_dpms_run)

    modes_scaled = centers_to_standardized_784(pca_shared_sub, modes_dpms_run)
    mse = mode_matching_mse(true_means_scaled.copy(), modes_scaled.copy())

    return float(ari), float(nmi), float(mse), float(runtime)


def subsampling_effect_clip_grid(
    X_raw_full,
    y_full,
    subsample_sizes,
    clip_values,
    epsilon_modes,
    n_reps,
    scaler,
    true_means_scaled,
    base_seed=12345,
):
    results_by_n = {}

    for n_sub in subsample_sizes:
        print(f"\n[{now_str()}] [subsample-effect][C*] n_sub={n_sub}")
        stats_list = []
        for cm in clip_values:
            ari_vals, nmi_vals, mse_vals, time_vals = [], [], [], []
            for run in range(n_reps):
                ari, nmi, mse, rt = dpms_hparam_single_subsample(
                    X_raw_full=X_raw_full,
                    y_full=y_full,
                    subsample_n=n_sub,
                    epsilon_modes=epsilon_modes,
                    clip_multiplier=cm,
                    m=None,
                    scaler=scaler,
                    true_means_scaled=true_means_scaled,
                    run=run + int(1000 * cm),
                    base_seed=base_seed,
                )
                ari_vals.append(ari)
                nmi_vals.append(nmi)
                mse_vals.append(mse)
                time_vals.append(rt)

            ari_vals = np.array(ari_vals, dtype=float)
            nmi_vals = np.array(nmi_vals, dtype=float)
            mse_vals = np.array(mse_vals, dtype=float)
            time_vals = np.array(time_vals, dtype=float)

            stats_list.append({
                "clip_multiplier": float(cm),
                "mean_ari": float(np.nanmean(ari_vals)),
                "std_ari": float(np.nanstd(ari_vals, ddof=1)),
                "mean_nmi": float(np.nanmean(nmi_vals)),
                "std_nmi": float(np.nanstd(nmi_vals, ddof=1)),
                "mean_mse": float(np.nanmean(mse_vals)),
                "std_mse": float(np.nanstd(mse_vals, ddof=1)),
                "mean_time": float(np.nanmean(time_vals)),
                "std_time": float(np.nanstd(time_vals, ddof=1)),
            })

        stats_list.sort(key=lambda r: r["clip_multiplier"])
        results_by_n[n_sub] = stats_list

    return results_by_n


def subsampling_effect_m_grid(
    X_raw_full,
    y_full,
    subsample_sizes,
    m_frac_grid,
    epsilon_modes,
    clip_multiplier_fixed,
    n_reps,
    scaler,
    true_means_scaled,
    base_seed=22345,
):
    results_by_n = {}

    for n_sub in subsample_sizes:
        print(f"\n[{now_str()}] [subsample-effect][m] n_sub={n_sub}")
        m_grid = sorted(set(max(1, int(frac * n_sub)) for frac in m_frac_grid))
        stats_list = []

        for m_val in m_grid:
            ari_vals, nmi_vals, mse_vals, time_vals = [], [], [], []
            for run in range(n_reps):
                ari, nmi, mse, rt = dpms_hparam_single_subsample(
                    X_raw_full=X_raw_full,
                    y_full=y_full,
                    subsample_n=n_sub,
                    epsilon_modes=epsilon_modes,
                    clip_multiplier=clip_multiplier_fixed,
                    m=int(m_val),
                    scaler=scaler,
                    true_means_scaled=true_means_scaled,
                    run=run + int(10 * m_val),
                    base_seed=base_seed,
                )
                ari_vals.append(ari)
                nmi_vals.append(nmi)
                mse_vals.append(mse)
                time_vals.append(rt)

            ari_vals = np.array(ari_vals, dtype=float)
            nmi_vals = np.array(nmi_vals, dtype=float)
            mse_vals = np.array(mse_vals, dtype=float)
            time_vals = np.array(time_vals, dtype=float)

            stats_list.append({
                "m": int(m_val),
                "mean_ari": float(np.nanmean(ari_vals)),
                "std_ari": float(np.nanstd(ari_vals, ddof=1)),
                "mean_nmi": float(np.nanmean(nmi_vals)),
                "std_nmi": float(np.nanstd(nmi_vals, ddof=1)),
                "mean_mse": float(np.nanmean(mse_vals)),
                "std_mse": float(np.nanstd(mse_vals, ddof=1)),
                "mean_time": float(np.nanmean(time_vals)),
                "std_time": float(np.nanstd(time_vals, ddof=1)),
            })

        stats_list.sort(key=lambda r: r["m"])
        results_by_n[n_sub] = stats_list

    return results_by_n


def plot_subsample_effect_grid(
    results_by_n,
    subsample_sizes,
    x_key,
    metric_key,
    x_label,
    y_label,
    title_prefix,
    out_path,
    log_x=True,
):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    axes = axes.flatten()

    for ax, n_sub in zip(axes, subsample_sizes):
        stats_list = results_by_n.get(n_sub, [])
        if not stats_list:
            ax.set_visible(False)
            continue

        xs = [r[x_key] for r in stats_list]
        ys = [r[f"mean_{metric_key}"] for r in stats_list]
        yerr = [r[f"std_{metric_key}"] for r in stats_list]

        ax.errorbar(
            xs,
            ys,
            yerr=yerr,
            marker="o",
            linestyle="-",
            linewidth=2,
            markersize=6,
            capsize=3,
        )
        if log_x:
            ax.set_xscale("log")
        ax.set_title(f"Subsample n = {n_sub}")
        ax.grid(True, alpha=0.4)

    axes[0].set_ylabel(y_label)
    axes[2].set_ylabel(y_label)
    axes[2].set_xlabel(x_label)
    axes[3].set_xlabel(x_label)

    fig.suptitle(title_prefix, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=120)
    plt.show()
    print(f"[{now_str()}] [saved] {title_prefix} -> {out_path}")


def write_run_configuration(f, pca_info, diag_main, init_info=None):
    f.write("MNIST subsampled experiment with PCA-3 whitening and public-grid DAP.\n")
    f.write(f"Main subsample_n = {subsample_n}\n")
    f.write(f"PCA dimension = {pca_info['pca_dim']}\n")
    f.write(f"PCA whitening = {pca_info['pca_whiten']}\n")
    f.write(f"PCA cumulative explained variance = {pca_info['cumvar']:.8f}\n")
    f.write(
        "PCA explained variance ratios = "
        + ", ".join(f"{v:.8f}" for v in pca_info["explained_variance_ratio"])
        + "\n"
    )
    f.write("DP-GRAMS-C is called only through dpms_private.\n")
    f.write("DP-GRAMS-C candidate_points = None; no data points are used as DAP candidates.\n")
    f.write(f"DP-GRAMS-C dap_init_strategy = {DEFAULT_DAP_INIT_STRATEGY}\n")
    f.write(f"DP-GRAMS-C beta_dap = {DEFAULT_BETA_DAP}\n")
    f.write(f"DP-GRAMS-C dap_score_multiplier = {DEFAULT_DAP_SCORE_MULTIPLIER}\n")
    f.write(f"DP-GRAMS-C c_rho = {DEFAULT_C_RHO}\n")
    f.write(f"DP-GRAMS-C kappa_init = {DEFAULT_KAPPA_INIT}\n")
    f.write(f"DP-GRAMS-C init_epsilon_frac = {DEFAULT_INIT_EPSILON_FRAC}\n")
    f.write(f"DP-GRAMS-C default clip_multiplier = {DEFAULT_CLIP_MULTIPLIER}\n")
    f.write(f"DP-GRAMS-C R = {DEFAULT_R}\n")
    f.write("DAP grid diagnostic, computed arithmetically before DP-GRAMS-C:\n")
    f.write(f"  n = {diag_main['n']}\n")
    f.write(f"  d = {diag_main['d']}\n")
    f.write(f"  R ≈ {diag_main['R']:.8f}\n")
    f.write(f"  h_dap ≈ {diag_main['h_dap']:.8f}\n")
    f.write(f"  h_score ≈ {diag_main['h_score']:.8f}\n")
    f.write(f"  axis_count ≈ {diag_main['axis_count']}\n")
    f.write(f"  full_grid_candidates ≈ {diag_main['grid_count']}\n")
    f.write(f"  grid_memory_GiB ≈ {diag_main['grid_gib']:.6f}\n")
    f.write(f"  dense_cdist_memory_GiB ≈ {diag_main['dense_cdist_gib']:.6f}\n")

    if init_info is not None:
        f.write("DP-GRAMS-C returned initialization diagnostics:\n")
        for attr in [
            "d_ambient",
            "dap_init_strategy",
            "h_used",
            "h_dap_used",
            "h_score_used",
            "R_used",
            "c_rho",
            "k",
            "epsilon_init",
            "eps_draw",
        ]:
            if hasattr(init_info, attr):
                f.write(f"  {attr}: {getattr(init_info, attr)}\n")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    # ------------------------------------------------------------
    # Load full MNIST
    # ------------------------------------------------------------
    print(f"[{now_str()}] Loading FULL MNIST dataset...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X_raw_full = mnist.data.astype(np.float32)
    y_full = mnist.target.astype(int)
    print(f"[{now_str()}] Full MNIST shape: {X_raw_full.shape}")

    # ------------------------------------------------------------
    # Standardize full 784D and compute true means in that space
    # ------------------------------------------------------------
    print(f"[{now_str()}] Fitting full-data StandardScaler and computing true means...")
    scaler = StandardScaler()
    X_scaled_full = scaler.fit_transform(X_raw_full)
    true_means_scaled = np.array([
        X_scaled_full[y_full == c].mean(axis=0)
        for c in np.unique(y_full)
    ])
    del X_scaled_full

    # ------------------------------------------------------------
    # Stratified subsample for main experiments
    # ------------------------------------------------------------
    print(f"[{now_str()}] Stratified subsampling to {subsample_n} points...")
    rng_sub = np.random.default_rng(base_rng_seed)
    X_raw, y_true = stratified_subsample(
        X_raw_full,
        y_full,
        n_total=subsample_n,
        rng=rng_sub
    )
    print(f"[{now_str()}] Subsampled shape: {X_raw.shape}")

    # ------------------------------------------------------------
    # Shared PCA-3 whitened representation on standardized subsample
    # ------------------------------------------------------------
    print(f"[{now_str()}] Building PCA-{PCA_DIM} whitened shared representation...")
    X, pca_shared, pca_info = build_shared_representation(
        X_raw,
        scaler,
        seed=base_rng_seed,
    )
    print(f"[{now_str()}] Shared representation shape: {X.shape}")
    print(f"[{now_str()}] PCA dimension = {pca_info['pca_dim']}")
    print(f"[{now_str()}] PCA whitening = {pca_info['pca_whiten']}")
    print(f"[{now_str()}] PCA cumulative explained variance = {pca_info['cumvar']:.6f}")

    diag_main = dap_grid_diagnostic(X)
    print_dap_grid_diagnostic("main subsample", diag_main)

    true_means = np.array([
        X[y_true == c].mean(axis=0)
        for c in np.unique(y_true)
    ])

    # ------------------------------------------------------------
    # Single-run baselines
    # ------------------------------------------------------------
    print(f"[{now_str()}] Running single-run baselines on subsample...")

    rng_ms = np.random.default_rng(base_rng_seed)
    h_shared = silverman_bandwidth(X)
    print(f"[{now_str()}] [DEBUG] bandwidth h = {h_shared:.6e}")

    (raw_ms_modes, ms_time) = timed(
        mean_shift,
        X,
        T=ms_T,
        bandwidth=h_shared,
        p=ms_p,
        seed=rng_ms
    )
    ms_merged_modes = merge_modes_agglomerative(
        raw_ms_modes,
        n_clusters=merge_n_clusters,
        random_state=base_rng_seed
    )
    dists_ms = np.linalg.norm(
        X[:, None, :] - ms_merged_modes[None, :, :],
        axis=2
    )
    labels_ms = np.argmin(dists_ms, axis=1)
    labels_ms = relabel_clusters(y_true, labels_ms, merge_n_clusters)

    kmeans = KMeans(
        n_clusters=merge_n_clusters,
        random_state=base_rng_seed,
        n_init=10
    )
    (labels_km, km_time) = timed(kmeans.fit_predict, X)
    modes_km = kmeans.cluster_centers_
    labels_km = relabel_clusters(y_true, labels_km, merge_n_clusters)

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
        else dp_kmeans.predict(X)
    )
    modes_dpkm = dp_kmeans.cluster_centers_
    labels_dpkm = relabel_clusters(y_true, labels_dpkm, merge_n_clusters)

    rng_dpms = np.random.default_rng(base_rng_seed)
    (((modes_dpms, labels_dpms), h_used, init_info), dpms_time) = timed(
        run_dpgrams_c_mnist,
        data=X,
        epsilon_modes=1.0,
        h=h_shared,
        rng=rng_dpms,
        k_est=merge_n_clusters,
        clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
        m=None,
        return_info=True,
    )
    labels_dpms = relabel_clusters(y_true, labels_dpms, merge_n_clusters)

    algorithms = ["MS Clustering", "DP-GRAMS-C", "KMeans", "DP-KMeans"]
    labels_list = [labels_ms, labels_dpms, labels_km, labels_dpkm]
    modes_list = [ms_merged_modes, modes_dpms, modes_km, modes_dpkm]
    runtimes = [ms_time, dpms_time, km_time, dpkm_time]

    metrics = {}
    mse_centroids = {}
    for alg, labels, modes in zip(algorithms, labels_list, modes_list):
        ari, nmi = compute_metrics(y_true, labels)
        metrics[alg] = (ari, nmi)

        modes_scaled = centers_to_standardized_784(pca_shared, modes)
        mse_centroids[alg] = mode_matching_mse(
            true_means_scaled.copy(),
            modes_scaled.copy()
        )

    single_csv = os.path.join(
        results_dir, "clustering_metrics_single_run.csv"
    )
    with open(single_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Algorithm", "ARI", "NMI", "MSE", "Runtime(s)",
                "pca_dim", "pca_whiten", "pca_cumvar",
                "dap_init_strategy", "candidate_points",
            ]
        )
        for alg, rt in zip(algorithms, runtimes):
            ari, nmi = metrics[alg]
            writer.writerow([
                alg,
                ari,
                nmi,
                mse_centroids[alg],
                rt,
                pca_info["pca_dim"],
                pca_info["pca_whiten"],
                pca_info["cumvar"],
                DEFAULT_DAP_INIT_STRATEGY if alg == "DP-GRAMS-C" else "",
                "None" if alg == "DP-GRAMS-C" else "",
            ])
    print(f"[{now_str()}] Single-run clustering metrics saved to {single_csv}")

    single_txt = os.path.join(
        results_dir, "clustering_metrics_single_run.txt"
    )
    with open(single_txt, "w") as f:
        write_run_configuration(f, pca_info, diag_main, init_info=init_info)
        f.write(f"Shared bandwidth h = {float(h_shared):.8f}\n")
        f.write(f"DP-GRAMS h_used = {float(h_used):.8f}\n")
        f.write("\nSingle-run results:\n")
        for alg, rt in zip(algorithms, runtimes):
            ari, nmi = metrics[alg]
            f.write(
                f"{alg}: ARI={ari:.4f}, NMI={nmi:.4f}, "
                f"MSE={mse_centroids[alg]:.6f}, "
                f"Runtime={rt:.4f}s\n"
            )
    print(f"[{now_str()}] Single-run clustering metrics (text) saved to {single_txt}")

    print("\nSingle-run metrics (PCA-3 whitened clustering space; MSE in standardized 784D):")
    print(f"{'Alg':<18} {'ARI':>6} {'NMI':>6} "
          f"{'MSE_centroids':>14} {'Runtime(s)':>12}")
    for alg, rt in zip(algorithms, runtimes):
        ari, nmi = metrics[alg]
        print(
            f"{alg:<18} {ari:6.3f} {nmi:6.3f} "
            f"{mse_centroids[alg]:14.6f} {rt:12.4f}"
        )

    # ------------------------------------------------------------
    # Clustering comparison
    # ------------------------------------------------------------
    print(f"[{now_str()}] Generating clustering comparison plot...")

    X_2d, true_means_2d, modes_2d_list = make_2d_view(
        X,
        modes_list,
        true_means,
        seed=base_rng_seed,
    )

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    palette = sns.color_palette("tab10", merge_n_clusters)
    global_handles, global_labels = [], []

    for ax, alg, labels_pred, modes_2d in zip(
        axes, algorithms, labels_list, modes_2d_list
    ):
        for i, color in enumerate(palette):
            sc = ax.scatter(
                X_2d[labels_pred == i, 0],
                X_2d[labels_pred == i, 1],
                c=[color],
                s=5,
                alpha=0.6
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
            linewidths=2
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
            linewidths=2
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
        title="Cluster Assignments & Centroids"
    )
    plt.setp(legend.get_title(), fontsize=11, fontweight="bold")

    fig.suptitle(
        "Clustering Comparison on MNIST (PCA-3 whitened, grid DAP)",
        fontsize=18,
        y=.95
    )

    save_path_clusters = os.path.join(
        results_dir, "mnist_subsample_clustering_comparison.pdf"
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(save_path_clusters, dpi=120)
    plt.show()
    print(f"[{now_str()}] Clustering comparison saved to: {save_path_clusters}")

    # ------------------------------------------------------------
    # Privacy-utility experiments
    # ------------------------------------------------------------
    print(
        f"[{now_str()}] Starting privacy-utility experiments "
        f"({len(eps_modes_list)} eps x {n_runs} runs) on subsample..."
    )

    dpms_perrun_csv = os.path.join(
        results_dir, "dpms_per_run_results.csv"
    )
    dpkm_perrun_csv = os.path.join(
        results_dir, "dpkm_per_run_results.csv"
    )

    with open(dpms_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Algorithm", "Eps_modes", "Run", "Seed",
            "ARI", "NMI", "MSE",
            "Runtime_s", "timestamp",
            "pca_dim", "pca_whiten", "dap_init_strategy", "candidate_points",
        ])
    with open(dpkm_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Algorithm", "Eps_modes", "Run", "Seed",
            "ARI", "NMI", "MSE",
            "Runtime_s", "timestamp",
            "pca_dim", "pca_whiten",
        ])

    dpms_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpkm_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpms_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpkm_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
    dpms_times_mean, dpms_times_std = [], []
    dpkm_times_mean, dpkm_times_std = [], []

    for eps in eps_modes_list:
        print(
            f"\n[{now_str()}] === epsilon_modes = {eps} "
            f"(subsample {subsample_n/1000:.1f}k, PCA-{PCA_DIM} whitened) ==="
        )

        # DP-GRAMS-C
        ari_list, nmi_list, mse_list, runtimes_list = [], [], [], []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    dpms_single_run,
                    run, X, y_true, eps,
                    merge_n_clusters,
                    pca_shared, true_means_scaled,
                    h_shared,
                    base_rng_seed
                ): run
                for run in range(n_runs)
            }
            for fut in as_completed(futures):
                run_id = futures[fut]
                try:
                    _, _, (ari, nmi), mse, runtime, seed = fut.result()
                except Exception as e:
                    print(f"[{now_str()}] [ERROR] DPMS run {run_id}, eps={eps}: {e}")
                    continue

                ari_list.append(ari)
                nmi_list.append(nmi)
                mse_list.append(mse)
                runtimes_list.append(runtime)

                with open(dpms_perrun_csv, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "DP-GRAMS-C", eps, run_id, seed,
                        ari, nmi, mse, runtime, now_str(),
                        PCA_DIM, PCA_WHITEN, DEFAULT_DAP_INIT_STRATEGY, "None",
                    ])

        for key, arr in zip(
            ["ARI", "NMI", "MSE"],
            [ari_list, nmi_list, mse_list]
        ):
            if arr:
                dpms_metrics[key].append(float(np.mean(arr)))
                dpms_err[key].append(float(np.std(arr, ddof=1)))
            else:
                dpms_metrics[key].append(np.nan)
                dpms_err[key].append(np.nan)
        dpms_times_mean.append(
            float(np.mean(runtimes_list)) if runtimes_list else np.nan
        )
        dpms_times_std.append(
            float(np.std(runtimes_list, ddof=1))
            if len(runtimes_list) > 1 else 0.0
        )

        # DP-KMeans
        ari_list, nmi_list, mse_list, runtimes_list = [], [], [], []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    dpkm_single_run,
                    run, X, y_true, eps,
                    merge_n_clusters,
                    pca_shared, true_means_scaled,
                    base_rng_seed
                ): run
                for run in range(n_runs)
            }
            for fut in as_completed(futures):
                run_id = futures[fut]
                try:
                    _, _, (ari, nmi), mse, runtime, seed = fut.result()
                except Exception as e:
                    print(f"[{now_str()}] [ERROR] DP-KMeans run {run_id}, eps={eps}: {e}")
                    continue

                ari_list.append(ari)
                nmi_list.append(nmi)
                mse_list.append(mse)
                runtimes_list.append(runtime)

                with open(dpkm_perrun_csv, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "DP-KMeans", eps, run_id, seed,
                        ari, nmi, mse, runtime, now_str(),
                        PCA_DIM, PCA_WHITEN,
                    ])

        for key, arr in zip(
            ["ARI", "NMI", "MSE"],
            [ari_list, nmi_list, mse_list]
        ):
            if arr:
                dpkm_metrics[key].append(float(np.mean(arr)))
                dpkm_err[key].append(float(np.std(arr, ddof=1)))
            else:
                dpkm_metrics[key].append(np.nan)
                dpkm_err[key].append(np.nan)
        dpkm_times_mean.append(
            float(np.mean(runtimes_list)) if runtimes_list else np.nan
        )
        dpkm_times_std.append(
            float(np.std(runtimes_list, ddof=1))
            if len(runtimes_list) > 1 else 0.0
        )

    agg_csv = os.path.join(
        results_dir, "privacy_utility_metrics_subsample.csv"
    )
    with open(agg_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Eps_modes", "Algorithm",
            "ARI", "NMI", "MSE",
            "Std_ARI", "Std_NMI", "Std_MSE",
            "Mean_Runtime(s)", "Std_Runtime(s)",
            "pca_dim", "pca_whiten", "dap_init_strategy", "candidate_points",
        ])
        for i, eps in enumerate(eps_modes_list):
            writer.writerow([
                eps, "DP-GRAMS-C",
                dpms_metrics["ARI"][i], dpms_metrics["NMI"][i], dpms_metrics["MSE"][i],
                dpms_err["ARI"][i], dpms_err["NMI"][i], dpms_err["MSE"][i],
                dpms_times_mean[i], dpms_times_std[i],
                PCA_DIM, PCA_WHITEN, DEFAULT_DAP_INIT_STRATEGY, "None",
            ])
            writer.writerow([
                eps, "DP-KMeans",
                dpkm_metrics["ARI"][i], dpkm_metrics["NMI"][i], dpkm_metrics["MSE"][i],
                dpkm_err["ARI"][i], dpkm_err["NMI"][i], dpkm_err["MSE"][i],
                dpkm_times_mean[i], dpkm_times_std[i],
                PCA_DIM, PCA_WHITEN, "", "",
            ])
    print(f"[{now_str()}] Aggregated privacy-utility metrics saved to: {agg_csv}")

    for metric in ["ARI", "NMI", "MSE"]:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.errorbar(
            eps_modes_list,
            dpms_metrics[metric],
            yerr=dpms_err[metric],
            marker='o',
            linestyle='-',
            linewidth=2,
            markersize=7,
            capsize=3,
            label="DP-GRAMS-C"
        )

        ax.errorbar(
            eps_modes_list,
            dpkm_metrics[metric],
            yerr=dpkm_err[metric],
            marker='s',
            linestyle='-',
            linewidth=2,
            markersize=7,
            capsize=3,
            label="DP-KMeans"
        )

        ax.set_xscale("log")
        ax.set_xlabel(r"$\epsilon_{\mathrm{modes}}$")
        ax.set_ylabel(metric)
        ax.set_title(f"Privacy-Utility: {metric} (MNIST, PCA-3 whitened)")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="best")

        plt.tight_layout()
        out_path = os.path.join(
            results_dir,
            f"mnist_subsample_privacy_utility_{metric.lower()}.pdf"
        )
        plt.savefig(out_path, dpi=120)
        plt.show()
        print(f"[{now_str()}] Privacy-utility ({metric}) figure saved to: {out_path}")

    # ------------------------------------------------------------
    # Subsampling-effect hyperparameter sweeps
    # ------------------------------------------------------------
    print(
        f"\n[{now_str()}] Starting subsampling-effect experiments for "
        f"DP-GRAMS-C across C^* and m..."
    )

    clip_results_by_n = subsampling_effect_clip_grid(
        X_raw_full=X_raw_full,
        y_full=y_full,
        subsample_sizes=subsample_sizes_hparam,
        clip_values=clip_grid_subsample,
        epsilon_modes=epsilon_subsample_effect,
        n_reps=n_runs_subsample_effect,
        scaler=scaler,
        true_means_scaled=true_means_scaled,
        base_seed=12345,
    )

    clip_csv_path = os.path.join(
        results_dir, "mnist_dpgrams_c_subsample_effect_clip_stats.csv"
    )
    with open(clip_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "subsample_n", "clip_multiplier",
            "mean_ari", "std_ari", "mean_nmi", "std_nmi",
            "mean_mse", "std_mse", "mean_time", "std_time",
            "pca_dim", "pca_whiten", "dap_init_strategy", "candidate_points",
        ])
        for n_sub in subsample_sizes_hparam:
            for r in clip_results_by_n.get(n_sub, []):
                writer.writerow([
                    n_sub, r["clip_multiplier"],
                    r["mean_ari"], r["std_ari"], r["mean_nmi"], r["std_nmi"],
                    r["mean_mse"], r["std_mse"], r["mean_time"], r["std_time"],
                    PCA_DIM, PCA_WHITEN, DEFAULT_DAP_INIT_STRATEGY, "None",
                ])
    print(f"[{now_str()}] C^* subsampling-effect CSV saved to {clip_csv_path}")

    clip_txt_path = os.path.join(
        results_dir, "mnist_dpgrams_c_subsample_effect_clip_stats.txt"
    )
    with open(clip_txt_path, "w") as f:
        f.write("DP-GRAMS-C subsampling-effect C^* sweep.\n")
        f.write(f"PCA dimension = {PCA_DIM}, PCA whitening = {PCA_WHITEN}\n")
        f.write(f"DAP init strategy = {DEFAULT_DAP_INIT_STRATEGY}, candidate_points = None\n\n")
        for n_sub in subsample_sizes_hparam:
            f.write(f"=== Subsample n = {n_sub} ===\n")
            header = (
                f"{'clip_mult':>10} | {'mean_ari':>9} | {'std_ari':>8} | "
                f"{'mean_nmi':>9} | {'std_nmi':>8} | "
                f"{'mean_mse':>10} | {'std_mse':>9} | "
                f"{'mean_t':>9} | {'std_t':>8}\n"
            )
            f.write(header)
            f.write("-" * len(header) + "\n")
            for r in clip_results_by_n.get(n_sub, []):
                line = (
                    f"{r['clip_multiplier']:10.3f} | "
                    f"{r['mean_ari']:9.4f} | {r['std_ari']:8.4f} | "
                    f"{r['mean_nmi']:9.4f} | {r['std_nmi']:8.4f} | "
                    f"{r['mean_mse']:10.4f} | {r['std_mse']:9.4f} | "
                    f"{r['mean_time']:9.4f} | {r['std_time']:8.4f}\n"
                )
                f.write(line)
            f.write("\n")
    print(f"[{now_str()}] C^* subsampling-effect stats saved to {clip_txt_path}")

    plot_subsample_effect_grid(
        results_by_n=clip_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="clip_multiplier",
        metric_key="ari",
        x_label=r"Clip Multiplier ($C^*$)",
        y_label="ARI",
        title_prefix="DP-GRAMS-C on MNIST: ARI vs $C^*$ across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_clip_ari_grid.pdf"),
        log_x=True,
    )
    plot_subsample_effect_grid(
        results_by_n=clip_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="clip_multiplier",
        metric_key="nmi",
        x_label=r"Clip Multiplier ($C^*$)",
        y_label="NMI",
        title_prefix="DP-GRAMS-C on MNIST: NMI vs $C^*$ across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_clip_nmi_grid.pdf"),
        log_x=True,
    )
    plot_subsample_effect_grid(
        results_by_n=clip_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="clip_multiplier",
        metric_key="mse",
        x_label=r"Clip Multiplier ($C^*$)",
        y_label="Centroid MSE",
        title_prefix="DP-GRAMS-C on MNIST: MSE vs $C^*$ across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_clip_mse_grid.pdf"),
        log_x=True,
    )

    m_results_by_n = subsampling_effect_m_grid(
        X_raw_full=X_raw_full,
        y_full=y_full,
        subsample_sizes=subsample_sizes_hparam,
        m_frac_grid=m_frac_grid_subsample,
        epsilon_modes=epsilon_subsample_effect,
        clip_multiplier_fixed=0.01,
        n_reps=n_runs_subsample_effect,
        scaler=scaler,
        true_means_scaled=true_means_scaled,
        base_seed=54321,
    )

    m_csv_path = os.path.join(
        results_dir, "mnist_dpgrams_c_subsample_effect_minibatch_stats.csv"
    )
    with open(m_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "subsample_n", "m",
            "mean_ari", "std_ari", "mean_nmi", "std_nmi",
            "mean_mse", "std_mse", "mean_time", "std_time",
            "pca_dim", "pca_whiten", "dap_init_strategy", "candidate_points",
        ])
        for n_sub in subsample_sizes_hparam:
            for r in m_results_by_n.get(n_sub, []):
                writer.writerow([
                    n_sub, r["m"],
                    r["mean_ari"], r["std_ari"], r["mean_nmi"], r["std_nmi"],
                    r["mean_mse"], r["std_mse"], r["mean_time"], r["std_time"],
                    PCA_DIM, PCA_WHITEN, DEFAULT_DAP_INIT_STRATEGY, "None",
                ])
    print(f"[{now_str()}] Minibatch subsampling-effect CSV saved to {m_csv_path}")

    m_txt_path = os.path.join(
        results_dir, "mnist_dpgrams_c_subsample_effect_minibatch_stats.txt"
    )
    with open(m_txt_path, "w") as f:
        f.write("DP-GRAMS-C subsampling-effect minibatch sweep.\n")
        f.write(f"PCA dimension = {PCA_DIM}, PCA whitening = {PCA_WHITEN}\n")
        f.write(f"DAP init strategy = {DEFAULT_DAP_INIT_STRATEGY}, candidate_points = None\n\n")
        for n_sub in subsample_sizes_hparam:
            f.write(f"=== Subsample n = {n_sub} ===\n")
            header = (
                f"{'m':>8} | {'mean_ari':>9} | {'std_ari':>8} | "
                f"{'mean_nmi':>9} | {'std_nmi':>8} | "
                f"{'mean_mse':>10} | {'std_mse':>9} | "
                f"{'mean_t':>9} | {'std_t':>8}\n"
            )
            f.write(header)
            f.write("-" * len(header) + "\n")
            for r in m_results_by_n.get(n_sub, []):
                line = (
                    f"{r['m']:8d} | "
                    f"{r['mean_ari']:9.4f} | {r['std_ari']:8.4f} | "
                    f"{r['mean_nmi']:9.4f} | {r['std_nmi']:8.4f} | "
                    f"{r['mean_mse']:10.4f} | {r['std_mse']:9.4f} | "
                    f"{r['mean_time']:9.4f} | {r['std_time']:8.4f}\n"
                )
                f.write(line)
            f.write("\n")
    print(f"[{now_str()}] Minibatch subsampling-effect stats saved to {m_txt_path}")

    plot_subsample_effect_grid(
        results_by_n=m_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="m",
        metric_key="ari",
        x_label="Minibatch size m",
        y_label="ARI",
        title_prefix="DP-GRAMS-C on MNIST: ARI vs m across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_m_ari_grid.pdf"),
        log_x=True,
    )
    plot_subsample_effect_grid(
        results_by_n=m_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="m",
        metric_key="nmi",
        x_label="Minibatch size m",
        y_label="NMI",
        title_prefix="DP-GRAMS-C on MNIST: NMI vs m across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_m_nmi_grid.pdf"),
        log_x=True,
    )
    plot_subsample_effect_grid(
        results_by_n=m_results_by_n,
        subsample_sizes=subsample_sizes_hparam,
        x_key="m",
        metric_key="mse",
        x_label="Minibatch size m",
        y_label="Centroid MSE",
        title_prefix="DP-GRAMS-C on MNIST: MSE vs m across subsamples",
        out_path=os.path.join(results_dir, "mnist_dpgrams_c_subsample_effect_m_mse_grid.pdf"),
        log_x=True,
    )

    print(
        f"\n[{now_str()}] All MNIST subsample experiments completed. "
        f"Results in: {results_dir}"
    )


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
