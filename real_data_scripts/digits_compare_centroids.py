# digits.py

import csv
import gc
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
)
from sklearn.preprocessing import StandardScaler

try:
    from diffprivlib.models import KMeans as DPKMeans
except Exception:
    DPKMeans = None

# ---------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main_scripts.bandwidth import silverman_bandwidth
from main_scripts.mode_matching_mse import mode_matching_mse
from main_scripts.ms import mean_shift
from main_scripts.merge import merge_modes_agglomerative
from real_data_scripts.dp_grams_c import dpms_private

# ---------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------
results_dir = "results/digits_centroid_comparison"
os.makedirs(results_dir, exist_ok=True)

sns.set(style="whitegrid", context="talk")

base_rng_seed = 41
delta = 1e-5
n_runs = 20
merge_n_clusters = 10

# ---------------------------------------------------------------------
# Digits data
# ---------------------------------------------------------------------
digits = load_digits()
X_raw = np.asarray(digits.data, dtype=float)
y_true = np.asarray(digits.target, dtype=int)
n, raw_d = X_raw.shape

# ---------------------------------------------------------------------
# Fixed PCA clustering space
# ---------------------------------------------------------------------
PCA_DIM = 6
PCA_WHITEN = False

# ---------------------------------------------------------------------
# Explicit DP-GRAMS-C defaults
# ---------------------------------------------------------------------
DEFAULT_CLIP_MULTIPLIER = 1
DEFAULT_KAPPA_INIT = 5.0
DEFAULT_INIT_EPSILON_FRAC = 0.1
DEFAULT_ETA = 1.0
DEFAULT_BETA_DAP = 3.0
DEFAULT_C_RHO = 5.0
DEFAULT_DAP_SCORE_MULTIPLIER = 2.0
DEFAULT_DAP_GRID_MULTIPLIER = 5.0
DEFAULT_R = None
DEFAULT_CANDIDATE_POINTS = None
DEFAULT_BANDWIDTH_MULTIPLIER = 1.0
DEFAULT_M_FRACTION = 1.0

# ---------------------------------------------------------------------
# Experiment grids
# ---------------------------------------------------------------------
epsilon_list = [0.25, 0.5, 1.0, 2.5, 5.0]
clip_grid = [ 0.1, 0.5, 1, 5, 10]
m_frac_grid = [0.1, 0.2, 0.5, 1]
n_reps_hparam = 20
epsilon_hparam = 1.0

# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

pca_shared = PCA(
    n_components=PCA_DIM,
    whiten=PCA_WHITEN,
    random_state=base_rng_seed,
)
X = pca_shared.fit_transform(X_scaled)

true_means_scaled = np.array([
    X_scaled[y_true == c].mean(axis=0)
    for c in np.unique(y_true)
])
true_means = np.array([
    X[y_true == c].mean(axis=0)
    for c in np.unique(y_true)
])

h_silverman = silverman_bandwidth(X)
h_base = float(DEFAULT_BANDWIDTH_MULTIPLIER * h_silverman)
ms_T = int(np.ceil(np.log(max(2, n))))
ms_p = 0.1

# DAP grid diagnostic for current defaults.
h_dap_base = (np.log(max(3, n)) / n) ** (1.0 / (PCA_DIM + 2.0 * DEFAULT_BETA_DAP))
h_dap_default = DEFAULT_DAP_GRID_MULTIPLIER * h_dap_base

if DEFAULT_R is None:
    # Match dp_grams.py robust fallback: choose R so that about 90%
    # of sample points lie inside the public box [-R, R]^d.
    point_radii = np.max(np.abs(X), axis=1)
    R_dap_diagnostic = float(np.quantile(point_radii, 0.90))
    R_dap_source = "inferred as 90% quantile of max abs PCA coordinate per sample"
else:
    R_dap_diagnostic = float(DEFAULT_R)
    R_dap_source = "user-specified DEFAULT_R"

if not (np.isfinite(R_dap_diagnostic) and R_dap_diagnostic > 0.0):
    raise ValueError("DAP grid diagnostic radius must be finite and positive.")

axis_len_default = (
    int(np.ceil(R_dap_diagnostic / h_dap_default))
    - int(np.floor(-R_dap_diagnostic / h_dap_default))
    + 1
)
grid_points_default = int(axis_len_default ** PCA_DIM)
cdist_gib_default = grid_points_default * n * 8.0 / (1024.0 ** 3)

print("[setup] digits dataset")
print(f"[setup] X_raw shape = {X_raw.shape}")
print(f"[pca] PCA_DIM={PCA_DIM}, PCA_WHITEN={PCA_WHITEN}")
print(f"[pca] cumulative variance = {float(np.sum(pca_shared.explained_variance_ratio_)):.6f}")
print(f"[bandwidth] Silverman h = {h_silverman:.6f}")
print(f"[bandwidth] h used = {h_base:.6f} = {DEFAULT_BANDWIDTH_MULTIPLIER} * Silverman")
print(
    "[dap-grid] "
    f"R={R_dap_diagnostic:.6f} ({R_dap_source}), "
    f"h_dap={h_dap_default:.6f}, axis={axis_len_default}, "
    f"grid_points={grid_points_default:,}, cdist_GiB≈{cdist_gib_default:.3f}"
)
print("[dap-grid] candidate_points=None, so DP-GRAMS-C uses public DAP grid candidates.")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def pca_to_scaled(centers):
    centers = np.asarray(centers, dtype=float)
    if centers.size == 0:
        return np.empty((0, X_scaled.shape[1]), dtype=float)
    return pca_shared.inverse_transform(np.atleast_2d(centers))


def compute_metrics(y_true_local, labels):
    ari = adjusted_rand_score(y_true_local, labels)
    nmi = normalized_mutual_info_score(y_true_local, labels)
    return float(ari), float(nmi)


def standard_error(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def timed(func, *args, **kwargs):
    start = time.time()
    out = func(*args, **kwargs)
    return out, time.time() - start


def relabel_clusters(y_true_local, y_pred, n_clusters=10):
    cm = confusion_matrix(y_true_local, y_pred, labels=range(n_clusters))
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping.get(label, label) for label in y_pred], dtype=int)


def fit_dpkmeans(X_input, n_clusters, epsilon, random_state):
    if DPKMeans is None:
        raise RuntimeError("diffprivlib is not installed; DP-KMeans is skipped.")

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


def run_dpgrams_c_digits(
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
    if m is None:
        m = max(1, int(DEFAULT_M_FRACTION * data.shape[0]))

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
        dap_grid_multiplier=DEFAULT_DAP_GRID_MULTIPLIER,
        R=DEFAULT_R,
        candidate_points=DEFAULT_CANDIDATE_POINTS,
        return_info=return_info,
    )


def evaluate_centers_and_labels(modes, labels):
    labels = relabel_clusters(y_true, labels, merge_n_clusters)
    ari, nmi = compute_metrics(y_true, labels)
    mse = mode_matching_mse(true_means_scaled.copy(), pca_to_scaled(modes).copy())
    return labels, float(ari), float(nmi), float(mse)


def make_2d_view(X_in, centers_list, true_means_in, seed):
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


# ---------------------------------------------------------------------
# Base comparison
# ---------------------------------------------------------------------
rng_ms = np.random.default_rng(base_rng_seed)
(raw_ms_modes, ms_time) = timed(
    mean_shift,
    X,
    T=ms_T,
    bandwidth=h_base,
    p=ms_p,
    seed=rng_ms,
)
ms_merged_modes = merge_modes_agglomerative(
    raw_ms_modes,
    n_clusters=merge_n_clusters,
    random_state=base_rng_seed,
)
dists_ms = np.linalg.norm(X[:, None, :] - ms_merged_modes[None, :, :], axis=2)
labels_ms_raw = np.argmin(dists_ms, axis=1)
labels_ms, ms_ari, ms_nmi, ms_mse = evaluate_centers_and_labels(ms_merged_modes, labels_ms_raw)

rng_dp = np.random.default_rng(base_rng_seed)
(((modes_dp, labels_dp_raw), h_used, init_info), dp_time) = timed(
    run_dpgrams_c_digits,
    data=X,
    epsilon_modes=1.0,
    h=h_base,
    rng=rng_dp,
    k_est=merge_n_clusters,
    clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
    return_info=True,
)
labels_dp, dp_ari, dp_nmi, dp_mse = evaluate_centers_and_labels(modes_dp, labels_dp_raw)

kmeans = KMeans(
    n_clusters=merge_n_clusters,
    random_state=base_rng_seed,
    n_init=10,
)
(labels_km_raw, km_time) = timed(kmeans.fit_predict, X)
modes_km = kmeans.cluster_centers_
labels_km, km_ari, km_nmi, km_mse = evaluate_centers_and_labels(modes_km, labels_km_raw)

algorithms = ["MS Clustering", "DP-GRAMS-C", "KMeans"]
labels_list = [labels_ms, labels_dp, labels_km]
modes_list = [ms_merged_modes, modes_dp, modes_km]
runtimes = [ms_time, dp_time, km_time]
metrics = {
    "MS Clustering": (ms_ari, ms_nmi),
    "DP-GRAMS-C": (dp_ari, dp_nmi),
    "KMeans": (km_ari, km_nmi),
}
mse_centroids = {
    "MS Clustering": ms_mse,
    "DP-GRAMS-C": dp_mse,
    "KMeans": km_mse,
}

if DPKMeans is not None:
    (dp_kmeans, dpkm_time) = timed(
        fit_dpkmeans,
        X,
        merge_n_clusters,
        1.0,
        base_rng_seed,
    )
    labels_dpkm_raw = (
        dp_kmeans.labels_.astype(int)
        if hasattr(dp_kmeans, "labels_")
        else dp_kmeans.predict(X)
    )
    modes_dpkm = dp_kmeans.cluster_centers_
    labels_dpkm, dpkm_ari, dpkm_nmi, dpkm_mse = evaluate_centers_and_labels(
        modes_dpkm,
        labels_dpkm_raw,
    )
    algorithms.append("DP-KMeans")
    labels_list.append(labels_dpkm)
    modes_list.append(modes_dpkm)
    runtimes.append(dpkm_time)
    metrics["DP-KMeans"] = (dpkm_ari, dpkm_nmi)
    mse_centroids["DP-KMeans"] = dpkm_mse
else:
    print("[skip] diffprivlib is not installed; skipping DP-KMeans.")

# ---------------------------------------------------------------------
# Save base metrics
# ---------------------------------------------------------------------
csv_file = os.path.join(results_dir, "clustering_metrics.csv")
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Algorithm", "ARI", "NMI", "MSE", "Runtime(s)"])
    for alg, rt in zip(algorithms, runtimes):
        ari, nmi = metrics[alg]
        writer.writerow([alg, ari, nmi, mse_centroids[alg], rt])

txt_file = os.path.join(results_dir, "clustering_metrics.txt")
with open(txt_file, "w") as f:
    f.write("Digits comparison with standardized raw features and fixed PCA clustering space\n")
    f.write(f"n = {n}, raw d = {raw_d}, PCA_DIM = {PCA_DIM}, PCA_WHITEN = {PCA_WHITEN}\n")
    f.write(f"PCA cumulative variance = {float(np.sum(pca_shared.explained_variance_ratio_)):.8f}\n")
    f.write("All methods clustered on the shared PCA representation.\n")
    f.write("Centroid MSE is computed after inverse PCA back to standardized raw feature space.\n")
    f.write("DP-GRAMS-C candidate_points = None; public-box grid DAP is used.\n")
    f.write(f"DP-GRAMS-C internal d_ambient = {int(init_info.d_ambient)}\n")
    f.write(f"DP-GRAMS-C candidate_source = {getattr(init_info, 'candidate_source', 'unknown')}\n")
    f.write(f"DAP grid R diagnostic = {R_dap_diagnostic:.8f} ({R_dap_source})\n")
    f.write(f"DAP grid points = {grid_points_default}\n")
    f.write(f"DAP grid h_dap = {h_dap_default:.8f}\n")
    f.write(f"DAP grid cdist_GiB approx = {cdist_gib_default:.6f}\n")
    f.write(f"Silverman bandwidth = {float(h_silverman):.8f}\n")
    f.write(f"Bandwidth multiplier = {DEFAULT_BANDWIDTH_MULTIPLIER}\n")
    f.write(f"DP-GRAMS h_used = {float(h_used):.8f}\n")
    f.write(
        "DP-GRAMS-C settings: "
        f"kappa_init={DEFAULT_KAPPA_INIT}, "
        f"init_epsilon_frac={DEFAULT_INIT_EPSILON_FRAC}, "
        f"clip_multiplier={DEFAULT_CLIP_MULTIPLIER}, "
        f"m_fraction={DEFAULT_M_FRACTION}, "
        f"eta={DEFAULT_ETA}, "
        f"c_rho={DEFAULT_C_RHO}, "
        f"dap_score_multiplier={DEFAULT_DAP_SCORE_MULTIPLIER}, "
        f"dap_grid_multiplier={DEFAULT_DAP_GRID_MULTIPLIER}, "
        f"R={DEFAULT_R}, "
        f"candidate_points={DEFAULT_CANDIDATE_POINTS}\n"
    )
    for alg, rt in zip(algorithms, runtimes):
        ari, nmi = metrics[alg]
        f.write(
            f"{alg}: ARI={ari:.4f}, NMI={nmi:.4f}, "
            f"MSE={mse_centroids[alg]:.6f}, Runtime={rt:.4f}s\n"
        )

print("\nMetrics (clustering on shared PCA representation; MSE in standardized raw space):")
print(f"{'Alg':<14} {'ARI':>6} {'NMI':>6} {'MSE_centroids':>14} {'Runtime(s)':>12}")
for alg, rt in zip(algorithms, runtimes):
    ari, nmi = metrics[alg]
    print(f"{alg:<14} {ari:6.3f} {nmi:6.3f} {mse_centroids[alg]:14.6f} {rt:12.4f}")

# ---------------------------------------------------------------------
# 2D visualization
# ---------------------------------------------------------------------
X_2d, true_means_2d, modes_2d_list = make_2d_view(
    X,
    modes_list,
    true_means,
    seed=base_rng_seed,
)

fig, axes = plt.subplots(1, len(algorithms), figsize=(5 * len(algorithms), 5.5))
axes = np.atleast_1d(axes)
palette = sns.color_palette("tab10", merge_n_clusters)

global_handles = []
global_labels = []
for ax, alg, labels_pred, modes_2d in zip(axes, algorithms, labels_list, modes_2d_list):
    for i, color in enumerate(palette):
        sc = ax.scatter(
            X_2d[labels_pred == i, 0],
            X_2d[labels_pred == i, 1],
            c=[color],
            s=15,
            alpha=0.7,
        )
        if len(global_handles) < merge_n_clusters:
            global_handles.append(sc)
            global_labels.append(f"Cluster {i}")

    true_sc = ax.scatter(
        true_means_2d[:, 0],
        true_means_2d[:, 1],
        marker="X",
        c="magenta",
        s=140,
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
        s=100,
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
    fontsize=8,
    loc="lower center",
    ncol=6,
    bbox_to_anchor=(0.5, 0.0),
    title="Cluster Assignments & Centroids",
)
plt.setp(legend.get_title(), fontsize=10, fontweight="bold")
fig.suptitle("Clustering Comparison on Digits Dataset", fontsize=18, y=0.97)
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
save_path_clusters = os.path.join(results_dir, "digits_clustering_comparison.pdf")
save_path_clusters_png = os.path.join(results_dir, "digits_clustering_comparison.png")
fig.savefig(save_path_clusters, dpi=120)
fig.savefig(save_path_clusters_png, dpi=160)
plt.show()
print("Clustering comparison plot saved to:", save_path_clusters)
print("Clustering comparison PNG saved to:", save_path_clusters_png)

# ---------------------------------------------------------------------
# Privacy-utility curves
# ---------------------------------------------------------------------
dp_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
dp_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
dp_times_mean, dp_times_se = [], []

dpkm_metrics = {m: [] for m in ["ARI", "NMI", "MSE"]}
dpkm_err = {m: [] for m in ["ARI", "NMI", "MSE"]}
dpkm_times_mean, dpkm_times_se = [], []

for eps in epsilon_list:
    ari_list, nmi_list, mse_list, dp_times = [], [], [], []
    for run in range(n_runs):
        rng_run = np.random.default_rng(base_rng_seed + run)
        t0 = time.time()
        modes_run, labels_run_raw = run_dpgrams_c_digits(
            data=X,
            epsilon_modes=eps,
            h=h_base,
            rng=rng_run,
            k_est=merge_n_clusters,
            clip_multiplier=DEFAULT_CLIP_MULTIPLIER,
        )
        dp_times.append(time.time() - t0)
        _, run_ari, run_nmi, run_mse = evaluate_centers_and_labels(modes_run, labels_run_raw)
        ari_list.append(run_ari)
        nmi_list.append(run_nmi)
        mse_list.append(run_mse)
        del modes_run, labels_run_raw
        gc.collect()

    dp_metrics["ARI"].append(float(np.mean(ari_list)))
    dp_metrics["NMI"].append(float(np.mean(nmi_list)))
    dp_metrics["MSE"].append(float(np.mean(mse_list)))
    dp_err["ARI"].append(standard_error(ari_list))
    dp_err["NMI"].append(standard_error(nmi_list))
    dp_err["MSE"].append(standard_error(mse_list))
    dp_times_mean.append(float(np.mean(dp_times)))
    dp_times_se.append(standard_error(dp_times))

    if DPKMeans is not None:
        ari_list, nmi_list, mse_list, dpkm_times = [], [], [], []
        for run in range(n_runs):
            t0 = time.time()
            dp_kmeans_run = fit_dpkmeans(X, merge_n_clusters, eps, base_rng_seed + run)
            dpkm_times.append(time.time() - t0)
            labels_dpkm_raw = (
                dp_kmeans_run.labels_.astype(int)
                if hasattr(dp_kmeans_run, "labels_")
                else dp_kmeans_run.predict(X)
            )
            modes_dpkm_run = dp_kmeans_run.cluster_centers_
            _, run_ari, run_nmi, run_mse = evaluate_centers_and_labels(
                modes_dpkm_run,
                labels_dpkm_raw,
            )
            ari_list.append(run_ari)
            nmi_list.append(run_nmi)
            mse_list.append(run_mse)

        dpkm_metrics["ARI"].append(float(np.mean(ari_list)))
        dpkm_metrics["NMI"].append(float(np.mean(nmi_list)))
        dpkm_metrics["MSE"].append(float(np.mean(mse_list)))
        dpkm_err["ARI"].append(standard_error(ari_list))
        dpkm_err["NMI"].append(standard_error(nmi_list))
        dpkm_err["MSE"].append(standard_error(mse_list))
        dpkm_times_mean.append(float(np.mean(dpkm_times)))
        dpkm_times_se.append(standard_error(dpkm_times))

csv_file = os.path.join(results_dir, "privacy_utility_metrics.csv")
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Epsilon", "Algorithm", "ARI", "NMI", "MSE",
        "SE_ARI", "SE_NMI", "SE_MSE",
        "Mean_Runtime(s)", "SE_Runtime(s)",
        "pca_dim", "pca_whiten", "bandwidth_multiplier", "default_m_fraction",
        "dpgrams_c_clip_multiplier", "dpgrams_c_kappa_init",
        "dpgrams_c_init_epsilon_frac", "dpgrams_c_eta", "dpgrams_c_c_rho",
        "dpgrams_c_dap_score_multiplier", "dpgrams_c_dap_grid_multiplier",
        "dpgrams_c_R", "dpgrams_c_candidate_points",
    ])
    for i, eps in enumerate(epsilon_list):
        writer.writerow([
            eps, "DP-GRAMS-C",
            dp_metrics["ARI"][i], dp_metrics["NMI"][i], dp_metrics["MSE"][i],
            dp_err["ARI"][i], dp_err["NMI"][i], dp_err["MSE"][i],
            dp_times_mean[i], dp_times_se[i],
            PCA_DIM, PCA_WHITEN, DEFAULT_BANDWIDTH_MULTIPLIER, DEFAULT_M_FRACTION,
            DEFAULT_CLIP_MULTIPLIER, DEFAULT_KAPPA_INIT,
            DEFAULT_INIT_EPSILON_FRAC, DEFAULT_ETA, DEFAULT_C_RHO,
            DEFAULT_DAP_SCORE_MULTIPLIER, DEFAULT_DAP_GRID_MULTIPLIER,
            DEFAULT_R, "None",
        ])
        if DPKMeans is not None:
            writer.writerow([
                eps, "DP-KMeans",
                dpkm_metrics["ARI"][i], dpkm_metrics["NMI"][i], dpkm_metrics["MSE"][i],
                dpkm_err["ARI"][i], dpkm_err["NMI"][i], dpkm_err["MSE"][i],
                dpkm_times_mean[i], dpkm_times_se[i],
                PCA_DIM, PCA_WHITEN, DEFAULT_BANDWIDTH_MULTIPLIER, DEFAULT_M_FRACTION,
                "", "", "", "", "", "", "", "", "",
            ])

print("All Digits privacy-utility experiments completed. Results saved in:", results_dir)

for metric in ["ARI", "NMI", "MSE"]:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        epsilon_list,
        dp_metrics[metric],
        yerr=dp_err[metric],
        marker="o",
        linestyle="-",
        linewidth=2,
        markersize=7,
        capsize=3,
        label="DP-GRAMS-C",
    )
    if DPKMeans is not None:
        ax.errorbar(
            epsilon_list,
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
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel(metric)
    ax.set_title(f"Privacy-Utility: {metric} (Digits)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    plt.tight_layout()
    out_path = os.path.join(results_dir, f"digits_privacy_utility_{metric.lower()}.pdf")
    fig.savefig(out_path, dpi=120)
    plt.show()
    print(f"Privacy-utility ({metric}) figure saved to:", out_path)

# ---------------------------------------------------------------------
# Hyperparameter sweeps
# ---------------------------------------------------------------------
def _run_dpgrams_c_single(epsilon_modes, clip_multiplier, m, seed):
    rng = np.random.default_rng(int(seed))
    t0 = time.time()
    modes_run, labels_run_raw = run_dpgrams_c_digits(
        data=X,
        epsilon_modes=epsilon_modes,
        h=h_base,
        rng=rng,
        m=m,
        k_est=merge_n_clusters,
        clip_multiplier=clip_multiplier,
    )
    runtime = time.time() - t0
    if modes_run.size == 0:
        return float("nan"), float("nan"), float("nan"), float(runtime)
    _, ari, nmi, mse = evaluate_centers_and_labels(modes_run, labels_run_raw)
    return float(mse), float(ari), float(nmi), float(runtime)


def sweep_clip_multiplier_digits(clip_values, epsilon, n_reps=20, base_seed=12345):
    rng = np.random.default_rng(base_seed)
    results = []
    for cm in clip_values:
        mses, aris, nmis, times = [], [], [], []
        for _ in range(n_reps):
            seed_run = int(rng.integers(0, 2**31 - 1))
            mse, ari, nmi, rt = _run_dpgrams_c_single(
                epsilon_modes=epsilon,
                clip_multiplier=cm,
                m=None,
                seed=seed_run,
            )
            mses.append(mse)
            aris.append(ari)
            nmis.append(nmi)
            times.append(rt)
            gc.collect()
        results.append({
            "clip_multiplier": float(cm),
            "mean_mse": float(np.nanmean(mses)),
            "se_mse": standard_error(mses),
            "mean_ari": float(np.nanmean(aris)),
            "se_ari": standard_error(aris),
            "mean_nmi": float(np.nanmean(nmis)),
            "se_nmi": standard_error(nmis),
            "mean_time": float(np.nanmean(times)),
            "se_time": standard_error(times),
        })
    results.sort(key=lambda r: r["clip_multiplier"])
    return results


def sweep_minibatch_digits(m_frac_grid, epsilon, clip_multiplier_fixed, n_reps=20, base_seed=54321):
    rng = np.random.default_rng(base_seed)
    results = []
    m_grid = sorted(set(max(1, int(frac * X.shape[0])) for frac in m_frac_grid))
    for m_val in m_grid:
        mses, aris, nmis, times = [], [], [], []
        for _ in range(n_reps):
            seed_run = int(rng.integers(0, 2**31 - 1))
            mse, ari, nmi, rt = _run_dpgrams_c_single(
                epsilon_modes=epsilon,
                clip_multiplier=clip_multiplier_fixed,
                m=m_val,
                seed=seed_run,
            )
            mses.append(mse)
            aris.append(ari)
            nmis.append(nmi)
            times.append(rt)
            gc.collect()
        results.append({
            "m": int(m_val),
            "mean_mse": float(np.nanmean(mses)),
            "se_mse": standard_error(mses),
            "mean_ari": float(np.nanmean(aris)),
            "se_ari": standard_error(aris),
            "mean_nmi": float(np.nanmean(nmis)),
            "se_nmi": standard_error(nmis),
            "mean_time": float(np.nanmean(times)),
            "se_time": standard_error(times),
        })
    results.sort(key=lambda r: r["m"])
    return results


print("\n[hyperparam] Running DP-GRAMS-C hyperparameter sweeps on Digits...")
clip_results = sweep_clip_multiplier_digits(
    clip_values=clip_grid,
    epsilon=epsilon_hparam,
    n_reps=n_reps_hparam,
    base_seed=12345,
)
m_results = sweep_minibatch_digits(
    m_frac_grid=m_frac_grid,
    epsilon=epsilon_hparam,
    clip_multiplier_fixed=DEFAULT_CLIP_MULTIPLIER,
    n_reps=n_reps_hparam,
    base_seed=54321,
)

clip_txt_path = os.path.join(results_dir, "dpgrams_c_vs_clip_multiplier_digits.txt")
with open(clip_txt_path, "w") as f:
    header = (
        f"{'clip_mult':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
        f"{'mean_ari':>10} | {'se_ari':>10} | {'mean_nmi':>10} | "
        f"{'se_nmi':>10} | {'mean_t':>10} | {'se_t':>10}"
    )
    f.write(header + "\n")
    f.write("-" * len(header) + "\n")
    for r in clip_results:
        f.write(
            f"{r['clip_multiplier']:10.3f} | {r['mean_mse']:10.4f} | {r['se_mse']:10.4f} | "
            f"{r['mean_ari']:10.4f} | {r['se_ari']:10.4f} | "
            f"{r['mean_nmi']:10.4f} | {r['se_nmi']:10.4f} | "
            f"{r['mean_time']:10.4f} | {r['se_time']:10.4f}\n"
        )
print(f"[saved] Clip-multiplier sweep results -> {clip_txt_path}")

m_txt_path = os.path.join(results_dir, "dpgrams_c_vs_minibatch_digits.txt")
with open(m_txt_path, "w") as f:
    header = (
        f"{'m':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
        f"{'mean_ari':>10} | {'se_ari':>10} | {'mean_nmi':>10} | "
        f"{'se_nmi':>10} | {'mean_t':>10} | {'se_t':>10}"
    )
    f.write(header + "\n")
    f.write("-" * len(header) + "\n")
    for r in m_results:
        f.write(
            f"{r['m']:10d} | {r['mean_mse']:10.4f} | {r['se_mse']:10.4f} | "
            f"{r['mean_ari']:10.4f} | {r['se_ari']:10.4f} | "
            f"{r['mean_nmi']:10.4f} | {r['se_nmi']:10.4f} | "
            f"{r['mean_time']:10.4f} | {r['se_time']:10.4f}\n"
        )
print(f"[saved] Minibatch sweep results -> {m_txt_path}")


def plot_sweep(x, y, yerr, xlabel, ylabel, title, out_path, log_x=False):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        marker="o",
        linestyle="-",
        linewidth=2,
        markersize=7,
        capsize=3,
    )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.show()
    print(f"[saved] {title} -> {out_path}")


clip_x = [r["clip_multiplier"] for r in clip_results]
plot_sweep(
    clip_x,
    [r["mean_mse"] for r in clip_results],
    [r["se_mse"] for r in clip_results],
    r"Clip Multiplier ($C^*$)",
    "Centroid MSE",
    "DP-GRAMS-C on Digits: MSE vs $C^*$",
    os.path.join(results_dir, "digits_dpgrams_c_mse_vs_clip_multiplier.pdf"),
    log_x=True,
)
plot_sweep(
    clip_x,
    [r["mean_ari"] for r in clip_results],
    [r["se_ari"] for r in clip_results],
    r"Clip Multiplier ($C^*$)",
    "ARI",
    "DP-GRAMS-C on Digits: ARI vs $C^*$",
    os.path.join(results_dir, "digits_dpgrams_c_ari_vs_clip_multiplier.pdf"),
    log_x=True,
)
plot_sweep(
    clip_x,
    [r["mean_nmi"] for r in clip_results],
    [r["se_nmi"] for r in clip_results],
    r"Clip Multiplier ($C^*$)",
    "NMI",
    "DP-GRAMS-C on Digits: NMI vs $C^*$",
    os.path.join(results_dir, "digits_dpgrams_c_nmi_vs_clip_multiplier.pdf"),
    log_x=True,
)

m_x = [r["m"] for r in m_results]
plot_sweep(
    m_x,
    [r["mean_mse"] for r in m_results],
    [r["se_mse"] for r in m_results],
    "Minibatch size m",
    "Centroid MSE",
    "DP-GRAMS-C on Digits: MSE vs m",
    os.path.join(results_dir, "digits_dpgrams_c_mse_vs_minibatch.pdf"),
    log_x=True,
)
plot_sweep(
    m_x,
    [r["mean_ari"] for r in m_results],
    [r["se_ari"] for r in m_results],
    "Minibatch size m",
    "ARI",
    "DP-GRAMS-C on Digits: ARI vs m",
    os.path.join(results_dir, "digits_dpgrams_c_ari_vs_minibatch.pdf"),
    log_x=True,
)
plot_sweep(
    m_x,
    [r["mean_nmi"] for r in m_results],
    [r["se_nmi"] for r in m_results],
    "Minibatch size m",
    "NMI",
    "DP-GRAMS-C on Digits: NMI vs m",
    os.path.join(results_dir, "digits_dpgrams_c_nmi_vs_minibatch.pdf"),
    log_x=True,
)
