# modal_reg_3.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import sys
import csv
import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from synthetic_data_apps.dp_pms import dp_pms
from pms import partial_mean_shift

# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

sns.set_context("talk")
sns.set_style("white")
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
    }
)

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------


def ensure_dir(path: str):
    """
    Create directory path if it does not already exist.
    """
    os.makedirs(path, exist_ok=True)


def save_text(path: str, text: str):
    """
    Save plain text to disk, creating parent directory if needed.
    """
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        f.write(text)


def now_str():
    """
    Human-readable timestamp for logs / CSV rows.
    """
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_std(arr):
    """
    Standard deviation with ddof=1 when possible; otherwise 0.
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def safe_se(arr):
    """
    Standard error using sample SD / sqrt(n), with ddof=1 when possible.
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= 1:
        return 0.0
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr)))


def sort_xy_for_line_plot(x, y):
    """
    Return x and y sorted by x, useful for clean line plotting.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    idx = np.argsort(x)
    return x[idx], y[idx]


# ---------------------------------------------------------------------
# Synthetic data generator: 3-component mixture
# ---------------------------------------------------------------------

sigma_noise = 0.2
true_modes_list = [3.0, 2.0, 1.0]


def true_modal_set(x: float) -> np.ndarray:
    """
    Oracle conditional modal set for the 3-component mixture:
      - x < 0.4         : {3}
      - 0.4 <= x <= 0.5 : {3, 2}
      - 0.5 < x < 0.6   : {2}
      - 0.6 <= x <= 0.7 : {2, 1}
      - x > 0.7         : {1}
    """
    x = float(x)
    if x < 0.4:
        return np.array([3.0], dtype=float)
    elif x <= 0.5:
        return np.array([3.0, 2.0], dtype=float)
    elif x < 0.6:
        return np.array([2.0], dtype=float)
    elif x <= 0.7:
        return np.array([2.0, 1.0], dtype=float)
    else:
        return np.array([1.0], dtype=float)


def truth_based_modal_mse(x_vals, y_vals) -> float:
    """
    Pointwise truth-based modal MSE:
        mean_i min_{m in M(x_i)} (y_i - m)^2
    where M(x_i) is the oracle modal set at x_i.
    """
    x_vals = np.asarray(x_vals, dtype=float).reshape(-1)
    y_vals = np.asarray(y_vals, dtype=float).reshape(-1)

    if len(x_vals) != len(y_vals):
        raise ValueError("x_vals and y_vals must have the same length.")

    errs = np.empty(len(x_vals), dtype=float)
    for i, (x, y) in enumerate(zip(x_vals, y_vals)):
        modes = true_modal_set(float(x))
        errs[i] = np.min((float(y) - modes) ** 2)

    return float(np.mean(errs))


def generate_modal_data(n, sigma=sigma_noise, seed=None):
    """
    3-component mixture with distinct X ranges and modal Y levels:
      - Component 1: X in [0, 0.5],    Y ~ N(3, sigma^2)
      - Component 2: X in [0.4, 0.7],  Y ~ N(2, sigma^2)
      - Component 3: X in [0.6, 1.0],  Y ~ N(1, sigma^2)
    """
    rng = np.random.default_rng(seed)

    n1 = n // 3
    n2 = n // 3
    n3 = n - n1 - n2

    x1 = rng.uniform(0.0, 0.5, n1)
    x2 = rng.uniform(0.4, 0.7, n2)
    x3 = rng.uniform(0.6, 1.0, n3)

    y1 = rng.normal(true_modes_list[0], sigma, n1)
    y2 = rng.normal(true_modes_list[1], sigma, n2)
    y3 = rng.normal(true_modes_list[2], sigma, n3)

    X = np.concatenate([x1, x2, x3])
    Y = np.concatenate([y1, y2, y3])

    return X, Y


def make_modal_data_with_pms(n, sigma, seed):
    """
    Helper used in hyperparameter sweeps:
      1) generate 3-component modal data
      2) compute PMS reference curve
      3) return (X, Y, Y_pms, T_pms)
    """
    X, Y = generate_modal_data(n, sigma=sigma, seed=seed)
    T_pms = int(np.ceil(np.log(max(2, n))))
    Y_pms = partial_mean_shift(
        X,
        Y,
        mesh_points=None,
        bandwidth=None,
        T=T_pms,
    )
    return X, Y, Y_pms, T_pms


# ---------------------------------------------------------------------
# Global experiment settings
# ---------------------------------------------------------------------

results_dir = "results/modal_regression_3"
ensure_dir(results_dir)

n_values = [200, 500, 1000, 2000]
eps_values = [0.1, 0.2, 0.5, 1.0]
n_runs = 20
MAX_WORKERS = min(8, os.cpu_count() or 8)
DELTA_DEFAULT = 1e-5
PUBLIC_X_DOMAIN = (0.0, 1.0)
PUBLIC_Y_DOMAIN = (0.0, 4.0)  # public simulation bounds for the response axis

# Tuned DP-PMS defaults for the corrected DP-PMS implementation.
DP_CLIP_MULTIPLIER = 0.001
DP_INIT_EPSILON_FRAC = 0.90
DP_DAP_GRID_MULTIPLIER = 0.50          
DP_DAP_SCORE_MULTIPLIER = 1.50         
DP_ETA_MULTIPLIER = 1.00
DP_T_MULTIPLIER = 1.00
DP_BANDWIDTH = 0.25
DP_KAPPA_INIT = 5.0                    
DP_PRIVACY_FULL_BATCH = True
DP_BASELINE_SEED = 12345

# Public-X binned private initializer used for this support-limited 3-component design.
# This is DP-safe post/initialization logic: X is public/fixed; only Y is scored privately.
DP_USE_PUBLIC_BIN_INIT = True
DP_X_BINS = 70
DP_BIN_Y_SCORE_RADIUS = 0.50
DP_BIN_Y_GRID_SPACING = 0.25

# DP-output-only local density cleanup for plotting/evaluation. This uses only DP outputs.
DP_POSTPROCESS_OUTPUT = True
DP_POST_X_RADIUS = 0.08
DP_POST_Y_RADIUS = 0.20
DP_POST_MIN_CLUSTER = 3

# Hyperparameter sweep settings
clip_grid = [0.001, 0.002, 0.003, 0.005, 0.01]
m_grid_frac = [0.01, 0.05, 0.1, 0.2, 1.0]
epsilon_hparam = 1.0
n_reps_hparam = 20
sigma_default = sigma_noise

# ---------------------------------------------------------------------
# Per-run CSVs
# ---------------------------------------------------------------------
dp_perrun_csv = os.path.join(results_dir, "dp_per_run_results.csv")
if not os.path.exists(dp_perrun_csv):
    with open(dp_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n_samples",
                "epsilon",
                "run_idx",
                "data_seed",
                "dp_seed",
                "dp_mse",
                "dp_runtime_s",
                "timestamp",
            ]
        )

pms_perrun_csv = os.path.join(results_dir, "pms_per_run_results.csv")
if not os.path.exists(pms_perrun_csv):
    with open(pms_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n_samples",
                "epsilon",
                "run_idx",
                "data_seed",
                "pms_mse",
                "pms_runtime_s",
                "timestamp",
            ]
        )

paired_perrun_csv = os.path.join(results_dir, "paired_pms_dp_per_run_results.csv")
if not os.path.exists(paired_perrun_csv):
    with open(paired_perrun_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n_samples",
                "epsilon",
                "run_idx",
                "data_seed",
                "dp_seed",
                "pms_mse",
                "pms_runtime_s",
                "dp_mse",
                "dp_runtime_s",
                "timestamp",
            ]
        )


# ---------------------------------------------------------------------
# DP-safe initialization / post-processing helpers for support-limited modes
# ---------------------------------------------------------------------


def stable_softmax_from_logits(logits):
    logits = np.asarray(logits, dtype=float)
    if logits.size == 0:
        return np.array([], dtype=float)
    finite = np.isfinite(logits)
    if not np.any(finite):
        return np.ones_like(logits, dtype=float) / float(logits.size)
    out = np.zeros_like(logits, dtype=float)
    lf = logits[finite]
    lf = lf - np.max(lf)
    w = np.exp(lf)
    w_sum = float(np.sum(w))
    if (not np.isfinite(w_sum)) or w_sum <= 0.0:
        out[finite] = 1.0 / float(np.sum(finite))
        return out
    out[finite] = w / w_sum
    return out


def public_x_binned_private_y_init(
    X,
    Y,
    epsilon_init,
    rng,
    *,
    x_domain=PUBLIC_X_DOMAIN,
    y_domain=PUBLIC_Y_DOMAIN,
    n_bins=DP_X_BINS,
    y_score_radius=DP_BIN_Y_SCORE_RADIUS,
    y_grid_spacing=DP_BIN_Y_GRID_SPACING,
):
    """
    Public-X binned conditional-DAP initializer.

    X is treated as public/fixed. The public X-domain is partitioned into
    disjoint bins. In each nonempty bin, one Y anchor is sampled using the
    exponential mechanism over a public Y grid.

    For bin b and candidate z, the conditional utility is

        u_b(z) = #{j: X_j in I_b and |Y_j-z| <= r_y} / N_b,

    where N_b = #{j: X_j in I_b}. Since X is public, N_b is public and
    the sensitivity of u_b is 1/N_b. Therefore the exponential-mechanism
    logits are

        0.5 * epsilon_init * u_b(z) / (1/N_b)
        = 0.5 * epsilon_init * N_b * u_b(z)
        = 0.5 * epsilon_init * local_count_b(z).

    Thus the implementation uses the conditional utility with the correct
    sensitivity scaling; numerically this is equivalent to using the local
    count in the logits, but the utility object is conditional.
    Because bins are public and disjoint, initialization composes in parallel
    across bins.
    """
    X = np.asarray(X, dtype=float).reshape(-1)
    Y = np.asarray(Y, dtype=float).reshape(-1)
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same length.")

    x_lo, x_hi = map(float, x_domain)
    y_lo, y_hi = map(float, y_domain)
    n_bins = int(max(1, n_bins))
    y_score_radius = float(max(1e-12, y_score_radius))
    y_grid_spacing = float(max(1e-12, y_grid_spacing))

    edges = np.linspace(x_lo, x_hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    y_start = np.floor(y_lo / y_grid_spacing) * y_grid_spacing
    y_stop = np.ceil(y_hi / y_grid_spacing) * y_grid_spacing
    y_candidates = np.arange(y_start, y_stop + 1e-12, y_grid_spacing, dtype=float)
    y_candidates = y_candidates[(y_candidates >= y_lo - 1e-12) & (y_candidates <= y_hi + 1e-12)]
    if y_candidates.size == 0:
        raise ValueError("public Y candidate grid is empty.")

    x_mesh = []
    y_init = []

    for b, x_center in enumerate(centers):
        if b == n_bins - 1:
            mask = (X >= edges[b]) & (X <= edges[b + 1])
        else:
            mask = (X >= edges[b]) & (X < edges[b + 1])
        local_y = Y[mask]
        N_b = int(local_y.size)
        if N_b == 0:
            continue

        local_counts = np.array(
            [np.sum(np.abs(local_y - z) <= y_score_radius) for z in y_candidates],
            dtype=float,
        )
        conditional_utility = local_counts / float(N_b)

        # Correct exponential-mechanism scaling for conditional utility:
        # sensitivity = 1/N_b because X and N_b are public.
        logits = 0.5 * float(epsilon_init) * float(N_b) * conditional_utility
        probs = stable_softmax_from_logits(logits)
        chosen = int(rng.choice(len(y_candidates), p=probs))
        x_mesh.append(float(x_center))
        y_init.append(float(y_candidates[chosen]))

    if len(x_mesh) == 0:
        raise RuntimeError("No nonempty public X bins were available for DP initialization.")

    return np.asarray(x_mesh, dtype=float), np.asarray(y_init, dtype=float)

def postprocess_dp_output_local_density(
    x_vals,
    y_vals,
    *,
    x_radius=DP_POST_X_RADIUS,
    y_radius=DP_POST_Y_RADIUS,
    min_cluster=DP_POST_MIN_CLUSTER,
):
    """
    DP-output-only local density cleanup.

    This is post-processing: it uses only the already-DP output points and fixed
    public radius parameters. It does not use raw Y, labels, or true modes.
    """
    x_vals = np.asarray(x_vals, dtype=float).reshape(-1)
    y_vals = np.asarray(y_vals, dtype=float).reshape(-1)
    if len(x_vals) != len(y_vals):
        raise ValueError("x_vals and y_vals must have the same length.")
    if len(x_vals) == 0 or not DP_POSTPROCESS_OUTPUT:
        return x_vals, y_vals

    keep = np.zeros(len(x_vals), dtype=bool)
    for i, (x_i, y_i) in enumerate(zip(x_vals, y_vals)):
        local_count = np.sum(
            (np.abs(x_vals - x_i) <= float(x_radius))
            & (np.abs(y_vals - y_i) <= float(y_radius))
        )
        keep[i] = local_count >= int(min_cluster)

    if not np.any(keep):
        return x_vals, y_vals
    return x_vals[keep], y_vals[keep]


def run_dp_pms_private(
    X,
    Y,
    *,
    epsilon,
    delta,
    T,
    rng,
    m=None,
    clip_multiplier=None,
    verbose=False,
):
    """
    Run DP-PMS for the 3-component experiment.

    The initialization budget is spent by a public-X binned private Y initializer.
    The remaining budget is used by dp_pms for the private PMS ascent via
    mesh_points=(x_mesh, y_init).
    """
    n = len(X)
    if m is None and DP_PRIVACY_FULL_BATCH:
        m = int(n)

    clip_use = DP_CLIP_MULTIPLIER if clip_multiplier is None else float(clip_multiplier)
    epsilon_init = float(DP_INIT_EPSILON_FRAC) * float(epsilon)

    if DP_USE_PUBLIC_BIN_INIT:
        x_init, y_init = public_x_binned_private_y_init(
            X,
            Y,
            epsilon_init=epsilon_init,
            rng=rng,
            x_domain=PUBLIC_X_DOMAIN,
            y_domain=PUBLIC_Y_DOMAIN,
            n_bins=DP_X_BINS,
            y_score_radius=DP_BIN_Y_SCORE_RADIUS,
            y_grid_spacing=DP_BIN_Y_GRID_SPACING,
        )
        mesh_points = (x_init, y_init)
    else:
        mesh_points = None

    x_dp, y_dp = dp_pms(
        X,
        Y,
        mesh_points=mesh_points,
        epsilon=float(epsilon),
        delta=float(delta),
        T=int(T),
        m=m,
        rng=rng,
        verbose=verbose,
        x_domain=PUBLIC_X_DOMAIN,
        y_domain=PUBLIC_Y_DOMAIN,
        clip_multiplier=clip_use,
        init_epsilon_frac=DP_INIT_EPSILON_FRAC,
        dap_grid_multiplier=DP_DAP_GRID_MULTIPLIER,
        dap_score_multiplier=DP_DAP_SCORE_MULTIPLIER,
        eta_multiplier=DP_ETA_MULTIPLIER,
        bandwidth=DP_BANDWIDTH,
        kappa_init=DP_KAPPA_INIT,
        return_x_positions=True,
    )
    return postprocess_dp_output_local_density(x_dp, y_dp)


# ---------------------------------------------------------------------
# Worker helpers
# ---------------------------------------------------------------------


def pms_worker_on_dataset(X, Y, T_iter=None):
    """
    Run non-private PMS once on a provided dataset and return:
        (runtime, Y_pms, X_copy)
    """
    n = len(X)
    T_use = T_iter if T_iter is not None else int(np.ceil(np.log(max(2, n))))

    t0 = time.perf_counter()
    Y_pms = partial_mean_shift(
        X,
        Y,
        mesh_points=None,
        bandwidth=None,
        T=int(T_use),
    )
    runtime = time.perf_counter() - t0
    return float(runtime), Y_pms, X.copy()


def dp_pms_worker_on_dataset(
    X,
    Y,
    epsilon,
    delta,
    seed,
    T_iter=None,
    m=None,
    clip_multiplier=None,
    verbose=False,
):
    """
    Run DP-PMS once on a provided dataset and return:
        (seed, runtime, Y_dp, X_copy)
    """
    rng = np.random.default_rng(int(seed))
    n = len(X)
    T_use = T_iter if T_iter is not None else int(np.ceil(np.log(max(2, n))))

    m_use = int(m) if m is not None else (int(n) if DP_PRIVACY_FULL_BATCH else None)

    t0 = time.perf_counter()
    X_dp, Y_dp = run_dp_pms_private(
        X,
        Y,
        epsilon=float(epsilon),
        delta=float(delta),
        T=int(np.ceil(DP_T_MULTIPLIER * T_use)),
        m=m_use,
        clip_multiplier=clip_multiplier,
        rng=rng,
        verbose=verbose,
    )
    runtime = time.perf_counter() - t0

    return int(seed), float(runtime), Y_dp, X_dp


def paired_pms_dp_worker(
    n,
    sigma,
    epsilon,
    delta,
    data_seed,
    dp_seed,
    T_iter=None,
    dp_m=None,
    dp_clip_multiplier=None,
):
    """
    Paired worker for one privacy-utility run.
    """
    X_run, Y_run = generate_modal_data(
        n=n,
        sigma=sigma,
        seed=int(data_seed),
    )

    T_use = T_iter if T_iter is not None else int(np.ceil(np.log(max(2, n))))

    pms_t0 = time.perf_counter()
    Y_pms = partial_mean_shift(
        X_run,
        Y_run,
        mesh_points=None,
        bandwidth=None,
        T=int(T_use),
    )
    pms_runtime = time.perf_counter() - pms_t0
    pms_mse = truth_based_modal_mse(X_run, Y_pms)

    rng_dp = np.random.default_rng(int(dp_seed))
    m_use = int(dp_m) if dp_m is not None else (int(len(X_run)) if DP_PRIVACY_FULL_BATCH else None)

    dp_t0 = time.perf_counter()
    X_dp, Y_dp = run_dp_pms_private(
        X_run,
        Y_run,
        epsilon=float(epsilon),
        delta=float(delta),
        T=int(np.ceil(DP_T_MULTIPLIER * T_use)),
        m=m_use,
        clip_multiplier=dp_clip_multiplier,
        rng=rng_dp,
        verbose=False,
    )
    dp_runtime = time.perf_counter() - dp_t0
    dp_mse = truth_based_modal_mse(X_dp, Y_dp)

    return {
        "n": int(n),
        "epsilon": float(epsilon),
        "data_seed": int(data_seed),
        "dp_seed": int(dp_seed),
        "T_use": int(T_use),
        "pms_mse": float(pms_mse),
        "pms_runtime": float(pms_runtime),
        "dp_mse": float(dp_mse),
        "dp_runtime": float(dp_runtime),
    }


def _run_dp_pms_mse_single(
    X,
    Y,
    epsilon,
    delta,
    T,
    m,
    clip_multiplier,
    seed,
):
    """
    Single DP-PMS run for hyperparameter sweeps, returning (MSE, runtime).
    """
    rng = np.random.default_rng(int(seed))

    t0 = time.perf_counter()
    X_dp, Y_dp = run_dp_pms_private(
        X,
        Y,
        epsilon=float(epsilon),
        delta=float(delta),
        T=int(T),
        m=int(m),
        clip_multiplier=float(clip_multiplier),
        rng=rng,
        verbose=False,
    )
    runtime = time.perf_counter() - t0

    mse = truth_based_modal_mse(X_dp, Y_dp)
    return float(mse), float(runtime)


# ---------------------------------------------------------------------
# Hyperparameter sweeps
# ---------------------------------------------------------------------


def sweep_clip_multiplier_modal(
    n_list,
    clip_values,
    epsilon,
    delta,
    sigma=sigma_default,
    n_reps=20,
    base_seed=12345,
):
    """
    Sweep over clip_multiplier (C^*) for DP-PMS in the 3-component
    modal regression setting, across n in n_list.
    """
    rng = np.random.default_rng(base_seed)
    clip_results_by_n = {}

    for idx, n in enumerate(n_list):
        seed_n = int(rng.integers(0, 2**31 - 1))
        X, Y, _, T_pms = make_modal_data_with_pms(
            n=n,
            sigma=sigma,
            seed=seed_n,
        )
        T_use = int(np.ceil(np.log(max(2, n))))
        m_default = max(1, int(n / max(np.log(max(2, n)), 1.0)))

        print(
            f"[hyperparam][clip-3] n={n}, T={T_use}, m_default={m_default}, "
            f"seed_data={seed_n}"
        )

        results_n = []
        for cm in clip_values:
            mses, times = [], []

            for rep in range(n_reps):
                seed_run = int(rng.integers(0, 2**31 - 1))
                mse, rt = _run_dp_pms_mse_single(
                    X=X,
                    Y=Y,
                    epsilon=epsilon,
                    delta=delta,
                    T=T_use,
                    m=m_default,
                    clip_multiplier=cm,
                    seed=seed_run,
                )
                mses.append(mse)
                times.append(rt)

            mses = np.asarray(mses, dtype=float)
            times = np.asarray(times, dtype=float)

            results_n.append(
                {
                    "clip_multiplier": float(cm),
                    "mean_mse": float(np.nanmean(mses)),
                    "se_mse": safe_se(mses),
                    "min_mse": float(np.nanmin(mses)),
                    "max_mse": float(np.nanmax(mses)),
                    "mean_time": float(np.nanmean(times)),
                    "se_time": safe_se(times),
                }
            )

        results_n.sort(key=lambda r: r["clip_multiplier"])
        clip_results_by_n[n] = results_n

    return clip_results_by_n


def sweep_minibatch_size_modal(
    n_list,
    m_frac_grid,
    epsilon,
    delta,
    sigma=sigma_default,
    n_reps=20,
    base_seed=54321,
):
    """
    Sweep over minibatch size m for DP-PMS in the 3-component
    modal regression setting, across n in n_list.
    """
    rng = np.random.default_rng(base_seed)
    m_results_by_n = {}

    for idx, n in enumerate(n_list):
        seed_n = int(rng.integers(0, 2**31 - 1))
        X, Y, _, T_pms = make_modal_data_with_pms(
            n=n,
            sigma=sigma,
            seed=seed_n,
        )
        T_use = int(np.ceil(np.log(max(2, n))))
        m_grid = sorted(set(max(1, int(frac * n)) for frac in m_frac_grid))

        print(
            f"[hyperparam][minibatch-3] n={n}, T={T_use}, "
            f"m_grid={m_grid}, seed_data={seed_n}"
        )

        results_n = []
        for m_val in m_grid:
            mses, times = [], []

            for rep in range(n_reps):
                seed_run = int(rng.integers(0, 2**31 - 1))
                mse, rt = _run_dp_pms_mse_single(
                    X=X,
                    Y=Y,
                    epsilon=epsilon,
                    delta=delta,
                    T=T_use,
                    m=m_val,
                    clip_multiplier=DP_CLIP_MULTIPLIER,
                    seed=seed_run,
                )
                mses.append(mse)
                times.append(rt)

            mses = np.asarray(mses, dtype=float)
            times = np.asarray(times, dtype=float)

            results_n.append(
                {
                    "m": int(m_val),
                    "mean_mse": float(np.nanmean(mses)),
                    "se_mse": safe_se(mses),
                    "min_mse": float(np.nanmin(mses)),
                    "max_mse": float(np.nanmax(mses)),
                    "mean_time": float(np.nanmean(times)),
                    "se_time": safe_se(times),
                }
            )

        results_n.sort(key=lambda r: r["m"])
        m_results_by_n[n] = results_n

    return m_results_by_n


# ---------------------------------------------------------------------
# Save hyperparameter results
# ---------------------------------------------------------------------


def save_clip_multiplier_results_txt(results_by_n, path):
    ensure_dir(os.path.dirname(path))
    lines = []
    for n in sorted(results_by_n.keys()):
        lines.append(f"=== n = {n} ===")
        header = (
            f"{'clip_mult':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
            f"{'min_mse':>10} | {'max_mse':>10} | {'mean_t':>10} | {'se_t':>10}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for r in results_by_n[n]:
            line = (
                f"{r['clip_multiplier']:10.3f} | "
                f"{r['mean_mse']:10.4f} | "
                f"{r['se_mse']:10.4f} | "
                f"{r['min_mse']:10.4f} | "
                f"{r['max_mse']:10.4f} | "
                f"{r['mean_time']:10.4f} | "
                f"{r['se_time']:10.4f}"
            )
            lines.append(line)
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[saved] Clip-multiplier sweep results -> {path}")


def save_minibatch_results_txt(results_by_n, path):
    ensure_dir(os.path.dirname(path))
    lines = []
    for n in sorted(results_by_n.keys()):
        lines.append(f"=== n = {n} ===")
        header = (
            f"{'m':>10} | {'mean_mse':>10} | {'se_mse':>10} | "
            f"{'min_mse':>10} | {'max_mse':>10} | {'mean_t':>10} | {'se_t':>10}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for r in results_by_n[n]:
            line = (
                f"{r['m']:10d} | "
                f"{r['mean_mse']:10.4f} | "
                f"{r['se_mse']:10.4f} | "
                f"{r['min_mse']:10.4f} | "
                f"{r['max_mse']:10.4f} | "
                f"{r['mean_time']:10.4f} | "
                f"{r['se_time']:10.4f}"
            )
            lines.append(line)
        lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"[saved] Minibatch sweep results -> {path}")


# ---------------------------------------------------------------------
# Plot hyperparameter results
# ---------------------------------------------------------------------


def plot_clip_multiplier_results_multi_n_modal(clip_results_by_n, n_list, out_path):
    """
    Plot MSE vs clip multiplier across n.
    """
    ensure_dir(os.path.dirname(out_path))
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("Set2", len(n_list))

    for idx, n in enumerate(n_list):
        results = clip_results_by_n.get(n, [])
        xs = [r["clip_multiplier"] for r in results]
        ys = [r["mean_mse"] for r in results]
        yerr = [r["se_mse"] for r in results]

        if not xs:
            continue

        plt.errorbar(
            xs,
            ys,
            yerr=yerr,
            marker="o",
            linestyle="-",
            label=f"n={n}",
            color=palette[idx],
            capsize=3,
        )

    plt.xlabel("Clip Multiplier ($C^*$ scaling)")
    plt.xscale("log")
    plt.yscale("log")
    plt.ylabel("MSE")
    plt.title("MSE vs $C^*$ across n for 3-Component Modal Regression")
    plt.grid(True, alpha=0.4)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"[saved] Multi-n clip-multiplier MSE plot -> {out_path}")
    plt.show()
    plt.close()


def plot_minibatch_results_grid_modal(
    m_results_by_n,
    n_list,
    out_path,
):
    """
    2x2 grid: MSE vs minibatch size m for different n
    in 3-component modal regression.
    """
    ensure_dir(os.path.dirname(out_path))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    axes = axes.flatten()
    palette = sns.color_palette("Set2", len(n_list))

    for idx, n in enumerate(n_list):
        if idx >= len(axes):
            break

        ax = axes[idx]
        results = m_results_by_n.get(n, [])
        m_vals = [r["m"] for r in results]
        mean_mses = [r["mean_mse"] for r in results]
        se_mses = [r["se_mse"] for r in results]

        if not m_vals:
            ax.set_visible(False)
            continue

        ax.errorbar(
            m_vals,
            mean_mses,
            yerr=se_mses,
            marker="o",
            linestyle="-",
            color=palette[idx],
            capsize=3,
        )
        ax.set_title(f"n = {n}")
        ax.grid(True, alpha=0.4)
        ax.set_xscale("log")
        ax.set_yscale("log")

    axes[0].set_ylabel("MSE")
    axes[2].set_ylabel("MSE")
    axes[2].set_xlabel("Minibatch size m")
    axes[3].set_xlabel("Minibatch size m")

    fig.suptitle(
        "MSE vs m across n for 3-Component DP Modal Regression",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=120)
    print(f"[saved] Minibatch-size MSE grid plot -> {out_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------
# Baseline plots
# ---------------------------------------------------------------------


def make_baseline_visualizations():
    """
    Create the two baseline 3-component figures:
      1) PMS vs LOWESS
      2) DP-PMS example at epsilon=1, full batch
    """
    Xb, Yb = generate_modal_data(500, sigma_noise, seed=42)

    T_base = int(np.ceil(np.log(500)))

    Y_pms_truth = partial_mean_shift(
        Xb,
        Yb,
        mesh_points=None,
        bandwidth=None,
        T=T_base,
    )

    X_dp_baseline, Y_dp_baseline = run_dp_pms_private(
        Xb,
        Yb,
        epsilon=1.0,
        delta=DELTA_DEFAULT,
        T=int(np.ceil(DP_T_MULTIPLIER * T_base)),
        m=len(Xb),
        rng=np.random.default_rng(DP_BASELINE_SEED),
        verbose=False,
    )

    Y_lowess = lowess(Yb, Xb, frac=0.2, return_sorted=False)

    X_lowess, Y_lowess_sorted = sort_xy_for_line_plot(Xb, Y_lowess)
    X_pms, Y_pms_sorted = sort_xy_for_line_plot(Xb, Y_pms_truth)
    X_dp, Y_dp_sorted = sort_xy_for_line_plot(X_dp_baseline, Y_dp_baseline)

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.scatter(Xb, Yb, color="skyblue", alpha=0.5, s=15, label="Data")
    ax1.scatter(X_pms, Y_pms_sorted, color="#1f77b4", s=25, marker="D", label="PMS")
    ax1.plot(
        X_lowess,
        Y_lowess_sorted,
        color="orange",
        linewidth=2,
        label="LOWESS",
    )
    ax1.set_title("Modal Regression for 3-Component Mixture")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_xlim(0, 1)
    if PUBLIC_Y_DOMAIN is not None:
        ax1.set_ylim(*PUBLIC_Y_DOMAIN)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()
    plt.tight_layout()

    outpath1 = os.path.join(results_dir, "pms_vs_lowess_modal_regression.pdf")
    fig1.savefig(outpath1, dpi=120)
    fig1.savefig(outpath1.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig1)
    print(f"[saved] PMS vs LOWESS -> {outpath1}")

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(Xb, Yb, color="skyblue", alpha=0.5, s=15, label="Data")
    ax2.scatter(
        X_dp,
        Y_dp_sorted,
        color="#d95f02",
        s=35,
        marker="X",
        label="DP-PMS ($\\epsilon$=1)",
    )
    ax2.set_title("Differentially Private Modal Regression for 3-Component Mixture")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_xlim(0, 1)
    if PUBLIC_Y_DOMAIN is not None:
        ax2.set_ylim(*PUBLIC_Y_DOMAIN)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()
    plt.tight_layout()

    outpath2 = os.path.join(results_dir, "dp_pms_modal_regression_eps1_full_batch.pdf")
    fig2.savefig(outpath2, dpi=120)
    fig2.savefig(outpath2.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig2)
    print(f"[saved] DP-PMS baseline -> {outpath2}")


# ---------------------------------------------------------------------
# Privacy-utility experiment (paired PMS / DP-PMS runs)
# ---------------------------------------------------------------------


def run_privacy_utility_experiments():
    """
    Run the main privacy-utility experiments for the 3-component design.
    """
    print("\n[PU] Starting privacy-utility experiments (3-component mixture)...")

    results = []
    stats_summary = (
        "=== Privacy-Utility Experiments "
        "(DP-PMS vs PMS, 3-Component Mixture) ===\n"
    )

    for n in n_values:
        print(f"\n[PU] --- n = {n} ---")

        for eps in eps_values:
            print(f"[PU] n={n}, eps={eps}: launching {n_runs} paired PMS/DP-PMS runs...")

            data_seeds = [50_000_000 + 100_000 * n + 1_000 * int(10 * eps) + run for run in range(n_runs)]
            dp_seeds = [70_000_000 + 100_000 * n + 1_000 * int(10 * eps) + run for run in range(n_runs)]

            pms_mses = []
            pms_times = []
            dp_mses = []
            dp_times = []

            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {
                    executor.submit(
                        paired_pms_dp_worker,
                        n,
                        sigma_default,
                        float(eps),
                        DELTA_DEFAULT,
                        int(data_seeds[run]),
                        int(dp_seeds[run]),
                    ): run
                    for run in range(n_runs)
                }

                for fut in as_completed(futures):
                    run_idx = futures[fut]
                    try:
                        out = fut.result()
                    except Exception as e:
                        print(f"[PU][warn][3] n={n}, eps={eps}, run={run_idx}: worker failed: {e}")
                        continue

                    pms_mses.append(out["pms_mse"])
                    pms_times.append(out["pms_runtime"])
                    dp_mses.append(out["dp_mse"])
                    dp_times.append(out["dp_runtime"])

                    with open(pms_perrun_csv, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                n,
                                eps,
                                run_idx,
                                out["data_seed"],
                                out["pms_mse"],
                                out["pms_runtime"],
                                now_str(),
                            ]
                        )

                    with open(dp_perrun_csv, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                n,
                                eps,
                                run_idx,
                                out["data_seed"],
                                out["dp_seed"],
                                out["dp_mse"],
                                out["dp_runtime"],
                                now_str(),
                            ]
                        )

                    with open(paired_perrun_csv, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                n,
                                eps,
                                run_idx,
                                out["data_seed"],
                                out["dp_seed"],
                                out["pms_mse"],
                                out["pms_runtime"],
                                out["dp_mse"],
                                out["dp_runtime"],
                                now_str(),
                            ]
                        )

            if len(dp_mses) == 0:
                print(f"[PU][warn][3] n={n}, eps={eps}: no successful runs.")
                continue

            pms_mse_mean = float(np.mean(pms_mses))
            pms_mse_se = safe_se(pms_mses)
            pms_time_mean = float(np.mean(pms_times))
            pms_time_std = safe_se(pms_times)

            dp_mean = float(np.mean(dp_mses))
            dp_se = safe_se(dp_mses)
            dp_time_mean = float(np.mean(dp_times))
            dp_time_std = safe_se(dp_times)

            results.append(
                [
                    n,
                    eps,
                    dp_mean,
                    dp_se,
                    pms_mse_mean,
                    pms_mse_se,
                    pms_time_mean,
                    pms_time_std,
                    dp_time_mean,
                    dp_time_std,
                ]
            )

            msg = (
                f"[PU][3] n={n}, eps={eps}: "
                f"DP-MSE={dp_mean:.4f}+-{dp_se:.4f}, "
                f"PMS-MSE={pms_mse_mean:.4f}+-{pms_mse_se:.4f}, "
                f"PMS-time={pms_time_mean:.4f}+-{pms_time_std:.4f}s, "
                f"DP-time={dp_time_mean:.4f}+-{dp_time_std:.4f}s"
            )
            print(msg)
            stats_summary += msg + "\n"

    return results, stats_summary


def save_privacy_utility_outputs(results, stats_summary):
    csv_path = os.path.join(results_dir, "privacy_utility_results_modal_regression.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "n_samples",
                "epsilon",
                "DP_mse_mean",
                "DP_mse_se",
                "PMS_mse_mean",
                "PMS_mse_se",
                "PMS_runtime_mean",
                "PMS_runtime_se",
                "DP_runtime_mean",
                "DP_runtime_se",
            ]
        )
        writer.writerows(results)

    save_text(os.path.join(results_dir, "stats_summary_modal_regression.txt"), stats_summary)

    print(f"\n[saved] Summary CSV -> {csv_path}")
    print("[saved] Stats summary -> stats_summary_modal_regression.txt")


def plot_privacy_utility(results):
    if len(results) == 0:
        return

    print("[PU] Generating privacy-utility plot (3-component mixture)...")
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("Set2", len(n_values))

    for i, n in enumerate(n_values):
        eps_subset = [r[1] for r in results if r[0] == n]
        mse_subset = [r[2] for r in results if r[0] == n]
        mse_errs = [r[3] for r in results if r[0] == n]
        pms_mse_val = next((r[4] for r in results if r[0] == n), np.nan)

        if len(eps_subset) == 0:
            continue

        ax.errorbar(
            eps_subset,
            mse_subset,
            yerr=mse_errs,
            marker="o",
            linestyle="-",
            linewidth=2,
            markersize=7,
            capsize=3,
            label=f"DP-PMS n={n}",
            color=palette[i],
        )

        if not np.isnan(pms_mse_val):
            ax.hlines(
                pms_mse_val,
                min(eps_subset),
                max(eps_subset),
                colors=palette[i],
                linestyles="dashed",
                linewidth=1.5,
                label=f"PMS n={n}",
            )

    ax.set_xlabel("Privacy budget $\\epsilon$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("MSE")
    ax.set_title("Privacy-Utility Tradeoff for 3-Component DP Modal Regression")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=1, loc="upper right")
    plt.tight_layout()

    pu_path = os.path.join(results_dir, "privacy_utility_pretty_modal_regression.pdf")
    fig.savefig(pu_path, dpi=120)
    fig.savefig(pu_path.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"[saved] Privacy-utility plot -> {pu_path}")


def run_hyperparameter_sweeps():
    print("\n[hyperparam] Starting DP-PMS hyperparameter sweeps for 3-component mixture (C^*, m)...")

    clip_results_by_n = sweep_clip_multiplier_modal(
        n_list=n_values,
        clip_values=clip_grid,
        epsilon=epsilon_hparam,
        delta=DELTA_DEFAULT,
        sigma=sigma_default,
        n_reps=n_reps_hparam,
        base_seed=12345,
    )
    clip_txt_path = os.path.join(results_dir, "mse_vs_clip_multiplier_multi_n_modal.txt")
    save_clip_multiplier_results_txt(clip_results_by_n, clip_txt_path)

    clip_plot_path = os.path.join(results_dir, "mse_vs_clip_multiplier_multi_n_modal.pdf")
    plot_clip_multiplier_results_multi_n_modal(
        clip_results_by_n,
        n_values,
        clip_plot_path,
    )

    m_results_by_n = sweep_minibatch_size_modal(
        n_list=n_values,
        m_frac_grid=m_grid_frac,
        epsilon=epsilon_hparam,
        delta=DELTA_DEFAULT,
        sigma=sigma_default,
        n_reps=n_reps_hparam,
        base_seed=54321,
    )
    m_txt_path = os.path.join(results_dir, "mse_vs_minibatch_grid_modal.txt")
    save_minibatch_results_txt(m_results_by_n, m_txt_path)

    m_plot_path = os.path.join(results_dir, "mse_vs_minibatch_grid_modal.pdf")
    plot_minibatch_results_grid_modal(
        m_results_by_n,
        n_values,
        m_plot_path,
    )

    print("\n[done] 3-component modal regression DP-PMS experiments complete.")


def main():
    make_baseline_visualizations()
    results, stats_summary = run_privacy_utility_experiments()
    save_privacy_utility_outputs(results, stats_summary)
    plot_privacy_utility(results)
    run_hyperparameter_sweeps()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()