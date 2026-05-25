# dp_pms.py

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Union

import numpy as np
from scipy.spatial.distance import cdist
from numpy.linalg import cholesky, eigh

from main_scripts.bandwidth import silverman_bandwidth


@dataclass(frozen=True)
class DPPMSInitInfo:
    """Initialization diagnostics for DP-PMS."""
    u_grid: np.ndarray              # shape (k, n_candidates_y)
    probs: np.ndarray               # shape (k, n_candidates_y)
    anchor_idx: np.ndarray          # shape (k,)
    anchors_y: np.ndarray           # shape (k,)
    candidates_y: np.ndarray        # shape (n_candidates_y,)
    x_mesh: np.ndarray              # shape (k,)
    k: int
    epsilon_init: float
    eps_draw: float
    h_used: float
    h_dap_used: float
    h_score_used: float
    R_y_used: float
    suppression_radius_used: float
    candidate_source: str


def gaussian_kernel_1d(u: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (u ** 2))


def _stable_softmax_from_logits(logits: np.ndarray) -> np.ndarray:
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


def _finite_1d(name: str, arr) -> np.ndarray:
    arr = np.asarray(arr, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def _robust_r90_1d(values: np.ndarray, floor: float) -> float:
    values = _finite_1d("values", values)
    r90 = float(np.quantile(np.abs(values), 0.90))
    if not np.isfinite(r90):
        raise ValueError("Could not compute robust R90 radius.")
    return float(max(r90, float(floor), 1e-12))


def _build_public_y_grid(
    Y: np.ndarray,
    h_dap_used: float,
    *,
    y_domain=None,
    candidate_points=None,
) -> Tuple[np.ndarray, float, str]:
    """Build/resolve a 1D public response candidate grid."""
    h_dap_used = float(max(1e-12, h_dap_used))

    if candidate_points is not None:
        cand = np.asarray(candidate_points, dtype=float)
        if cand.ndim == 2 and 1 in cand.shape:
            cand = cand.reshape(-1)
        elif cand.ndim == 1:
            cand = cand.reshape(-1)
        else:
            raise ValueError(
                "candidate_points for DP-PMS must be 1D response candidates "
                "with shape (N,) or (N,1)."
            )
        cand = _finite_1d("candidate_points", cand)
        cand = np.unique(cand)
        if cand.size == 0:
            raise ValueError("candidate_points must contain at least one point.")
        R_used = float(max(np.max(np.abs(cand)), h_dap_used))
        return cand.astype(float, copy=False), R_used, "external_y_candidates"

    Y = _finite_1d("Y", Y)
    if y_domain is not None:
        lo = float(y_domain[0])
        hi = float(y_domain[1])
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError("y_domain must be finite and satisfy lo < hi.")
        lo_idx = int(np.floor(lo / h_dap_used))
        hi_idx = int(np.ceil(hi / h_dap_used))
        grid = h_dap_used * np.arange(lo_idx, hi_idx + 1, dtype=float)
        grid = grid[(grid >= lo - 1e-12) & (grid <= hi + 1e-12)]
        R_used = float(max(abs(lo), abs(hi), h_dap_used))
        return grid.astype(float, copy=False), R_used, "public_y_domain_grid"

    R_used = _robust_r90_1d(Y, floor=h_dap_used)
    lo_idx = int(np.floor(-R_used / h_dap_used))
    hi_idx = int(np.ceil(R_used / h_dap_used))
    grid = h_dap_used * np.arange(lo_idx, hi_idx + 1, dtype=float)
    return grid.astype(float, copy=False), R_used, "robust_R90_y_grid"


def _default_y_suppression_radius(n: int, h_dap_used: float, c_rho: float = 1.0) -> float:
    # 1D response suppression. Keep it at least one grid scale.
    log_term = np.log(max(3, int(n)))
    rho = float(c_rho) * (log_term ** -1.0)
    return float(max(h_dap_used, rho * h_dap_used))


def _conditional_dap_utility_matrix(
    X: np.ndarray,
    Y: np.ndarray,
    x_mesh: np.ndarray,
    y_candidates: np.ndarray,
    h_score_used: float,
    max_pairs_per_chunk: int = 4_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conditional local-mass utility for each fixed public x query and y candidate.

    For each query x_i and candidate z,

        N_i      = #{j: |X_j - x_i| <= h_score}
        count_i(z) = #{j: |X_j - x_i| <= h_score, |Y_j - z| <= h_score}
        u_i(z)  = count_i(z) / max(N_i, 1)

    Since X is treated as public/fixed, N_i is public for each query.  The
    sensitivity of u_i(z) with respect to one private Y value is 1 / max(N_i, 1).

    Implemented using sorted 1D range queries rather than a k x c x n tensor.

    Returns
    -------
    u_grid : np.ndarray, shape (k, n_candidates_y)
        Conditional utilities u_i(z).
    x_counts : np.ndarray, shape (k,)
        Public local X-neighborhood sizes N_i.
    """
    del max_pairs_per_chunk
    X = _finite_1d("X", X)
    Y = _finite_1d("Y", Y)
    x_mesh = _finite_1d("x_mesh", x_mesh)
    y_candidates = _finite_1d("y_candidates", y_candidates)
    if X.size != Y.size:
        raise ValueError("X and Y must have the same length.")
    h_score_used = float(max(1e-12, h_score_used))

    order = np.argsort(X)
    Xs = X[order]
    Ys = Y[order]
    yc_lo = y_candidates - h_score_used
    yc_hi = y_candidates + h_score_used

    u_grid = np.zeros((x_mesh.size, y_candidates.size), dtype=float)
    x_counts = np.zeros(x_mesh.size, dtype=float)

    for i, xi in enumerate(x_mesh):
        lo = int(np.searchsorted(Xs, xi - h_score_used, side="left"))
        hi = int(np.searchsorted(Xs, xi + h_score_used, side="right"))
        local_count = hi - lo
        x_counts[i] = float(max(local_count, 0))
        if local_count <= 0:
            continue

        local_y = np.sort(Ys[lo:hi])
        left = np.searchsorted(local_y, yc_lo, side="left")
        right = np.searchsorted(local_y, yc_hi, side="right")
        counts = (right - left).astype(float)
        u_grid[i] = counts / float(local_count)

    return u_grid, x_counts


def _initialize_y_by_conditional_dap(
    X: np.ndarray,
    Y: np.ndarray,
    x_mesh: np.ndarray,
    y_candidates: np.ndarray,
    h_score_used: float,
    epsilon_init: float,
    rng: np.random.Generator,
    *,
    suppression_radius: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    X = _finite_1d("X", X)
    Y = _finite_1d("Y", Y)
    x_mesh = _finite_1d("x_mesh", x_mesh)
    y_candidates = _finite_1d("y_candidates", y_candidates)
    n = int(X.size)
    k = int(x_mesh.size)
    c = int(y_candidates.size)
    if k <= 0:
        raise ValueError("x_mesh must be non-empty.")
    if c <= 0:
        raise ValueError("y_candidates must be non-empty.")

    if suppression_radius is None:
        suppression_radius = 0.0
    suppression_radius = float(max(0.0, suppression_radius))

    u_grid, x_counts = _conditional_dap_utility_matrix(
        X=X,
        Y=Y,
        x_mesh=x_mesh,
        y_candidates=y_candidates,
        h_score_used=h_score_used,
    )

    eps_draw = float(epsilon_init) / float(k)
    anchor_idx = np.empty(k, dtype=int)
    anchors_y = np.empty(k, dtype=float)
    probs = np.zeros((k, c), dtype=float)

    # Each fixed public x_i draws one private y anchor.  Because the utility is
    # conditional on the public X-neighborhood, its per-query sensitivity is
    # 1 / max(N_i, 1).  Thus the exponential mechanism logits are
    #     0.5 * eps_draw * u_i(z) / (1/N_i)
    # =   0.5 * eps_draw * N_i * u_i(z)
    # which is also 0.5 * eps_draw * local_count_i(z).
    for i in range(k):
        active = np.ones(c, dtype=bool)
        local_n = max(float(x_counts[i]), 1.0)
        logits = 0.5 * eps_draw * local_n * u_grid[i]
        p = _stable_softmax_from_logits(logits[active])
        active_idx = np.flatnonzero(active)
        full_p = np.zeros(c, dtype=float)
        full_p[active_idx] = p
        probs[i] = full_p
        chosen = int(rng.choice(active_idx, p=p))
        anchor_idx[i] = chosen
        anchors_y[i] = y_candidates[chosen]

    return u_grid, probs, anchor_idx, anchors_y, eps_draw, suppression_radius


def _matern_half_kernel_matrix(A: np.ndarray, B: Optional[np.ndarray] = None, hloc: float = 1.0) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    if B is None:
        B = A
    else:
        B = np.asarray(B, dtype=float)
        if B.ndim == 1:
            B = B.reshape(-1, 1)
    D = cdist(A, B, metric="euclidean")
    return np.exp(-D / float(max(1e-12, hloc)))


def _factor_psd_matrix(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    try:
        return cholesky(K)
    except Exception:
        vals, vecs = eigh(K)
        vals = np.maximum(vals, 0.0)
        return (vecs * np.sqrt(vals)).astype(float)


def _resolve_initial_state(
    X: np.ndarray,
    Y: np.ndarray,
    mesh_points,
    epsilon_init: float,
    rng: np.random.Generator,
    *,
    h_used: float,
    h_dap_used: float,
    h_score_used: float,
    x_domain,
    y_domain,
    candidate_points,
    suppression_radius,
    kappa_init: float,
) -> Tuple[np.ndarray, np.ndarray, DPPMSInitInfo | dict]:
    X = _finite_1d("X", X)
    Y = _finite_1d("Y", Y)
    n = int(X.size)

    if mesh_points is None:
        # Sparse public-X initialization: choose k = ceil(kappa_init * log n)
        # fixed x locations from the public design without replacement.  Only the
        # corresponding y anchors are initialized privately.
        k_init = min(n, max(1, int(np.ceil(float(kappa_init) * np.log(max(3, n))))))
        mesh_idx = rng.choice(n, size=k_init, replace=False)
        mesh_idx = mesh_idx[np.argsort(X[mesh_idx])]
        x_mesh = X[mesh_idx].copy()
        y_candidates, R_y_used, source = _build_public_y_grid(
            Y,
            h_dap_used,
            y_domain=y_domain,
            candidate_points=candidate_points,
        )
        if suppression_radius is None:
            suppression_radius = 0.0
        u_grid, probs, anchor_idx, anchors_y, eps_draw, sr = _initialize_y_by_conditional_dap(
            X=X,
            Y=Y,
            x_mesh=x_mesh,
            y_candidates=y_candidates,
            h_score_used=h_score_used,
            epsilon_init=epsilon_init,
            rng=rng,
            suppression_radius=suppression_radius,
        )
        info = DPPMSInitInfo(
            u_grid=u_grid,
            probs=probs,
            anchor_idx=anchor_idx,
            anchors_y=anchors_y,
            candidates_y=y_candidates,
            x_mesh=x_mesh.copy(),
            k=int(x_mesh.size),
            epsilon_init=float(epsilon_init),
            eps_draw=float(eps_draw),
            h_used=float(h_used),
            h_dap_used=float(h_dap_used),
            h_score_used=float(h_score_used),
            R_y_used=float(R_y_used),
            suppression_radius_used=float(sr),
            candidate_source=source,
        )
        return x_mesh, anchors_y.copy(), info

    empty_info = {}
    if isinstance(mesh_points, (tuple, list)) and len(mesh_points) == 2:
        x_mesh = _finite_1d("x_mesh", mesh_points[0])
        y_mesh = _finite_1d("y_mesh", mesh_points[1])
        if x_mesh.size != y_mesh.size:
            raise ValueError("x_mesh and y_mesh must have the same length.")
        return x_mesh, y_mesh, empty_info

    # Compatibility with non-private PMS: a 1D mesh initializes y at fixed sample X.
    y_mesh = _finite_1d("mesh_points", mesh_points)
    if y_mesh.size != n:
        raise ValueError("If mesh_points is 1D, it must have length n.")
    return X.copy(), y_mesh, empty_info


def dp_pms(
    X,
    Y,
    mesh_points=None,
    epsilon: float = 1.0,
    delta: float = 1e-5,
    T: int | None = None,
    m: int | None = None,
    clip_multiplier: float = 0.01,
    rng=None,
    bandwidth=None,
    verbose: bool = False,
    init_epsilon_frac: float = 0.1,
    x_domain=None,
    y_domain=None,
    return_x_positions: bool = False,
    h_dap: float | None = None,
    beta_dap: float = 3.0,
    dap_grid_multiplier: float = 0.35,
    dap_score_multiplier: float = 2.0,
    kappa_init: float = 1.0,  # retained for API compatibility; not used for default PMS state
    suppression_radius: float | None = None,
    candidate_points=None,
    eta: float | None = None,
    eta_multiplier: float = 1.0,
    noise_matern_h: float | None = None,
    return_init_info: bool = False,
    max_noise_corr_size: int = 250,  # retained for API compatibility; ignored
):
    """
    Differentially private partial mean shift for 1D modal regression.

    Sparse public-X PMS geometry: a public subset of X locations is selected
    without replacement using k = ceil(kappa_init * log n).  Only Y positions
    are initialized privately and moved by the partial mean-shift ascent.
    """
    del x_domain, beta_dap, max_noise_corr_size  # kept for caller compatibility

    if rng is None:
        rng = np.random.default_rng()

    X = _finite_1d("X", X)
    Y = _finite_1d("Y", Y)
    n = int(X.size)
    if Y.size != n:
        raise ValueError("X and Y must have the same length.")
    if n < 2:
        raise ValueError("X and Y must contain at least 2 samples.")
    if not (epsilon > 0):
        raise ValueError("epsilon must be > 0.")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0,1).")
    if not (0 < init_epsilon_frac < 1):
        raise ValueError("init_epsilon_frac must be in (0,1).")
    if not (np.isfinite(dap_grid_multiplier) and dap_grid_multiplier > 0.0):
        raise ValueError("dap_grid_multiplier must be finite and > 0.")
    if not (np.isfinite(dap_score_multiplier) and dap_score_multiplier > 0.0):
        raise ValueError("dap_score_multiplier must be finite and > 0.")
    if not (np.isfinite(kappa_init) and kappa_init > 0.0):
        raise ValueError("kappa_init must be finite and > 0.")
    if not np.isfinite(eta_multiplier):
        raise ValueError("eta_multiplier must be finite.")

    if bandwidth is None:
        bandwidth = float(silverman_bandwidth(Y.reshape(-1, 1)))
    h = max(1e-6, float(bandwidth))
    h2 = h * h

    if T is None:
        T = int(np.ceil(np.log(max(n, 2))))
    T = max(1, int(T))

    if m is None:
        m = int(n / max(np.log(max(n, 3)), 1.0))
    m = max(1, min(int(m), n))

    if h_dap is None:
        h_dap_used = float(dap_grid_multiplier * h)
    else:
        h_dap_used = float(h_dap)
    h_dap_used = max(1e-12, h_dap_used)
    h_score_used = float(max(1e-12, dap_score_multiplier * h_dap_used))

    eps_global = float(epsilon)
    delta_global = float(delta)
    epsilon_init = float(init_epsilon_frac * eps_global)
    epsilon_alg = float(max(1e-12, eps_global - epsilon_init))

    x_mesh, y_mesh, init_info = _resolve_initial_state(
        X=X,
        Y=Y,
        mesh_points=mesh_points,
        epsilon_init=epsilon_init,
        rng=rng,
        h_used=h,
        h_dap_used=h_dap_used,
        h_score_used=h_score_used,
        x_domain=None,
        y_domain=y_domain,
        candidate_points=candidate_points,
        suppression_radius=suppression_radius,
        kappa_init=kappa_init,
    )

    k = int(y_mesh.size)
    if x_mesh.size != k:
        raise ValueError("x_mesh and y_mesh must have the same length.")

    C = float(clip_multiplier) * (1.0 / h)
    if not (np.isfinite(C) and C > 0.0):
        raise ValueError("clip_multiplier must produce a positive finite clipping constant.")

    eps_safe = max(epsilon_alg, 1e-12)
    delta_safe = max(delta_global, 1e-12)
    q_samp = m / n
    eps_iter = eps_safe / (2.0 * np.sqrt(2.0 * T * np.log(2.0 / delta_safe)))

    def compute_sigma() -> float:
        denom = np.log(1.0 + (1.0 / max(1e-12, q_samp)) * (np.exp(eps_iter) - 1.0))
        denom = max(1e-12, float(denom))
        sigma_exact = (2.0 * C / m) / denom * np.sqrt(
            2.0 * np.log(2.5 * m * max(T, 1) / (n * delta_safe))
        )
        if eps_safe <= 1.0:
            sigma_approx = (8.0 * C / (n * eps_safe)) * np.sqrt(
                T * np.log(2.0 / delta_safe) * np.log(2.5 * m * max(T, 1) / (n * delta_safe))
            )
            return float(sigma_approx)
        return float(sigma_exact)

    sigma = compute_sigma()
    if noise_matern_h is None:
        noise_matern_h = h
    noise_matern_h = float(max(1e-12, noise_matern_h))

    if eta is None:
        eta = float(eta_multiplier)
    else:
        eta = float(eta)

    if verbose:
        eps_draw = getattr(init_info, "eps_draw", None) if not isinstance(init_info, dict) else None
        print(
            f"[dp_pms] n={n}, k={k}, h={h:.6f}, h_dap={h_dap_used:.6f}, "
            f"h_score={h_score_used:.6f}, C={C:.6e}, sigma={sigma:.6e}, "
            f"T={T}, m={m}, eta={eta:.6f}, eps={eps_global:.3g}, "
            f"eps_init={epsilon_init:.3g}, eps_alg={epsilon_alg:.3g}, eps_draw={eps_draw}"
        )

    y_new = y_mesh.astype(float, copy=True)

    for _ in range(T):
        if m == n:
            batch_idx = np.arange(n)
        else:
            batch_idx = rng.choice(n, size=m, replace=False)
        Xb = X[batch_idx]
        Yb = Y[batch_idx]

        delta_vec = np.zeros(k, dtype=float)
        for i in range(k):
            xi = x_mesh[i]
            yi = y_new[i]
            w = np.exp(-((Xb - xi) ** 2 + (Yb - yi) ** 2) / (2.0 * h2))
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                q = (w * (Yb - yi)) / (w_sum + 1e-12)
                q_clipped = np.clip(q, -C, C)
                delta_vec[i] = float(np.sum(q_clipped))

        states = np.column_stack([x_mesh, y_new])
        K = _matern_half_kernel_matrix(states, hloc=noise_matern_h) + 1e-8 * np.eye(k)
        L = _factor_psd_matrix(K)
        noise = (L @ rng.normal(size=(k, 1))).reshape(-1) * sigma
        y_new = y_new + float(eta) * (delta_vec + noise)

    if return_x_positions:
        if return_init_info:
            return x_mesh.copy(), y_new.copy(), init_info
        return x_mesh.copy(), y_new.copy()
    if return_init_info:
        return y_new.copy(), init_info
    return y_new.copy()
