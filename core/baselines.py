"""
Classical distributed inverse solvers used as baselines, matching the family compared
in the Sparse eLORETA paper (MNE / sLORETA / eLORETA / LCMV).

All operate on a lead field L (C, N) with fixed-orientation sources and return a
source x time estimate S_hat (N, T) given sensor data M (C, T).  For tensor input
(C, T, K) we apply to the trial-averaged data unless noted.

References:
  MNE      : Hamalainen & Ilmoniemi (1994)  minimum-norm estimate
  sLORETA  : Pascual-Marqui (2002)           standardized LORETA
  eLORETA  : Pascual-Marqui (2007)           exact LORETA (iterative reweighting)
  LCMV     : Van Veen et al. (1997)          linearly constrained minimum variance beamformer
"""

import numpy as np


def _reg(L, snr=3.0):
    """Tikhonov level from an assumed SNR, scaled to the lead-field gain."""
    return (np.trace(L @ L.T) / L.shape[0]) / (snr ** 2)


def mne_inverse(L, M, snr=3.0):
    """Minimum-norm estimate.  S = L^T (L L^T + a I)^-1 M."""
    C = L.shape[0]
    a = _reg(L, snr)
    K = L.T @ np.linalg.inv(L @ L.T + a * np.eye(C))
    return K @ M


def sloreta_inverse(L, M, snr=3.0):
    """sLORETA: standardize the MNE estimate by its resolution-matrix variance."""
    C, N = L.shape
    a = _reg(L, snr)
    Tmne = L.T @ np.linalg.inv(L @ L.T + a * np.eye(C))   # N x C
    R = Tmne @ L                                          # resolution matrix N x N
    dvar = np.clip(np.diag(R), 1e-12, None)
    S = Tmne @ M
    return S / np.sqrt(dvar)[:, None]


def eloreta_inverse(L, M, snr=3.0, n_iter=40, tol=1e-6):
    """
    eLORETA: find source weights W (diagonal) s.t. the standardized resolution is exact.
    Iterate  w_n = (L_n^T  Minv  L_n)^{1/2},  Minv = (L W^-1 L^T + a I)^-1.
    """
    C, N = L.shape
    a = _reg(L, snr)
    w = np.ones(N)
    for _ in range(n_iter):
        Winv = 1.0 / w
        Mid = L @ (Winv[:, None] * L.T) + a * np.eye(C)
        Minv = np.linalg.inv(Mid)
        # w_n = sqrt( l_n^T Minv l_n ),  l_n = column n of L
        w_new = np.sqrt(np.clip(np.einsum("cn,cd,dn->n", L, Minv, L), 1e-12, None))
        if np.linalg.norm(w_new - w) / (np.linalg.norm(w) + 1e-12) < tol:
            w = w_new
            break
        w = w_new
    Winv = 1.0 / w
    Tinv = (Winv[:, None] * L.T) @ np.linalg.inv(L @ (Winv[:, None] * L.T) + a * np.eye(C))
    return Tinv @ M


def lcmv_inverse(L, M, reg=0.05):
    """
    LCMV beamformer (unit-gain).  Per source n:  w_n = Cinv l_n / (l_n^T Cinv l_n),
    output is the beamformer time course.  M is (C, T).
    """
    C = L.shape[0]
    cov = np.cov(M)
    cov = cov + reg * np.trace(cov) / C * np.eye(C)
    Cinv = np.linalg.inv(cov)
    num = Cinv @ L                       # C x N
    den = np.einsum("cn,cn->n", L, num)  # l_n^T Cinv l_n
    W = num / np.clip(den, 1e-12, None)  # C x N  (each column is w_n)
    return W.T @ M                       # N x T


def lcmv_power_map(L, M3, reg=0.05):
    """
    Fair LCMV source-power map from the *single-trial* sensor tensor M3 (C, T, K).

    The reviewer-critical fairness point is the covariance input: we estimate the
    beamformer's data covariance from all unaveraged single trials
    (channels x time*trials), not from the trial-averaged evoked response, so the
    beamformer sees the same data the tensor method does and trial-averaging does not
    artificially starve its covariance.  Given that covariance we form unit-gain
    weights (Van Veen et al., 1997) and apply them to the evoked (trial-averaged) data
    to obtain source time courses, exactly as the linear baselines do, then map to
    per-source power -- keeping the output comparable across methods.
    """
    C, T, K = M3.shape
    X = M3.reshape(C, T * K, order="F")          # single-trial concatenation
    cov = np.cov(X)
    cov = cov + reg * np.trace(cov) / C * np.eye(C)
    Cinv = np.linalg.inv(cov)
    num = Cinv @ L                               # C x N
    den = np.einsum("cn,cn->n", L, num)          # l_n^T Cinv l_n
    W = num / np.clip(den, 1e-12, None)          # unit-gain weights, column per source
    S = W.T @ M3.mean(2)                          # source time courses on evoked data
    return power_map(S)


def cp_localize(L, M3, rank=3, n_iter=200):
    """
    Decompose-then-localize baseline: a canonical-polyadic (CP/PARAFAC) decomposition
    of the data tensor, then each spatial component localized with eLORETA -- the
    established tensor-EEG route (Cong 2015; Becker 2015) that the proposed method
    replaces by folding the lead field *into* the decomposition.

    CP on M3 (C,T,K) gives factors A (C x R), B (T x R), c (K x R).  Each scalp
    component A[:,r] is localized independently; the source-power image sums the
    localized components weighted by their temporal x trial energy.
    """
    import tensorly as tl
    from tensorly.decomposition import parafac
    weights, factors = parafac(tl.tensor(M3), rank=rank, n_iter_max=n_iter,
                               init="svd", normalize_factors=False)
    A, B, Cc = factors                            # C x R, T x R, K x R
    N = L.shape[1]
    p = np.zeros(N)
    for r in range(A.shape[1]):
        s = eloreta_inverse(L, A[:, [r]])         # N x 1 source map of component r
        energy = (np.linalg.norm(B[:, r]) ** 2) * (np.linalg.norm(Cc[:, r]) ** 2)
        p += (s[:, 0] ** 2) * energy
    return p


def champagne_inverse(L, M, sigma2=None, n_iter=40):
    """
    Champagne: sparse Bayesian learning (gamma-MAP) inverse (Wipf et al., 2010).

    Iteratively estimates a per-source variance hyperparameter gamma_n; most go to zero,
    giving a sparse, focal solution. This is the focal Bayesian competitor in the
    Sparse eLORETA / BC-VARETA lineage. Fixed-orientation scalar form, convexity update
        gamma_n <- sqrt( (||x_n||^2 / T) / (l_n^T Sigma_y^{-1} l_n) ),
        x_n = gamma_n l_n^T Sigma_y^{-1} M,  Sigma_y = sigma2 I + L diag(gamma) L^T.
    """
    C, N = L.shape
    T = M.shape[1]
    if sigma2 is None:
        sigma2 = 1e-2 * np.trace(M @ M.T) / (C * T)   # data-driven noise level
    gamma = np.ones(N)
    for _ in range(n_iter):
        Sy = sigma2 * np.eye(C) + (L * gamma) @ L.T          # C x C
        Syi = np.linalg.inv(Sy)
        LtSyi = L.T @ Syi                                    # N x C
        z = np.einsum("nc,cn->n", LtSyi, L)                  # l_n^T Sy^-1 l_n
        X = (gamma[:, None] * LtSyi) @ M                     # N x T  posterior means
        gamma = np.sqrt(np.maximum((X * X).sum(1) / T, 0) /
                        np.clip(z, 1e-12, None))
    Sy = sigma2 * np.eye(C) + (L * gamma) @ L.T
    return (gamma[:, None] * (L.T @ np.linalg.inv(Sy))) @ M   # final source estimate (N,T)


def power_map(S):
    """Per-source power (N,) from a source x time estimate."""
    return np.sum(S * S, axis=1)
