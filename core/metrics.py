"""
Evaluation metrics for source reconstruction against known ground truth.

All maps are (N,) non-negative activity over source locations with 3-D coordinates
pos (N, 3).  Ground truth is the set of active source indices `true_idx`.
"""

import numpy as np
from sklearn.metrics import roc_auc_score


def normalize(p):
    p = np.abs(np.asarray(p, float))
    m = p.max()
    return p / m if m > 0 else p


def dipole_localization_error(pmap, true_idx, pos):
    """
    DLE: mean distance (mm if pos is mm) between each true source and the nearest
    estimated peak, plus each estimated peak to nearest true source (symmetric).
    Estimated peaks = local maxima above 50% of global max.
    """
    pmap = normalize(pmap)
    peaks = np.where(pmap >= 0.5 * pmap.max())[0]
    if len(peaks) == 0:
        return np.nan
    # true -> nearest estimated
    d_te = [np.min(np.linalg.norm(pos[peaks] - pos[t], axis=1)) for t in true_idx]
    # estimated -> nearest true
    d_et = [np.min(np.linalg.norm(pos[true_idx] - pos[p], axis=1)) for p in peaks]
    return 0.5 * (np.mean(d_te) + np.mean(d_et))


def peak_localization_error(pmap, true_idx, pos):
    """Distance from the single global-max estimate to the nearest true source."""
    pk = int(np.argmax(normalize(pmap)))
    return float(np.min(np.linalg.norm(pos[true_idx] - pos[pk], axis=1)))


def detection_auc(pmap, true_idx, N):
    """AUC for ranking true active sources above inactive ones."""
    y = np.zeros(N)
    y[list(true_idx)] = 1
    if y.sum() == 0 or y.sum() == N:
        return np.nan
    return roc_auc_score(y, normalize(pmap))


def sparsity(pmap, thresh=0.05):
    """Fraction of sources with activity above `thresh` of the max (lower = sparser)."""
    p = normalize(pmap)
    return float(np.mean(p > thresh))


def spatial_dispersion(pmap, true_idx, pos):
    """
    Spatial dispersion (Molins 2008): RMS distance of estimated energy from the
    nearest true source, energy-weighted.  Lower = more focal/correct.
    """
    p = normalize(pmap)
    d = np.array([np.min(np.linalg.norm(pos[true_idx] - pos[n], axis=1))
                  for n in range(len(p))])
    num = np.sum(p ** 2 * d ** 2)
    den = np.sum(p ** 2) + 1e-12
    return float(np.sqrt(num / den))


def n_sources_recovered(pmap, true_idx, pos, thr_mm=24.0, frac=0.5):
    """
    How many of the true sources are recovered as a distinct map peak.

    A true source counts as recovered if some location above `frac` of the map maximum
    lies within `thr_mm` of it.  Unlike DLE/peak error (which reward a single accurate
    peak), this directly measures multi-source recall -- the property on which a
    beamformer's per-location normalisation beats a raw energy map.
    """
    p = normalize(pmap)
    peaks = np.where(p >= frac * p.max())[0]
    if len(peaks) == 0:
        return 0
    return int(sum(any(np.linalg.norm(pos[k] - pos[t]) < thr_mm for k in peaks)
                   for t in true_idx))


def n_sources_recovered_topk(pmap, true_idx, pos, peak_radius=20.0, match_mm=24.0):
    """
    Scale-invariant recovery count: of the K strongest *local maxima* of the map (K =
    number of true sources), how many distinct true sources have one within `match_mm`.

    Applied identically to every method and invariant to per-method normalisation, since
    local maxima do not move under rescaling. This is the fair counterpart to
    `n_sources_recovered`, whose global-max threshold rewards cross-source amplitude
    equalisation (e.g. a per-component normalised readout).
    """
    p = np.abs(np.asarray(pmap, float))
    K = len(true_idx)
    locmax = [n for n in range(len(p)) if p[n] > 0 and
              p[n] >= p[np.linalg.norm(pos - pos[n], axis=1) < peak_radius].max() - 1e-12]
    locmax = sorted(locmax, key=lambda n: -p[n])[:K]
    return int(sum(any(np.linalg.norm(pos[m] - pos[t]) < match_mm for m in locmax)
                   for t in true_idx))


def signal_correlation(Shat, true_idx, base_tc):
    """
    Mean absolute correlation between each reconstructed source time course and ground
    truth, at the true source locations. `Shat` is (N, T); `base_tc` is (n_active, T).
    The primary fidelity metric of the sparse-imaging literature.
    """
    out = []
    for i, src in enumerate(true_idx):
        a = Shat[src] - Shat[src].mean()
        b = base_tc[i] - base_tc[i].mean()
        out.append(abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
    return float(np.mean(out))


def summarize(name, pmap, true_idx, pos):
    N = len(pmap)
    return dict(
        method=name,
        peak_err=peak_localization_error(pmap, true_idx, pos),
        dle=dipole_localization_error(pmap, true_idx, pos),
        auc=detection_auc(pmap, true_idx, N),
        dispersion=spatial_dispersion(pmap, true_idx, pos),
        sparsity=sparsity(pmap),
        nrec=n_sources_recovered_topk(pmap, true_idx, pos),   # fair, scale-invariant
    )
