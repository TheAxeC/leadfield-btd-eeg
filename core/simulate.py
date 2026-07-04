"""
Ground-truth EEG simulation, following the design of the Sparse eLORETA paper:
a small number of active dipoles with structured time courses, embedded in many
weak background sources, then projected to the scalp and corrupted by sensor noise.

Returns a 3-way tensor M (C, T, K) = channels x time x trials, which is what the
lead-field-constrained BTD consumes.  Trials share the same active locations and
time-course *shape* but vary in amplitude / phase (the diversity the tensor model
exploits); the background and noise are redrawn every trial.
"""

import numpy as np


def _damped_oscillation(t, f, decay, t0):
    """Gaussian-windowed sinusoid: an evoked-like, non-stationary source time course."""
    env = np.exp(-((t - t0) ** 2) / (2 * decay ** 2))
    return env * np.sin(2 * np.pi * f * (t - t0))


def simulate(L, pos, n_active=3, n_trials=40, T=200, sfreq=200.0,
             snr_db=0.0, n_background=400, bg_rel=0.15,
             min_sep_mm=40.0, correlated=False, seed=1):
    """
    Parameters
    ----------
    snr_db      : sensor SNR (active-source scalp power vs sensor-noise power), in dB
    bg_rel      : background-source scalp power relative to active (the "500 noise
                  sources" term in the paper, here distributed over n_background dipoles)
    min_sep_mm  : enforce active sources are mutually separated (avoid trivial overlap)

    Returns
    -------
    M        : (C, T, K) sensor tensor
    true_idx : (n_active,) indices of active sources in `pos`
    S_true   : (N, T) trial-averaged ground-truth source amplitudes
    info     : dict of the generating parameters / time courses
    """
    rng = np.random.default_rng(seed)
    C, N = L.shape
    t = np.arange(T) / sfreq

    # ---- choose well-separated active sources
    true_idx = [int(rng.integers(N))]
    while len(true_idx) < n_active:
        cand = int(rng.integers(N))
        if min(np.linalg.norm(pos[cand] - pos[j]) for j in true_idx) >= min_sep_mm:
            true_idx.append(cand)
    true_idx = np.array(true_idx)

    # ---- canonical time course per active source (distinct frequency / latency)
    if correlated:
        # all active sources share one time course -> perfectly correlated.
        # This is the regime where LCMV (uncorrelated-source assumption) breaks down.
        f0, d0, t00 = 10.0, 0.18, 0.5 * t[-1]
        shared = _damped_oscillation(t, f0, d0, t00)
        freqs = np.full(n_active, f0)
        decays = np.full(n_active, d0)
        t0s = np.full(n_active, t00)
        base_tc = np.tile(shared, (n_active, 1))             # (n_active, T)
    else:
        freqs = rng.uniform(6, 16, n_active)
        decays = rng.uniform(0.10, 0.25, n_active)
        t0s = rng.uniform(0.3 * t[-1], 0.7 * t[-1], n_active)
        base_tc = np.stack([_damped_oscillation(t, freqs[i], decays[i], t0s[i])
                            for i in range(n_active)])        # (n_active, T)

    # ---- build trials
    M = np.zeros((C, T, n_trials))
    S_acc = np.zeros((N, T))
    for k in range(n_trials):
        S = np.zeros((N, T))
        amp = rng.uniform(0.7, 1.3, n_active)               # trial amplitude jitter
        for i, idx in enumerate(true_idx):
            S[idx] = amp[i] * base_tc[i]
        active_scalp = L @ S                                # (C, T)

        # background: many weak random dipoles, redrawn per trial
        bidx = rng.choice(N, size=n_background, replace=False)
        Sb = np.zeros((N, T))
        Sb[bidx] = rng.standard_normal((n_background, T)) * 0.3
        bg_scalp = L @ Sb
        bg_scalp *= bg_rel * np.linalg.norm(active_scalp) / (np.linalg.norm(bg_scalp) + 1e-12)

        sig = active_scalp + bg_scalp

        # sensor noise to hit target SNR
        noise = rng.standard_normal((C, T))
        snr = 10 ** (snr_db / 10.0)
        noise *= np.linalg.norm(active_scalp) / (np.sqrt(snr) * np.linalg.norm(noise) + 1e-12)

        M[:, :, k] = sig + noise
        S_acc += S

    S_true = S_acc / n_trials
    info = dict(true_idx=true_idx, freqs=freqs, decays=decays, t0s=t0s,
                base_tc=base_tc, t=t, snr_db=snr_db)
    return M, true_idx, S_true, info
