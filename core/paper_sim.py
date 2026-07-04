"""
Simulation with the Sparse eLORETA paper's *brain-noise* model.

Unlike the simple white-sensor-noise design in `simulate.py`, this follows the noise
construction of the Sparse eLORETA study (Faes et al.): background activity is generated
by many noise *dipoles* placed at random cortical locations and projected through the
same lead field, so the noise reaches the scalp source-like, through volume conduction.
Three noise colours/coherences are supported, matching the paper:

  - 'pink'   : incoherent 1/f noise, independent per source
  - 'cpink'  : coherent pink noise (shared 1/f component across sources; Habets 2008)
  - 'car'    : coherent autoregressive noise (low-rank AR latent mixed across sources;
               Haufe et al. 2013)

Active sources are kept in the evoked multi-trial regime the BTD model is built for
(phase-locked damped oscillations, per-trial amplitude jitter), so the comparison is
fair to every method. Mixing follows the paper's Eqs. 6-7 (Frobenius-normalised):

    x_brain    = lam * x_active/||x_active||_F + (1-lam) * x_noise/||x_noise||_F
    x_measured = 0.9 * x_brain/||x_brain||_F   + 0.1  * x_white/||x_white||_F

with lam = 0.5 (background equal in strength to the active sources).

The noise generators are faithful reimplementations matching the described spectral /
coherence properties, not the original MATLAB toolbox code.
"""

import numpy as np


def _damped(t, f, decay, t0):
    return np.exp(-((t - t0) ** 2) / (2 * decay ** 2)) * np.sin(2 * np.pi * f * (t - t0))


def _pink(T, n, rng):
    """n independent 1/f (pink) time series, shape (n, T)."""
    w = rng.standard_normal((n, T))
    f = np.fft.rfftfreq(T if T % 2 == 0 else T)
    f = f.copy(); f[0] = f[1] if len(f) > 1 else 1.0
    spec = np.fft.rfft(w, axis=1) / np.sqrt(f)[None, :]
    x = np.fft.irfft(spec, n=T, axis=1)
    return x / (x.std(axis=1, keepdims=True) + 1e-12)


def _coherent_pink(T, n, rng, coh=0.7):
    """Spatially coherent pink noise: shared 1/f component + independent part."""
    shared = _pink(T, 1, rng)
    ind = _pink(T, n, rng)
    x = np.sqrt(coh) * shared + np.sqrt(1 - coh) * ind
    return x / (x.std(axis=1, keepdims=True) + 1e-12)


def _coherent_ar(T, n, rng, n_latent=3, a1=0.5, a2=-0.3):
    """Coherent AR noise: a few AR(2) latent processes mixed across the n sources."""
    lat = np.zeros((n_latent, T))
    e = rng.standard_normal((n_latent, T))
    for tt in range(2, T):
        lat[:, tt] = a1 * lat[:, tt - 1] + a2 * lat[:, tt - 2] + e[:, tt]
    mix = rng.standard_normal((n, n_latent))
    x = mix @ lat
    return x / (x.std(axis=1, keepdims=True) + 1e-12)


_NOISE = {"pink": _pink, "cpink": _coherent_pink, "car": _coherent_ar}


def simulate_brainnoise(L, pos, noise_type="pink", n_active=3, n_trials=40, T=200,
                        sfreq=200.0, n_bg=500, lam=0.5, meas=0.1, min_sep_mm=40.0,
                        correlated=False, seed=1, true_idx=None):
    """
    Returns M (C,T,K), true_idx, S_true (N,T trial-averaged), info(dict with base_tc,...).
    Mixing follows the Sparse eLORETA paper (Eqs. 6-7); `noise_type` in {pink,cpink,car}.
    Pass `true_idx` to fix the active source locations (e.g. depth/proximity configs).
    """
    rng = np.random.default_rng(seed)
    C, N = L.shape
    t = np.arange(T) / sfreq
    gen = _NOISE[noise_type]

    # ---- active source locations (well separated), unless provided
    if true_idx is not None:
        true_idx = np.asarray(true_idx); n_active = len(true_idx)
    else:
        true_idx = [int(rng.integers(N))]
        while len(true_idx) < n_active:
            cand = int(rng.integers(N))
            if min(np.linalg.norm(pos[cand] - pos[j]) for j in true_idx) >= min_sep_mm:
                true_idx.append(cand)
        true_idx = np.array(true_idx)

    # ---- phase-locked evoked time courses (BTD's regime)
    if correlated:
        f0, d0, t00 = 10.0, 0.18, 0.5 * t[-1]
        base = np.tile(_damped(t, f0, d0, t00), (n_active, 1))
    else:
        freqs = rng.uniform(6, 16, n_active); decays = rng.uniform(.1, .25, n_active)
        t0s = rng.uniform(.3 * t[-1], .7 * t[-1], n_active)
        base = np.stack([_damped(t, freqs[i], decays[i], t0s[i]) for i in range(n_active)])

    n_bg = min(n_bg, N - n_active - 1)   # cap to available sources (sphere grid is small)
    M = np.zeros((C, T, n_trials)); S_acc = np.zeros((N, T))
    for k in range(n_trials):
        # active scalp (phase-locked, amplitude-jittered per trial)
        S = np.zeros((N, T)); amp = rng.uniform(0.7, 1.3, n_active)
        for i, idx in enumerate(true_idx):
            S[idx] = amp[i] * base[i]
        x_act = L @ S

        # background brain noise: n_bg random dipoles (not on active), colored/coherent
        bidx = rng.choice([n for n in range(N) if n not in set(true_idx)],
                          size=n_bg, replace=False)
        Sn = np.zeros((N, T)); Sn[bidx] = gen(T, n_bg, rng)
        x_noise = L @ Sn

        # Eq. 6: Frobenius-normalised brain mix (background equal strength at lam=0.5)
        x_brain = (lam * x_act / (np.linalg.norm(x_act) + 1e-12)
                   + (1 - lam) * x_noise / (np.linalg.norm(x_noise) + 1e-12))
        # Eq. 7: add white measurement noise
        x_w = rng.standard_normal((C, T))
        x_meas = ((1 - meas) * x_brain / (np.linalg.norm(x_brain) + 1e-12)
                  + meas * x_w / (np.linalg.norm(x_w) + 1e-12))
        M[:, :, k] = x_meas
        S_acc += S

    info = dict(true_idx=true_idx, base_tc=base, t=t, noise_type=noise_type, lam=lam)
    return M, true_idx, S_acc / n_trials, info


if __name__ == "__main__":
    from core.leadfield import build_leadfield
    L, pos, _, _ = build_leadfield()
    for nt in ["pink", "cpink", "car"]:
        M, ti, S, info = simulate_brainnoise(L, pos, noise_type=nt, seed=1)
        print(f"{nt:6s}: M {M.shape}  active {ti}  ||M||={np.linalg.norm(M):.1f}")
