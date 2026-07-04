"""
Non-phase-locked boundary test (committed source for the manuscript's Scope number: the
recovered time-course correlation falls to ~0.27 on non-phase-locked data, against ~0.9
for a per-trial eLORETA).

The rank-one trial factor of the block model assumes one fixed time-course shape per
generator, scaled per trial. We break that assumption exactly as the connectivity-method
benchmarks do (Gonzalez-Moreira et al. 2018): each trial gets an *independent* realisation
of a coupled multivariate autoregressive (MVAR) process, so the per-trial time courses
share dynamics but not waveform. A single rank-one temporal factor cannot represent a
per-trial-varying waveform, so the BTD time-course correlation collapses; a per-trial
eLORETA, which re-estimates the source each trial, does not.

Run:  python3 run_nonphaselocked.py [--seeds 8]
"""
import warnings
from core.paths import ROOT, DATA_DIR, RESULTS_DIR, FIG_DIR
warnings.filterwarnings("ignore")
import argparse, os
import numpy as np

from core.leadfield import build_leadfield
from core.paper_sim import _NOISE
from core.btd_inverse import LeadfieldBTD
from core import baselines as bl


def _mvar(T, rng):
    """Coupled MVAR(2) process (x1<->x2, x3->x2); an independent draw each call."""
    x = np.zeros((3, T)); w = rng.standard_normal((3, T))
    for n in range(2, T):
        x[0, n] = 0.5*x[0, n-1] - 0.7*x[0, n-2] + 0.25*x[1, n-1] + w[0, n]
        x[1, n] = (0.7*x[1, n-1] - 0.5*x[1, n-2] + 0.2*x[0, n-1]
                   + 0.25*x[2, n-1] + w[1, n])
        x[2, n] = 0.8*x[2, n-1] + w[2, n]
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _acorr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _simulate(L, pos, ti, seed, T=200, K=100, nbg=500, lam=0.5, meas=0.1):
    """Non-phase-locked: each trial an independent MVAR realisation at the same sources."""
    rng = np.random.default_rng(seed); C, N = L.shape
    nbg = min(nbg, N - len(ti) - 1)
    M = np.zeros((C, T, K)); per_trial = np.zeros((len(ti), T, K))
    for k in range(K):
        base = _mvar(T, rng)                       # <-- fresh waveform every trial
        S = np.zeros((N, T)); amp = rng.uniform(0.7, 1.3, len(ti))
        for i, ii in enumerate(ti):
            S[ii] = amp[i] * base[i]; per_trial[i, :, k] = S[ii]
        xa = L @ S
        bi = rng.choice([n for n in range(N) if n not in set(ti)], nbg, replace=False)
        Sn = np.zeros((N, T)); Sn[bi] = _NOISE["pink"](T, nbg, rng); xn = L @ Sn
        xb = (lam * xa / (np.linalg.norm(xa)+1e-12)
              + (1-lam) * xn / (np.linalg.norm(xn)+1e-12))
        xw = rng.standard_normal((C, T))
        M[:, :, k] = ((1-meas) * xb / (np.linalg.norm(xb)+1e-12)
                      + meas * xw / (np.linalg.norm(xw)+1e-12))
    return M, per_trial


def main(n_seeds=8):
    L, pos, _, _ = build_leadfield(); C, N = L.shape
    rng0 = np.random.default_rng(0)
    btd_c, elo_c = [], []
    for s in range(n_seeds):
        # three well-separated sources
        ti = [int(rng0.integers(N))]
        while len(ti) < 3:
            cand = int(rng0.integers(N))
            if min(np.linalg.norm(pos[cand]-pos[j]) for j in ti) >= 40:
                ti.append(cand)
        ti = np.array(ti)
        M, per_trial = _simulate(L, pos, ti, s)
        # BTD: one rank-(Lr,Lr,1) model; its single temporal factor per block is compared
        # to the trial-averaged true waveform (the best a rank-one factor could match)
        mdl = LeadfieldBTD(L, n_blocks=3, block_rank=2, sparsity=0.15, pos=pos).fit(M)
        Shat = mdl.reconstruct_sources()
        true_avg = per_trial.mean(2)                       # (3, T)
        btd_c.append(np.mean([_acorr(Shat[ti[i]], true_avg[i]) for i in range(3)]))
        # per-trial eLORETA: re-estimate each trial, correlate per trial, then average
        pc = []
        for k in range(M.shape[2]):
            Se = bl.eloreta_inverse(L, M[:, :, k])
            pc.append(np.mean([_acorr(Se[ti[i]], per_trial[i, :, k]) for i in range(3)]))
        elo_c.append(np.mean(pc))
    print(f"non-phase-locked MVAR sources, pink noise, {n_seeds} seeds:")
    print(f"   BTD-B (rank-one trial factor) time-course corr : "
          f"{np.mean(btd_c):.2f} +/- {np.std(btd_c):.2f}")
    print(f"   per-trial eLORETA              time-course corr : "
          f"{np.mean(elo_c):.2f} +/- {np.std(elo_c):.2f}")
    out = os.path.join(RESULTS_DIR, "metrics_nonphaselocked.csv")
    with open(out, "w") as fh:
        fh.write("method,sig_corr_mean,sig_corr_sd\n")
        fh.write(f"BTD-B,{np.mean(btd_c)},{np.std(btd_c)}\n")
        fh.write(f"perTrial-eLORETA,{np.mean(elo_c)},{np.std(elo_c)}\n")
    print(f"Done. Table -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    main(n_seeds=ap.parse_args().seeds)
