"""
New York head model comparison: focality and signal fidelity across the four standard
depth/proximity dipole configurations (Far/Close x Superficial/Deep), reproducing the
"setup-dependent focality" result reported in the manuscript's Scope section.

Uses the realistic 171-electrode, 2004-dipole New York head lead field (Huang et al. 2016),
MVAR-coupled phase-locked sources (the connectivity-benchmark dynamics, here used as
phase-locked evoked templates so the BTD applies), and the pink brain-noise model.

Run:  python3 run_nyhead.py
First run needs the raw model cached (~711 MB); see nyhead.load_ny_leadfield.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np

from core.nyhead import load_ny_leadfield
from core.paper_sim import _NOISE
from core.btd_inverse import LeadfieldBTD
from core import baselines as bl
from core import metrics as mt


def _mvar(T, rng):                       # Eq. 1 coupled sources (x1<->x2, x3->x2)
    x = np.zeros((3, T)); w = rng.standard_normal((3, T))
    for n in range(2, T):
        x[0, n] = 0.5*x[0, n-1] - 0.7*x[0, n-2] + 0.25*x[1, n-1] + w[0, n]
        x[1, n] = 0.7*x[1, n-1] - 0.5*x[1, n-2] + 0.2*x[0, n-1] + 0.25*x[2, n-1] + w[1, n]
        x[2, n] = 0.8*x[2, n-1] + w[2, n]
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _acorr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick(cfg, pos, sup, deep, rng):
    """Two fixed dipoles matching config (C/F x S/D) + one random third (>=40 mm)."""
    pool = sup if cfg[1] == "S" else deep
    a = b = None
    for _ in range(8000):
        a, b = rng.choice(pool, 2, replace=False)
        d = np.linalg.norm(pos[a] - pos[b])
        if (d < 50) if cfg[0] == "C" else (d > 80):
            break
    N = len(pos)
    while True:
        c = int(rng.integers(N))
        if min(np.linalg.norm(pos[c]-pos[a]), np.linalg.norm(pos[c]-pos[b])) >= 40:
            break
    return np.array([a, b, c])


def _simulate(L, pos, ti, seed, T=200, K=40, nbg=500, lam=0.5, meas=0.1):
    rng = np.random.default_rng(seed); C, N = L.shape
    base = _mvar(T, rng)                                  # phase-locked coupled templates
    M = np.zeros((C, T, K))
    for k in range(K):
        S = np.zeros((N, T)); amp = rng.uniform(0.7, 1.3, 3)
        for i, ii in enumerate(ti):
            S[ii] = amp[i] * base[i]
        xa = L @ S
        bi = rng.choice([n for n in range(N) if n not in set(ti)], nbg, replace=False)
        Sn = np.zeros((N, T)); Sn[bi] = _NOISE["pink"](T, nbg, rng); xn = L @ Sn
        xb = (lam * xa / (np.linalg.norm(xa)+1e-12)
              + (1-lam) * xn / (np.linalg.norm(xn)+1e-12))
        xw = rng.standard_normal((C, T))
        M[:, :, k] = ((1-meas) * xb / (np.linalg.norm(xb)+1e-12)
                      + meas * xw / (np.linalg.norm(xw)+1e-12))
    return M, base


def _sig_corr(S, ti, base):
    return np.mean([_acorr(S[ti[i]], base[i]) for i in range(len(ti))])


def main(n_seeds=4):
    print(">> loading New York head lead field...")
    L, pos, ch, labels = load_ny_leadfield()
    C, N = L.shape
    print(f"   {C} electrodes x {N} dipoles")
    ctr = pos.mean(0); depth = np.linalg.norm(pos - ctr, axis=1)
    sup = np.where(depth > np.percentile(depth, 65))[0]
    deep = np.where(depth < np.percentile(depth, 35))[0]

    configs = [("FS", "Far Superficial"), ("CS", "Close Superficial"),
               ("FD", "Far Deep"), ("CD", "Close Deep")]
    print(f"\nMVAR sources, pink noise, {n_seeds} seeds/config.  signal corr / spatial spread")
    print(f"{'config':18s} {'BTD-B(Lr2)':>12s} {'eLORETA':>12s} {'sLORETA':>12s} {'LCMV':>12s}")
    for cfg, name in configs:
        agg = {k: {"c": [], "s": []} for k in ["btd", "elo", "slo", "lcmv"]}
        for s in range(n_seeds):
            ti = _pick(cfg, pos, sup, deep, np.random.default_rng(600 + s))
            M, base = _simulate(L, pos, ti, s); Mbar = M.mean(2)
            mdl = LeadfieldBTD(L, n_blocks=3, block_rank=2, sparsity=0.15, pos=pos).fit(M)
            X = M.reshape(C, -1, order="F"); cov = np.cov(X)
            cov += 0.05 * np.trace(cov) / C * np.eye(C); Ci = np.linalg.inv(cov)
            num = Ci @ L; den = np.einsum("cn,cn->n", L, num); W = num / np.clip(den, 1e-12, None)
            agg["btd"]["c"].append(_sig_corr(mdl.reconstruct_sources(), ti, base))
            agg["btd"]["s"].append(mt.spatial_dispersion(mdl.source_power(), ti, pos))
            for nm, Sm in [("elo", bl.eloreta_inverse(L, Mbar)),
                           ("slo", bl.sloreta_inverse(L, Mbar)),
                           ("lcmv", W.T @ Mbar)]:
                agg[nm]["c"].append(_sig_corr(Sm, ti, base))
                agg[nm]["s"].append(mt.spatial_dispersion(bl.power_map(Sm), ti, pos))
        g = lambda k: f"{np.mean(agg[k]['c']):4.2f}/{np.mean(agg[k]['s']):4.0f}"
        print(f"  {name:16s} {g('btd'):>12s} {g('elo'):>12s} {g('slo'):>12s} {g('lcmv'):>12s}")
    print("\n(BTD spread rises to ~23-33 mm here, above eLORETA's ~17-22 mm: the focality "
          "advantage seen on the 64-ch sphere/BEM does not hold on the realistic head.)")


if __name__ == "__main__":
    main()
