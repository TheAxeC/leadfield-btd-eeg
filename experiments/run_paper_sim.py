"""
Realistic brain-noise evaluation (committed source for the manuscript's signal-fidelity
and focality numbers under the Sparse eLORETA noise model).

For each noise colour (pink / coherent-pink / coherent-AR) we draw `n_seeds` simulations
with `simulate_brainnoise` (500 background dipoles, Frobenius mixing per Eqs. 6-7 of the
Sparse eLORETA study), invert with every method, and report -- averaged over seeds:

  signal_corr  mean |corr| between each reconstructed source time course and ground truth
               at the true source locations  (the sparse-imaging fidelity metric)
  dispersion   energy-weighted spatial spread about the true sources (lower = more focal)
  dle          dipole localization error (mm)

All methods are scored identically; no method-specific readout is used. Champagne is the
sparse-Bayesian focal competitor. Output -> results/metrics_paper_sim.csv (+ bem variant
with --forward bem).
The incoherent-pink runs also write results/paper_sim_blocks.npz (per seed: true source indices and
time courses, and each BTD-B block's source factor G, temporal factor B and trial loading c); the
graphical abstract picks its example block from it.

Run:  python3 run_paper_sim.py [--forward sphere|bem] [--seeds 8]
"""
import warnings
from core.paths import ROOT, DATA_DIR, RESULTS_DIR, FIG_DIR
warnings.filterwarnings("ignore")
import os, sys, argparse
import numpy as np

from core.paper_sim import simulate_brainnoise
from core.btd_inverse import LeadfieldBTD
from core import baselines as bl
from core import metrics as mt

NOISE = [("pink", "incoherent pink"), ("cpink", "coherent pink"), ("car", "coherent AR")]
# methods that natively yield source time courses (N,T) -> can be scored on signal_corr
TC_METHODS = ["BTD-B", "Champagne", "MNE", "sLORETA", "eLORETA", "LCMV"]


def _lcmv_weights(L, M3, reg=0.05):
    """Unit-gain LCMV weights from the single-trial covariance (fair to the tensor)."""
    C, T, K = M3.shape
    X = M3.reshape(C, T * K, order="F")
    cov = np.cov(X); cov += reg * np.trace(cov) / C * np.eye(C)
    Cinv = np.linalg.inv(cov)
    num = Cinv @ L
    den = np.einsum("cn,cn->n", L, num)
    return (num / np.clip(den, 1e-12, None))            # C x N, column per source


def _timecourses(L, M, mdl):
    """{method: source time courses (N,T)} on the trial-averaged evoked data."""
    Mbar = M.mean(2)
    W = _lcmv_weights(L, M)
    return {
        "BTD-B": mdl.reconstruct_sources(),
        "Champagne": bl.champagne_inverse(L, Mbar),
        "MNE": bl.mne_inverse(L, Mbar),
        "sLORETA": bl.sloreta_inverse(L, Mbar),
        "eLORETA": bl.eloreta_inverse(L, Mbar),
        "LCMV": W.T @ Mbar,
    }


def main(forward="sphere", n_seeds=8):
    if forward == "bem":
        from core.leadfield import build_leadfield_bem
        print(">> building lead field (fsaverage 3-layer BEM)...")
        L, pos, ch, info = build_leadfield_bem()
        out = os.path.join(RESULTS_DIR, "bem"); os.makedirs(out, exist_ok=True)
    else:
        from core.leadfield import build_leadfield
        print(">> building lead field (MNE sphere model)...")
        L, pos, ch, info = build_leadfield()
        out = RESULTS_DIR; os.makedirs(out, exist_ok=True)
    C, N = L.shape
    print(f"   L = {L.shape};  {n_seeds} seeds/noise type\n")

    from scipy.stats import wilcoxon
    rows = []
    disp_seed = {m: {} for m in TC_METHODS}     # per-seed dispersion, for paired tests
    hdr = f"{'noise':16s} {'method':>10s} {'sig_corr':>9s} {'disp':>7s} {'dle':>7s}"
    print(hdr)
    for nt, label in NOISE:
        agg = {m: {"c": [], "d": [], "e": []} for m in TC_METHODS}
        kept = []                               # per-seed blocks of the incoherent-pink runs
        for s in range(n_seeds):
            M, ti, _, sim = simulate_brainnoise(L, pos, noise_type=nt, seed=s)
            base_tc = sim["base_tc"]
            mdl = LeadfieldBTD(L, n_blocks=3, block_rank=2, sparsity=0.15, pos=pos).fit(M)
            tcs = _timecourses(L, M, mdl)
            if nt == "pink":
                kept.append(dict(true_idx=ti, base_tc=base_tc, t=sim["t"],
                                 G=[b["G"] for b in mdl.blocks_], B=[b["B"] for b in mdl.blocks_],
                                 c=[b["c"] for b in mdl.blocks_]))
            pmaps = {
                "BTD-B": mdl.source_power(),
                "LCMV": bl.lcmv_power_map(L, M),
            }
            for m in TC_METHODS:
                S = tcs[m]
                pm = pmaps.get(m, bl.power_map(S))
                agg[m]["c"].append(mt.signal_correlation(S, ti, base_tc))
                agg[m]["d"].append(mt.spatial_dispersion(pm, ti, pos))
                agg[m]["e"].append(mt.dipole_localization_error(pm, ti, pos))
        if nt == "pink":
            np.savez(os.path.join(out, "paper_sim_blocks.npz"), pos=pos, t=kept[0]["t"],
                     true_idx=np.array([k["true_idx"] for k in kept]),
                     base_tc=np.array([k["base_tc"] for k in kept]),
                     G=np.array([k["G"] for k in kept]), B=np.array([k["B"] for k in kept]),
                     c=np.array([k["c"] for k in kept]))
        for m in TC_METHODS:
            c, d, e = (np.nanmean(agg[m][k]) for k in ("c", "d", "e"))
            cs, ds, es = (np.nanstd(agg[m][k]) for k in ("c", "d", "e"))
            print(f"{label:16s} {m:>10s} {c:>9.2f} {d:>7.1f} {e:>7.1f}")
            rows.append((nt, m, c, cs, d, ds, e, es))
            disp_seed[m][nt] = np.asarray(agg[m]["d"])
        print()

    # paired focality test on incoherent-pink dispersion (manuscript's p-value)
    print("paired Wilcoxon, spatial dispersion (incoherent pink), BTD-B vs:")
    stat_rows = []
    for m in ["eLORETA", "sLORETA", "MNE", "LCMV"]:
        st, p = wilcoxon(disp_seed["BTD-B"]["pink"], disp_seed[m]["pink"])
        print(f"   BTD-B vs {m:>8s}:  W={st:.1f}  p={p:.3f}")
        stat_rows.append(("pink", "BTD-B", m, st, p))

    path = os.path.join(out, "metrics_paper_sim.csv")
    with open(path, "w") as fh:
        fh.write("noise,method,sig_corr_mean,sig_corr_sd,dispersion_mean,"
                 "dispersion_sd,dle_mean,dle_sd\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    spath = os.path.join(out, "stats_paper_sim.csv")
    with open(spath, "w") as fh:
        fh.write("noise,method_a,method_b,wilcoxon_W,wilcoxon_p\n")
        for r in stat_rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    print(f"Done. Tables -> {path}\n               {spath}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", choices=["sphere", "bem"], default="sphere")
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()
    main(forward=a.forward, n_seeds=a.seeds)
