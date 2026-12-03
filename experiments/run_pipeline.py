"""
Full analysis pipeline for lead-field-constrained Block-Term Decomposition (flavor B)
source imaging, benchmarked against MNE / sLORETA / eLORETA / LCMV on simulated EEG
with known ground truth.

Outputs (written to ./figs and ./results):
  fig1_leadfield_setup.png     electrode + source geometry, example trial
  fig2_source_maps.png/.pdf    reconstructed source maps per method (glass-brain views)
  fig3_timecourses.png         recovered vs ground-truth source time courses
  fig4_snr_sweep.png           localization error / sparsity vs SNR (mean +/- sd over seeds)
  fig5_correlated.png          uncorrelated vs correlated sources (the LCMV-failure regime)
  fig8_maps_correlated.png/.pdf source maps, uncorrelated vs correlated sources
  fig6_block_topomaps.png      BTD block spatial signatures as scalp topographies
  metrics_main.csv             metrics table at the reference SNR

Run:  python3 run_pipeline.py
"""

import os
from core.paths import ROOT, DATA_DIR, RESULTS_DIR, FIG_DIR
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.leadfield import build_leadfield, build_leadfield_bem
from core.simulate import simulate
from core.btd_inverse import LeadfieldBTD
from core import baselines as bl
from core import metrics as mt
from core.figio import save_figure

FIGS = FIG_DIR
RES = RESULTS_DIR
os.makedirs(FIGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)

METHOD_ORDER = ["BTD-B", "Champagne", "CP+eLOR", "MNE", "sLORETA", "eLORETA", "LCMV"]
COLORS = dict(zip(METHOD_ORDER, ["#d1495b", "#7b2cbf", "#00798c", "#66a182",
                                 "#2e4057", "#8d96a3", "#edae49"]))


# --------------------------------------------------------------------------- inversion
def all_methods(L, M, pos=None, n_blocks=3, block_rank=2, sparsity=0.15):
    """Return {method: source map (N,)} for one sensor tensor M (C,T,K).

    Every method is read out with the same per-source energy map; no method-specific
    readout is applied, so the metrics are comparable across methods.
    """
    mdl = LeadfieldBTD(L, n_blocks=n_blocks, block_rank=block_rank,
                       sparsity=sparsity, pos=pos).fit(M)
    Mbar = M.mean(2)
    R = n_blocks if isinstance(n_blocks, int) else max(len(mdl.blocks_), 1)
    maps = {
        # primary readout: per-source energy (sparse, focal amplitude map)
        "BTD-B": mdl.source_power(),
        # sparse-Bayesian (gamma-MAP) focal competitor
        "Champagne": bl.power_map(bl.champagne_inverse(L, Mbar)),
        # decompose-then-localize tensor baseline (CP -> per-component eLORETA)
        "CP+eLOR": bl.cp_localize(L, M, rank=R),
        # linear inverses act on the trial-averaged evoked response
        "MNE": bl.power_map(bl.mne_inverse(L, Mbar)),
        "sLORETA": bl.power_map(bl.sloreta_inverse(L, Mbar)),
        "eLORETA": bl.power_map(bl.eloreta_inverse(L, Mbar)),
        # beamformer covariance from the full single-trial tensor (fair to LCMV)
        "LCMV": bl.lcmv_power_map(L, M),
    }
    return maps, mdl


# --------------------------------------------------------------------------- figures
def _glass_scatter(ax, pos, pmap, true_idx, title, view="top", scale=1.0, fs=10):
    """Glass-brain scatter of one source map. `scale` shrinks marker sizes and `fs` sets the lettering,
    for panels drawn smaller than the 3 inch default."""
    p = mt.normalize(pmap)
    if view == "top":
        x, y = pos[:, 0], pos[:, 1]
        ax.set_xlabel("x (mm)", fontsize=fs); ax.set_ylabel("y (mm)", fontsize=fs)
    else:
        x, y = pos[:, 0], pos[:, 2]
        ax.set_xlabel("x (mm)", fontsize=fs); ax.set_ylabel("z (mm)", fontsize=fs)
    k = scale ** 2
    ax.scatter(x, y, c="0.85", s=6 * k, linewidths=0)
    order = np.argsort(p)
    sc = ax.scatter(x[order], y[order], c=p[order], s=(18 + 60 * p[order]) * k,
                    cmap="hot_r", vmin=0, vmax=1, linewidths=0)
    ax.scatter(pos[true_idx, 0],
               pos[true_idx, 1] if view == "top" else pos[true_idx, 2],
               marker="x", s=130 * k, c="blue", linewidths=2.2 * scale, label="true source")
    ax.set_title(title, fontsize=fs)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return sc


def fig_setup(L, pos, ch, sim, M):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].scatter(pos[:, 0], pos[:, 1], c="0.8", s=8, label="candidate sources")
    ax[0].scatter(ch[:, 0], ch[:, 1], c="k", marker="^", s=20, label="electrodes")
    ax[0].scatter(pos[sim["true_idx"], 0], pos[sim["true_idx"], 1],
                  marker="x", s=120, c="blue", linewidths=2, label="active source")
    ax[0].set_title("Geometry (top view)", fontsize=10)
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=7, loc="upper right")
    ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("y (mm)")

    for i, tc in enumerate(sim["base_tc"]):
        ax[1].plot(sim["t"], tc + i * 2.2, lw=1.4)
    ax[1].set_title("Ground-truth source time courses", fontsize=10)
    ax[1].set_xlabel("time (s)"); ax[1].set_yticks([])

    im = ax[2].imshow(M[:, :, 0], aspect="auto", cmap="RdBu_r",
                      extent=[0, sim["t"][-1], M.shape[0], 0])
    ax[2].set_title(f"Example scalp tensor slice (trial 1, SNR={sim['snr_db']} dB)",
                    fontsize=10)
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("channel")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig1_leadfield_setup.png", dpi=150)
    plt.close(fig)


# Figures 1 and 2 of the manuscript are drawn at their print size: 5.0 inch wide (the 360 pt text width of the
# elsarticle preprint 11 pt class, 127 mm), all lettering 6.5 pt.
PRINT_W, PRINT_H, PRINT_FS, PRINT_SCALE = 5.0, 1.68, 6.5, 0.32


def _print_colorbar(fig, sc, label):
    cax = fig.add_axes([0.9, 0.16, 0.012, 0.70])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(label, fontsize=PRINT_FS)
    cb.ax.tick_params(labelsize=PRINT_FS, length=2, width=0.5, pad=1.5)


def fig_maps(pos, maps, true_idx):
    n = len(METHOD_ORDER)
    fig, axes = plt.subplots(2, n, figsize=(PRINT_W, PRINT_H))
    fig.subplots_adjust(left=0.05, right=0.875, bottom=0.085, top=0.92, wspace=0.66, hspace=0.34)
    for j, name in enumerate(METHOD_ORDER):
        _glass_scatter(axes[0, j], pos, maps[name], true_idx, name, view="top", scale=PRINT_SCALE, fs=PRINT_FS)
        sc = _glass_scatter(axes[1, j], pos, maps[name], true_idx, "", view="side", scale=PRINT_SCALE, fs=PRINT_FS)
    axes[0, 0].set_ylabel("top view", fontsize=PRINT_FS)
    axes[1, 0].set_ylabel("side view", fontsize=PRINT_FS)
    _print_colorbar(fig, sc, "normalised power")
    save_figure(fig, f"{FIGS}/fig2_source_maps.png", dpi=300)
    plt.close(fig)


def fig_timecourses(mdl, sim, pos, true_idx):
    tcs = mdl.block_time_courses()
    maps = mdl.block_source_maps()
    t = sim["t"]
    # align each ground-truth source to the BTD block whose spatial peak is nearest it
    block_peak = [pos[int(np.argmax(m))] for m in maps]
    n = len(sim["base_tc"])
    fig, axes = plt.subplots(n, 1, figsize=(7, 1.8 * n), squeeze=False)
    used = set()
    for i in range(n):
        ax = axes[i, 0]
        gt = sim["base_tc"][i]; gt = gt / (np.abs(gt).max() + 1e-12)
        ax.plot(t, gt, "k", lw=1.6, label="ground truth")
        # nearest unused block
        cand = [(np.linalg.norm(block_peak[b] - pos[true_idx[i]]), b)
                for b in range(len(tcs)) if b not in used]
        if cand:
            _, b = min(cand); used.add(b)
            es = tcs[b]; es = es / (np.abs(es).max() + 1e-12)
            if np.dot(es, gt) < 0:
                es = -es
            ax.plot(t, es, color="#d1495b", lw=1.4, ls="--",
                    label=f"BTD block {b+1}")
        ax.set_ylabel(f"src {i+1}"); ax.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("time (s)")
    fig.suptitle("Recovered temporal signatures vs ground truth", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig3_timecourses.png", dpi=150)
    plt.close(fig)


def fig_snr_sweep(L, pos, snrs, seeds):
    metric_keys = ["dle", "auc", "sparsity"]
    store = {m: {k: np.zeros((len(snrs), len(seeds))) for k in metric_keys}
             for m in METHOD_ORDER}
    for si, snr in enumerate(snrs):
        for sj, seed in enumerate(seeds):
            M, true_idx, _, _ = simulate(L, pos, snr_db=snr, seed=seed)
            maps, _ = all_methods(L, M, pos)
            for name, p in maps.items():
                s = mt.summarize(name, p, true_idx, pos)
                for k in metric_keys:
                    store[name][k][si, sj] = s[k]
    titles = {"dle": r"Dipole localization error (mm)  $\downarrow$",
              "auc": r"Detection AUC  $\uparrow$", "sparsity": r"Sparsity (active fraction)  $\downarrow$"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    for ax, k in zip(axes, metric_keys):
        for name in METHOD_ORDER:
            m = np.nanmean(store[name][k], axis=1)
            sd = np.nanstd(store[name][k], axis=1)
            ax.plot(snrs, m, "-o", ms=4, color=COLORS[name], label=name)
            ax.fill_between(snrs, m - sd, m + sd, color=COLORS[name], alpha=0.13)
        ax.set_title(titles[k], fontsize=10); ax.set_xlabel("sensor SNR (dB)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Performance vs SNR (mean $\\pm$ sd over {len(seeds)} simulations)",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig4_snr_sweep.png", dpi=150)
    plt.close(fig)
    return store


def fig_correlated(L, pos, seeds, snr=0.0):
    keys = ["dle", "dispersion", "auc"]
    conds = ["uncorrelated", "correlated"]
    data = {c: {m: {k: [] for k in keys} for m in METHOD_ORDER} for c in conds}
    for corr, cond in [(False, "uncorrelated"), (True, "correlated")]:
        for seed in seeds:
            M, true_idx, _, _ = simulate(L, pos, snr_db=snr, correlated=corr, seed=seed)
            maps, _ = all_methods(L, M, pos)
            for name, p in maps.items():
                s = mt.summarize(name, p, true_idx, pos)
                for k in keys:
                    data[cond][name][k].append(s[k])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    titles = {"dle": r"DLE (mm) $\downarrow$", "dispersion": r"Spatial dispersion (mm) $\downarrow$",
              "auc": r"Detection AUC $\uparrow$"}
    x = np.arange(len(METHOD_ORDER)); w = 0.38
    for ax, k in zip(axes, keys):
        for off, cond, hatch in [(-w/2, "uncorrelated", ""), (w/2, "correlated", "//")]:
            vals = [np.nanmean(data[cond][m][k]) for m in METHOD_ORDER]
            err = [np.nanstd(data[cond][m][k]) for m in METHOD_ORDER]
            ax.bar(x + off, vals, w, yerr=err, capsize=2, hatch=hatch,
                   color=[COLORS[m] for m in METHOD_ORDER],
                   edgecolor="k", linewidth=0.5, alpha=0.85 if not hatch else 0.6,
                   label=cond)
        ax.set_xticks(x); ax.set_xticklabels(METHOD_ORDER, rotation=30, fontsize=8)
        ax.set_title(titles[k], fontsize=10); ax.grid(alpha=0.3, axis="y")
    # legend proxy
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="0.7", label="uncorrelated"),
                            Patch(facecolor="0.7", hatch="//", label="correlated")],
                   fontsize=8)
    fig.suptitle(f"Correlated-source stress test (SNR={snr} dB, "
                 f"{len(seeds)} sims): the regime where LCMV breaks", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig5_correlated.png", dpi=150)
    plt.close(fig)
    # archive the headline numbers (mean +/- sd over seeds) for traceability
    with open(f"{RES}/metrics_correlated.csv", "w") as fh:
        fh.write("condition,method," +
                 ",".join(f"{k}_mean,{k}_sd" for k in keys) + "\n")
        for cond in conds:
            for m in METHOD_ORDER:
                vals = [f"{np.nanmean(data[cond][m][k])},{np.nanstd(data[cond][m][k])}"
                        for k in keys]
                fh.write(f"{cond},{m}," + ",".join(vals) + "\n")
    return data


def fig_maps_corr(L, pos, seed=1, snr=0.0):
    """
    Source maps for the SAME sources, uncorrelated (top row) vs correlated (bottom row),
    one column per method. Makes the beamformer's correlated-source collapse visible:
    LCMV recovers the sources when they are uncorrelated and loses them when they share a
    time course. Every method (BTD-B included) is shown with its native per-source energy
    map -- no method-specific readout -- so the panels are directly comparable.
    """
    fig, axes = plt.subplots(2, len(METHOD_ORDER), figsize=(PRINT_W, PRINT_H))
    fig.subplots_adjust(left=0.10, right=0.875, bottom=0.085, top=0.92, wspace=0.66, hspace=0.34)
    for row, (corr, label) in enumerate([(False, "uncorrelated"),
                                         (True, "correlated")]):
        M, true_idx, _, _ = simulate(L, pos, snr_db=snr, correlated=corr, seed=seed)
        maps, mdl = all_methods(L, M, pos)
        for j, name in enumerate(METHOD_ORDER):
            sc = _glass_scatter(axes[row, j], pos, maps[name], true_idx,
                                name if row == 0 else "", view="top", scale=PRINT_SCALE, fs=PRINT_FS)
        axes[row, 0].set_ylabel(f"{label}\nsources", fontsize=PRINT_FS)
    _print_colorbar(fig, sc, "normalised map")
    save_figure(fig, f"{FIGS}/fig8_maps_correlated.png", dpi=300)
    plt.close(fig)


def fig_recovery(L, pos, seeds, snr=0.0):
    """
    Multi-source recovery: how many of the (3) simultaneous true sources each method
    recovers, uncorrelated vs correlated. Scored with the same scale-invariant top-K
    local-maxima metric for every method (no method-specific readout), so the comparison
    is fair. This is the analysis behind 'the beamformer looks better': it does recover
    multiple uncorrelated sources and collapses when they are correlated; the distributed
    inverses (BTD-B included) are correlation-robust but do not lead on raw recall.
    """
    methods = METHOD_ORDER
    conds = ["uncorrelated", "correlated"]
    data = {c: {m: [] for m in methods} for c in conds}
    for corr, cond in [(False, "uncorrelated"), (True, "correlated")]:
        for seed in seeds:
            M, true_idx, _, _ = simulate(L, pos, snr_db=snr, correlated=corr, seed=seed)
            maps, mdl = all_methods(L, M, pos)
            for m in methods:
                data[cond][m].append(
                    mt.n_sources_recovered_topk(maps[m], true_idx, pos))
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(methods)); w = 0.38
    for off, cond, hatch in [(-w/2, "uncorrelated", ""), (w/2, "correlated", "//")]:
        vals = [np.mean(data[cond][m]) for m in methods]
        err = [np.std(data[cond][m]) for m in methods]
        ax.bar(x + off, vals, w, yerr=err, capsize=3, hatch=hatch,
               color=[COLORS[m] for m in methods], edgecolor="k", linewidth=0.5,
               alpha=0.85 if not hatch else 0.6)
    ax.axhline(3, color="0.4", ls=":", lw=1, label="all 3 sources")
    ax.set_xticks(x); ax.set_xticklabels(methods, rotation=20, fontsize=9)
    ax.set_ylabel("true sources recovered (of 3)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="0.7", label="uncorrelated"),
                       Patch(facecolor="0.7", hatch="//", label="correlated")],
              fontsize=8, loc="upper right")
    ax.set_title(f"Multi-source recovery (SNR={snr} dB, {len(seeds)} sims, "
                 f"fair top-K metric)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig7_recovery.png", dpi=150)
    plt.close(fig)
    with open(f"{RES}/metrics_recovery.csv", "w") as fh:
        fh.write("condition,method,nrec_mean,nrec_sd\n")
        for cond in conds:
            for m in methods:
                fh.write(f"{cond},{m},{np.mean(data[cond][m])},{np.std(data[cond][m])}\n")
    return data


def fig_block_topomaps(mdl, info):
    import mne
    blocks = mdl.blocks_
    n = len(blocks)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.2))
    if n == 1:
        axes = [axes]
    for i, blk in enumerate(blocks):
        topo = (mdl.L @ blk["G"][:, 0])           # C-vector scalp signature
        mne.viz.plot_topomap(topo, info, axes=axes[i], show=False,
                             cmap="RdBu_r", contours=4)
        axes[i].set_title(f"block {i+1}", fontsize=10)
    fig.suptitle("BTD block spatial signatures (scalp topographies)", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig6_block_topomaps.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(forward="sphere", spacing="oct5"):
    global FIGS, RES
    if forward == "bem":
        FIGS = os.path.join(FIG_DIR, "bem")
        RES = os.path.join(RESULTS_DIR, "bem")
        os.makedirs(FIGS, exist_ok=True); os.makedirs(RES, exist_ok=True)
        print(f">> building lead field (fsaverage 3-layer BEM, spacing={spacing})...")
        L, pos, ch, info = build_leadfield_bem(spacing=spacing)
    else:
        print(">> building lead field (MNE sphere model)...")
        L, pos, ch, info = build_leadfield()
    print(f"   L = {L.shape}  (C x N),  {pos.shape[0]} candidate sources")

    seeds = list(range(8))
    print(">> reference simulation (SNR = 0 dB, 3 active sources, 40 trials)...")
    # representative single run (seed 1) drives the per-example figures
    M, true_idx, S_true, sim = simulate(L, pos, snr_db=0.0, seed=1)
    maps, mdl = all_methods(L, M, pos)
    print(f"   BTD extracted {len(mdl.blocks_)} blocks, "
          f"cumulative fit {np.round(mdl.fit_ratio_, 3)}")

    # ---- main metrics table: mean +/- sd over all seeds (not a single draw)
    metric_keys = ["dle", "auc", "dispersion", "sparsity"]
    acc = {m: {k: [] for k in metric_keys} for m in METHOD_ORDER}
    for seed in seeds:
        Ms, ti, _, _ = simulate(L, pos, snr_db=0.0, seed=seed)
        mp, _ = all_methods(L, Ms, pos)
        for name in METHOD_ORDER:
            s = mt.summarize(name, mp[name], ti, pos)
            for k in metric_keys:
                acc[name][k].append(s[k])
    hdr = ["method"] + [f"{k}_{stat}" for k in metric_keys for stat in ("mean", "sd")]
    print("\n   reference table (mean +/- sd over %d seeds):" % len(seeds))
    print("   " + " ".join(f"{k:>12s}" for k in ["method"] + metric_keys))
    with open(f"{RES}/metrics_main.csv", "w") as fh:
        fh.write(",".join(hdr) + "\n")
        for name in METHOD_ORDER:
            means = {k: np.nanmean(acc[name][k]) for k in metric_keys}
            sds = {k: np.nanstd(acc[name][k]) for k in metric_keys}
            print("   " + f"{name:>12s} " +
                  " ".join(f"{means[k]:>5.1f}+/-{sds[k]:<4.1f}" if k != "auc"
                           else f"{means[k]:>5.2f}+/-{sds[k]:<4.2f}" for k in metric_keys))
            fh.write(name + "," + ",".join(f"{means[k]},{sds[k]}"
                                           for k in metric_keys) + "\n")

    # ---- figures
    print("\n>> figures...")
    fig_setup(L, pos, ch, sim, M);                 print("   fig1 setup")
    fig_maps(pos, maps, true_idx);                 print("   fig2 source maps")
    fig_timecourses(mdl, sim, pos, true_idx);      print("   fig3 time courses")
    snrs = [-10, -5, 0, 5, 10]
    fig_snr_sweep(L, pos, snrs, seeds);            print("   fig4 SNR sweep")
    fig_correlated(L, pos, seeds);                 print("   fig5 correlated stress test")
    fig_recovery(L, pos, seeds);                   print("   fig7 multi-source recovery")
    fig_maps_corr(L, pos);                         print("   fig8 maps uncorr vs corr")
    try:
        fig_block_topomaps(mdl, info);             print("   fig6 block topomaps")
    except Exception as e:
        print(f"   fig6 skipped ({e})")

    print(f"\nDone. Figures in {FIGS}, table in {RES}/metrics_main.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", choices=["sphere", "bem"], default="sphere",
                    help="head model: analytic sphere (default) or fsaverage 3-layer BEM")
    ap.add_argument("--spacing", default="oct5",
                    help="BEM cortical source-space spacing (oct5/oct6/ico4)")
    a = ap.parse_args()
    main(forward=a.forward, spacing=a.spacing)
