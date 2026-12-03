"""
Real-data demonstration of lead-field-constrained BTD (flavor B) on the open MNE
`sample` auditory/visual evoked EEG, benchmarked against MNE / sLORETA / eLORETA / LCMV.

There is no ground-truth dipole, so the check is anatomical: the auditory paradigm
should localize to superior-temporal (auditory) cortex, the visual one to occipital
cortex. We report, per method, the Desikan-Killiany label of the peak source -- the
real-data analogue of the simulation's `true_idx`.

Outputs (./figs/real, ./results/real; real_contralateral.png/.pdf is also written):
  real_source_maps.png   glass-brain source maps per method (top + side views)
  real_block_topomaps.png BTD block scalp signatures
  real_block_timecourses.png/.pdf BTD block temporal signatures over the epoch
  peak_labels.csv        peak-source anatomical label + coords per method

Run:  python3 run_real.py [--condition auditory/left] [--spacing oct5]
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

from core.realdata import load_sample_eeg_tensor
from experiments.run_pipeline import all_methods, METHOD_ORDER, COLORS, _glass_scatter
from core.btd_inverse import LeadfieldBTD
from core import baselines as bl
from core import metrics as mt
from core.figio import save_figure

FIGS = os.path.join(FIG_DIR, "real")
RES = os.path.join(RESULTS_DIR, "real")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def peak_label(pmap, meta):
    """Anatomical (aparc) label + position of the strongest source in a power map."""
    import mne
    i = int(np.argmax(pmap))
    hemi = "lh" if meta["src_hemi"][i] == 0 else "rh"
    vert = int(meta["src_vertno"][i])
    labels = mne.read_labels_from_annot(meta["subject"], "aparc", hemi,
                                        subjects_dir=meta["subjects_dir"],
                                        verbose=False)
    name = "unknown"
    for lab in labels:
        if vert in lab.vertices:
            name = lab.name
            break
    return i, hemi, name


def fig_source_maps(pos, maps, meta):
    """Glass-brain source maps per method (no true marker; peak label annotated)."""
    n = len(METHOD_ORDER)
    fig, axes = plt.subplots(2, n, figsize=(3.0 * n, 6.4))
    empty = np.array([], int)
    for j, name in enumerate(METHOD_ORDER):
        i, hemi, lab = peak_label(maps[name], meta)
        _glass_scatter(axes[0, j], pos, maps[name], empty,
                       f"{name}\npeak: {hemi} {lab}", view="top")
        sc = _glass_scatter(axes[1, j], pos, maps[name], empty, "", view="side")
        # mark each method's own peak
        for ax, comp in ((axes[0, j], 1), (axes[1, j], 2)):
            ax.scatter(pos[i, 0], pos[i, comp], marker="+", s=120,
                       c="lime", linewidths=2)
    axes[0, 0].set_ylabel("top view", fontsize=10)
    axes[1, 0].set_ylabel("side view", fontsize=10)
    fig.colorbar(sc, ax=axes, fraction=0.012, pad=0.01, label="normalised power")
    fig.suptitle(f"Real evoked EEG - {meta['condition']}  "
                 f"({meta['n_trials']} trials);  expect {meta['expected']}",
                 fontsize=12)
    fig.savefig(f"{FIGS}/real_source_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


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
        topo = (mdl.L @ blk["G"][:, 0])
        mne.viz.plot_topomap(topo, info, axes=axes[i], show=False,
                             cmap="RdBu_r", contours=4)
        axes[i].set_title(f"block {i+1}", fontsize=10)
    fig.suptitle("BTD block spatial signatures (real EEG, scalp topographies)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/real_block_topomaps.png", dpi=150)
    plt.close(fig)


def fig_block_timecourses(mdl, meta):
    """Drawn at its print size: 4.25 inch wide (0.85 of the 5.0 inch text width), all lettering 6.5 pt."""
    t = meta["times"]
    tcs = mdl.block_time_courses()
    n = len(tcs)
    if n == 0:
        return
    fs = 6.5
    fig, ax = plt.subplots(figsize=(4.25, 2.063))
    for b, tc in enumerate(tcs):
        s = tc / (np.abs(tc).max() + 1e-12)
        ax.plot(t * 1000, s, lw=1.0, label=f"block {b+1}")
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.axvspan(80, 120, color="0.85", zorder=0,
               label="~N1/P1 window")
    ax.set_xlabel("time (ms)", fontsize=fs); ax.set_ylabel("normalised amplitude", fontsize=fs)
    ax.tick_params(labelsize=fs)
    ax.legend(fontsize=fs)
    fig.tight_layout(pad=0.4)
    save_figure(fig, f"{FIGS}/real_block_timecourses.png", dpi=300)
    plt.close(fig)


def fig_contralateral(spacing="oct5", group_trials=6):
    """Both visual hemifields side by side: BTD-B should localize to the OCCIPITAL
    cortex CONTRALATERAL to the stimulated field (left field -> rh, right field -> lh).
    This retinotopic flip is the strongest ground-truth-free check available on real
    data, and it needs no simulation."""
    conds = ["visual/left", "visual/right"]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.0))
    for col, cond in enumerate(conds):
        M, L, pos, ch, info, meta = load_sample_eeg_tensor(
            condition=cond, spacing=spacing, group_trials=group_trials)
        mdl = LeadfieldBTD(L, n_blocks=3, block_rank=2, sparsity=0.15).fit(M)
        pmap = mdl.source_power()
        i, hemi, lab = peak_label(pmap, meta)
        want = "rh" if meta["hemi"] == "left" else "lh"
        ok = (hemi == want) and ("occipital" in lab or "cuneus" in lab)
        empty = np.array([], int)
        _glass_scatter(axes[0, col], pos, pmap, empty,
                       f"{cond}\npeak: {hemi} {lab.replace('-' + hemi, '')}"
                       f" [{'contra ok' if ok else 'miss'}]", view="top")
        sc = _glass_scatter(axes[1, col], pos, pmap, empty, "", view="side")
        for ax, comp in ((axes[0, col], 1), (axes[1, col], 2)):
            ax.scatter(pos[i, 0], pos[i, comp], marker="+", s=130,
                       c="lime", linewidths=2.4)
    axes[0, 0].set_ylabel("top view", fontsize=10)
    axes[1, 0].set_ylabel("side view", fontsize=10)
    fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02, label="normalised power")
    save_figure(fig, f"{FIGS}/real_contralateral.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("   real_contralateral")


def main(condition="auditory/left", spacing="oct5", max_trials=None,
         group_trials=6):
    print(f">> loading real sample EEG tensor - {condition} "
          f"(sub-average groups of {group_trials}) ...")
    M, L, pos, ch, info, meta = load_sample_eeg_tensor(
        condition=condition, spacing=spacing, max_trials=max_trials,
        group_trials=group_trials)
    print(f"   M = {M.shape} (C x T x K), L = {L.shape}, "
          f"{meta['n_trials']} super-trials")

    print(">> inverting (BTD-B + baselines) ...")
    maps, mdl = all_methods(L, M, pos)
    print(f"   BTD extracted {len(mdl.blocks_)} blocks, "
          f"cumulative fit {np.round(mdl.fit_ratio_, 3)}")
    auto = LeadfieldBTD(L, n_blocks="auto", block_rank=2, sparsity=0.15).fit(M)
    print(f"   automatic block selection -> R* = {len(auto.blocks_)} "
          f"(fit {np.round(auto.fit_ratio_, 3)})")

    # ---- peak anatomical labels (the real-data 'ground-truth' check)
    hdr = ["method", "peak_hemi", "peak_label", "x_mm", "y_mm", "z_mm"]
    rows = []
    print(f"\n   expected: {meta['expected']}")
    print("   " + " ".join(f"{h:>12s}" for h in hdr))
    for name in METHOD_ORDER:
        i, hemi, lab = peak_label(maps[name], meta)
        x, y, z = pos[i].round(1)
        rows.append([name, hemi, lab, x, y, z])
        print(f"   {name:>12s} {hemi:>12s} {lab:>22s} "
              f"{x:>7.1f} {y:>7.1f} {z:>7.1f}")
    with open(f"{RES}/peak_labels.csv", "w") as fh:
        fh.write(",".join(hdr) + "\n")
        for r in rows:
            fh.write(",".join(str(v) for v in r) + "\n")

    # ---- visual conditions have a hard anatomical check: retinotopic cortex is
    # contralateral and occipital, so the peak should be occipital in the OPPOSITE
    # hemisphere to the stimulated visual field.
    if meta["is_visual"]:
        want_hemi = "rh" if meta["hemi"] == "left" else "lh"
        btd_hemi, btd_lab = rows[0][1], rows[0][2]
        ok = (btd_hemi == want_hemi) and ("occipital" in btd_lab or "cuneus" in btd_lab)
        print(f"\n   contralateral check: expect occipital/{want_hemi}; "
              f"BTD-B -> {btd_lab} [{'PASS' if ok else 'miss'}]")

    print("\n>> figures ...")
    fig_source_maps(pos, maps, meta);       print("   real_source_maps")
    fig_block_timecourses(mdl, meta);       print("   real_block_timecourses")
    try:
        fig_block_topomaps(mdl, info);      print("   real_block_topomaps")
    except Exception as e:
        print(f"   topomaps skipped ({e})")
    if meta["is_visual"]:
        fig_contralateral(spacing=spacing, group_trials=group_trials)
    print(f"\nDone. Figures in {FIGS}, labels in {RES}/peak_labels.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="visual/right",
                    help="auditory/left | auditory/right | visual/left | visual/right")
    ap.add_argument("--spacing", default="oct5")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--group-trials", type=int, default=6,
                    help="sub-average single trials in groups of this size (1 = off)")
    a = ap.parse_args()
    main(condition=a.condition, spacing=a.spacing, max_trials=a.max_trials,
         group_trials=a.group_trials)
