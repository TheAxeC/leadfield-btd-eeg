"""Graphical abstract for the journal submission: 130 mm x 60 mm, landscape.

Three elements from left to right:
  1. the multi-trial EEG tensor (channels x time x trials), drawn schematically with the dimensions of the
     simulation: the channel count of the 64-channel sphere lead field (core.leadfield) and the time samples
     and trials of results/paper_sim_blocks.npz,
  2. one representative recovered block, read from results/paper_sim_blocks.npz (written by
     experiments.run_paper_sim --forward sphere: the incoherent-pink brain-noise simulation, 3 sources,
     seeds 0 to 7, BTD-B with 3 blocks of rank 2): its cortical source map, its time course and its trial
     loading. The block is chosen by a fixed rule over all 24 blocks (8 seeds x 3 blocks):
       - the block's peak source is matched to the nearest true source of its seed,
       - its time course is the block's temporal factor at its peak source, B @ G[peak] (the quantity the
         manuscript's time-course correlation scores), and its correlation is the absolute Pearson
         correlation with the matched true time course,
       - among blocks with correlation >= 0.90 the one with the smallest localisation error (peak to matched
         true source, mm) is drawn; ties in the error are broken by the higher correlation.
     The script stops if no block has correlation >= 0.90. The sign of the drawn block is set so its time
     course correlates positively with the true one (time course and trial loading flip together),
  3. the spatial dispersion of BTD-B and eLORETA (mm, lower is more focal), read from
     results/metrics_paper_sim.csv (rows noise == pink, column dispersion_mean) with the Wilcoxon p of the
     pair from results/stats_paper_sim.csv.

The only figures printed in the image are those two dispersions (one decimal), the p value (three decimals)
and the tensor dimensions. The script stops if BTD-B is not the lowest dispersion among BTD-B, MNE, sLORETA
and eLORETA in the pink rows, because the headline text is "most focal of the classical distributed inverses
on the 64-channel sphere".

Writes Graphical_Abstract_Faes.tif (RGB, 600 dpi) and Graphical_Abstract_Faes.pdf (vector, fonts embedded)
into $BTD_FIGURES_DIR if set, else <project>/admin/submission/figures/ (the parent of code/).

Run from code/:  python -m experiments.graphical_abstract
"""
import os
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np, pandas as pd

from core.figio import save_tiff
from core.leadfield import build_leadfield
from core.paths import RESULTS_DIR

NAME = "Graphical_Abstract_Faes"
FIGURES_DIR = Path(os.environ.get("BTD_FIGURES_DIR") or
                   Path(RESULTS_DIR).parent.parent / "admin" / "submission" / "figures")
TIFF_DPI = 600
MM = 25.4
W_MM, H_MM = 130.0, 60.0           # journal size at 100 percent; 13 cm wide
PT = 6.5                           # smallest lettering, points at final size
BTD_COLOR = "#d1495b"              # the BTD-B colour of the source-map figures
BASE_COLOR = "#5f6773"             # eLORETA bar and text
INK = "#1a1a1a"
GRID = "#9aa0a8"
CLASSICAL = ["MNE", "sLORETA", "eLORETA"]


def choose_font():
    """Return 'Arial' or 'Helvetica', whichever matplotlib can load; raise if neither."""
    for name in ("Arial", "Helvetica"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError("Neither Arial nor Helvetica is installed; install one before exporting journal figures")


def rc(font_name, size=PT):
    return {"font.family": "sans-serif", "font.sans-serif": [font_name], "font.size": size,
            "axes.labelsize": size, "xtick.labelsize": size, "ytick.labelsize": size,
            "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
            "savefig.facecolor": "white"}


def headline_numbers():
    """(BTD-B dispersion, eLORETA dispersion, Wilcoxon p) from the pink rows of the paper-sim CSVs."""
    df = pd.read_csv(Path(RESULTS_DIR) / "metrics_paper_sim.csv")
    d = df[df.noise == "pink"].set_index("method")["dispersion_mean"]
    others = d[CLASSICAL]
    if not d["BTD-B"] < others.min():
        raise RuntimeError(f"BTD-B dispersion {d['BTD-B']:.2f} mm is not below the classical inverses "
                           f"({others.round(2).to_dict()}); the headline text does not hold")
    st = pd.read_csv(Path(RESULTS_DIR) / "stats_paper_sim.csv")
    row = st[(st.noise == "pink") & (st.method_a == "BTD-B") & (st.method_b == "eLORETA")]
    return float(d["BTD-B"]), float(d["eLORETA"]), float(row.wilcoxon_p.iloc[0])


MIN_CORR = 0.90


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def representative_block():
    """Dict with the chosen block's map, time course, trial loading, positions and selection figures."""
    z = np.load(Path(RESULTS_DIR) / "paper_sim_blocks.npz")
    pos, true_idx, base_tc, G, B, c = z["pos"], z["true_idx"], z["base_tc"], z["G"], z["B"], z["c"]
    cands = []
    for seed in range(G.shape[0]):
        for r in range(G.shape[1]):
            m = np.linalg.norm(G[seed, r], axis=1)
            peak = int(np.argmax(m))
            err = [float(np.linalg.norm(pos[peak] - pos[j])) for j in true_idx[seed]]
            src = int(np.argmin(err))
            tc = B[seed, r] @ G[seed, r][peak]
            cands.append(dict(seed=seed, block=r, source=src, err=err[src], corr=abs(_corr(tc, base_tc[seed, src]))))
    ok = [d for d in cands if d["corr"] >= MIN_CORR]
    if not ok:
        raise RuntimeError(f"no block of {len(cands)} has time-course correlation >= {MIN_CORR}; the panel cannot be drawn")
    best = min(ok, key=lambda d: (round(d["err"], 6), -d["corr"]))
    seed, r, src = best["seed"], best["block"], best["source"]
    m = np.linalg.norm(G[seed, r], axis=1)
    peak = int(np.argmax(m))
    tc, load = B[seed, r] @ G[seed, r][peak], c[seed, r]
    gt = base_tc[seed, src]
    sign = 1.0 if _corr(tc, gt) >= 0 else -1.0
    tc, load = sign * tc, sign * load
    return dict(pos=pos, map=m / m.max(), true_idx=int(true_idx[seed, src]), t=z["t"], tc=tc / np.abs(tc).max(),
                c=load, n_time=len(tc), n_trials=len(load), n_candidates=len(cands), n_qualifying=len(ok), **best)


def ax_mm(fig, x, y, w, h):
    """Axes at x, y (from the top-left corner), width w, height h, all in millimetres."""
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def style_axis(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.4); ax.spines[s].set_color(INK)
    ax.tick_params(length=1.5, width=0.4, pad=1, labelsize=PT)


def draw_tensor(bg, n_ch, n_t, n_k):
    """Schematic channels x time x trials block: trial slices stacked back to front."""
    x0, y0, w, h = 5.0, 22.0, 17.0, 17.0       # front slice, top-left corner
    dx, dy, n = 1.5, -1.2, 6                  # offset of each slice behind the front one, number of slices drawn
    for k in range(n - 1, -1, -1):
        bg.add_patch(mpatches.Rectangle((x0 + k * dx, y0 + k * dy), w, h, fc="white", ec=GRID if k else INK,
                                        lw=0.4 if k else 0.6, zorder=10 - k))
    for g in np.linspace(0.2, 0.8, 4):
        bg.plot([x0 + g * w] * 2, [y0, y0 + h], color=GRID, lw=0.3, zorder=11)
        bg.plot([x0, x0 + w], [y0 + g * h] * 2, color=GRID, lw=0.3, zorder=11)
    tt = np.linspace(0, 1, 60)
    for g, f, ph in ((0.35, 3.0, 0.0), (0.65, 2.0, 1.0)):
        bg.plot(x0 + tt * w, y0 + g * h - 2.2 * np.exp(-((tt - 0.5) ** 2) / 0.05) * np.sin(2 * np.pi * f * tt + ph),
                color=BTD_COLOR, lw=0.6, zorder=12)
    bg.text(x0 - 1.3, y0 + h / 2, f"{n_ch} channels", rotation=90, ha="right", va="center", fontsize=PT, color=INK)
    bg.text(x0 + w / 2, y0 + h + 1.4, f"{n_t} time samples", ha="center", va="top", fontsize=PT, color=INK)
    bg.annotate("", xy=(x0 + w + (n - 1) * dx + 1.0, y0 + (n - 1) * dy - 0.4), xytext=(x0 + w + 1.0, y0 - 0.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=4))
    bg.text(x0 + w + (n - 1) * dx + 0.6, y0 + (n - 1) * dy - 1.2, f"{n_k} trials", ha="center", va="bottom",
            fontsize=PT, color=INK)


def draw_block(fig, blk):
    """Source map (top view), time course and trial loading of one block."""
    ax = ax_mm(fig, 47.5, 8.0, 32.0, 28.0)
    pos, p = blk["pos"], blk["map"]
    ax.scatter(pos[:, 0], pos[:, 1], c="0.88", s=2.2, linewidths=0)
    o = np.argsort(p)
    ax.scatter(pos[o, 0], pos[o, 1], c=p[o], s=2.2 + 22 * p[o], cmap="hot_r", vmin=0, vmax=1, linewidths=0)
    ax.scatter(pos[blk["true_idx"], 0], pos[blk["true_idx"], 1], marker="x", s=14, c="blue", linewidths=0.8)
    ax.set_aspect("equal"); ax.axis("off")

    ax = ax_mm(fig, 41.5, 41.5, 20.0, 8.0)
    ax.plot(blk["t"], blk["tc"], color=BTD_COLOR, lw=0.9)
    ax.set_xlim(blk["t"][0], blk["t"][-1]); ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([]); ax.set_xticks([0, round(blk["t"][-1], 1)]); ax.set_xticklabels(["0", f"{blk['t'][-1]:.1f} s"])
    ax.spines["left"].set_visible(False)
    style_axis(ax); ax.spines["left"].set_visible(False)

    ax = ax_mm(fig, 66.5, 41.5, 20.0, 8.0)
    ax.bar(np.arange(1, blk["n_trials"] + 1), blk["c"], width=0.8, color=BTD_COLOR, lw=0)
    ax.set_xlim(0.2, blk["n_trials"] + 0.8)
    ax.set_yticks([]); ax.set_xticks([1, blk["n_trials"]])
    style_axis(ax); ax.spines["left"].set_visible(False)
    ax.axhline(0, color=INK, lw=0.4)


def draw_numbers(fig, btd, elo):
    ax = ax_mm(fig, 95.0, 8.5, 31.0, 17.0)
    for i, (name, v, col) in enumerate((("BTD-B", btd, BTD_COLOR), ("eLORETA", elo, BASE_COLOR))):
        y = 1.6 * (1 - i)
        ax.barh(y, v, height=0.55, color=col, lw=0)
        ax.text(0.4, y + 0.38, name, ha="left", va="bottom", fontsize=PT, color=col, weight="bold")
        ax.text(v + 0.5, y, f"{v:.1f} mm", ha="left", va="center", fontsize=PT, color=col, weight="bold")
    ax.set_xlim(0, elo * 1.42); ax.set_ylim(-0.4, 2.45); ax.axis("off")
    ax.plot([0, 0], [-0.4, 2.0], color=INK, lw=0.5)


def draw():
    btd, elo, p = headline_numbers()
    blk = representative_block()
    n_ch = build_leadfield()[0].shape[0]
    fig = plt.figure(figsize=(W_MM / MM, H_MM / MM), dpi=TIFF_DPI, facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W_MM); bg.set_ylim(H_MM, 0); bg.axis("off")

    for x, s in ((20.0, "Multi-trial EEG"), (63.5, "One recovered block"), (110.5, "Focality")):
        bg.text(x, 3.8, s, ha="center", va="center", fontsize=PT + 1, weight="bold", color=INK)
    draw_tensor(bg, n_ch, blk["n_time"], blk["n_trials"])
    draw_block(fig, blk)
    bg.text(63.5, 37.0, "cortical source map (x: true source)", ha="center", va="center", fontsize=PT, color=INK)
    bg.text(51.5, 53.2, "time course", ha="center", va="center", fontsize=PT, color=INK)
    bg.text(76.5, 53.2, "trial loading", ha="center", va="center", fontsize=PT, color=INK)
    draw_numbers(fig, btd, elo)
    bg.text(110.5, 29.0, "spatial spread, lower is more focal", ha="center", va="center", fontsize=PT, color=INK)
    for i, s in enumerate(("most focal of the classical", "distributed inverses on the", "64-channel sphere")):
        bg.text(110.5, 34.0 + 3.6 * i, s, ha="center", va="center", fontsize=PT + 1, weight="bold", color=INK)
    bg.text(110.5, 49.0, f"simulated, Wilcoxon p = {p:.3f}", ha="center", va="center", fontsize=PT, color=INK)
    bg.text(110.5, 52.2, "BTD-B vs eLORETA", ha="center", va="center", fontsize=PT, color=INK)
    for x in (39.5, 88.5):
        bg.add_patch(mpatches.FancyArrowPatch((x - 1.6, 31.0), (x + 1.6, 31.0), arrowstyle="-|>", mutation_scale=5,
                                              lw=0.7, color=GRID, shrinkA=0, shrinkB=0))
    return fig, btd, elo, p, blk, n_ch


def main():
    font_name = choose_font()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(rc(font_name)):
        fig, btd, elo, p, blk, n_ch = draw()
        fig.savefig(FIGURES_DIR / f"{NAME}.pdf", format="pdf", facecolor="white")
        w, h = save_tiff(fig, FIGURES_DIR / f"{NAME}.tif", dpi=TIFF_DPI)
    plt.close(fig)
    print(f"font: {font_name}")
    print(f"tensor: {n_ch} channels x {blk['n_time']} time samples x {blk['n_trials']} trials")
    print(f"chosen block: seed {blk['seed']}, block {blk['block'] + 1}, matched true source {blk['source'] + 1}, "
          f"localisation error {blk['err']:.1f} mm, time-course correlation {blk['corr']:.3f} "
          f"({blk['n_qualifying']} of {blk['n_candidates']} blocks have correlation >= {MIN_CORR})")
    print(f"pink noise, dispersion: BTD-B {btd:.2f} mm, eLORETA {elo:.2f} mm, Wilcoxon p = {p:.4f}")
    print(f"wrote {NAME}.tif ({w} x {h} px = {w / TIFF_DPI * MM:.1f} x {h / TIFF_DPI * MM:.1f} mm at {TIFF_DPI} dpi) and {NAME}.pdf")


if __name__ == "__main__":
    main()
