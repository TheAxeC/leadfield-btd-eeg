"""Single entry point: rebuild every result and figure for the paper.

Run from this directory:
    python paper.py

Runs all drivers in dependency order, writing CSVs to results/ and figures to results/figs (+ results/bem,
results/real). The sphere headline and the New York head step run offline; the BEM and real-data steps
download the open fsaverage (~0.4 GB) and MNE sample (~1.6 GB) datasets via MNE to ~/data/mne on first use.
Copy the figures the manuscript uses from results/figs into the manuscript figures dir before rebuilding.
"""
import subprocess
import sys

STEPS = [
    ("main sim sweep (sphere): Table 1 + correlated stress + fair recovery + figs", ["-m", "experiments.run_pipeline", "--forward", "sphere"]),
    ("main sim sweep (BEM, fsaverage)", ["-m", "experiments.run_pipeline", "--forward", "bem"]),
    ("realistic brain-noise table + Wilcoxon (sphere): the headline focality numbers", ["-m", "experiments.run_paper_sim", "--forward", "sphere", "--seeds", "8"]),
    ("realistic brain-noise table (BEM): eLORETA more focal", ["-m", "experiments.run_paper_sim", "--forward", "bem", "--seeds", "8"]),
    ("phase-locked-only boundary (0.16 vs 0.85)", ["-m", "experiments.run_nonphaselocked", "--seeds", "8"]),
    ("New York head setup-dependence (from the committed .npz)", ["-m", "experiments.run_nyhead"]),
    ("real evoked EEG (MNE sample): retinotopic contralateral check", ["-m", "experiments.run_real"]),
]


def main():
    for label, args in STEPS:
        print(f"\n== {label} ==", flush=True)
        subprocess.run([sys.executable, *args], check=True)
    print("\nDONE -> results/. Copy the manuscript figures from results/figs into the manuscript figures dir.")


if __name__ == "__main__":
    main()
