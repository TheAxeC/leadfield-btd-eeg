"""Path anchors for the BTD-EEG pipeline (resolve from this file; run drivers as `python -m experiments.<name>` from code/)."""
import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]          # core/ -> code/ -> project root
_CODE = Path(__file__).resolve().parents[1]          # core/ -> code/
ROOT = str(_ROOT)
DATA_DIR = str(_CODE / "data")                       # committed inputs (ny_leadfield.npz)
RESULTS_DIR = str(_CODE / "results")                 # generated CSVs (inside code/; regenerable, deposit-excluded)
FIG_DIR = str(_CODE / "results" / "figs")            # generated figures (inside code/)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
