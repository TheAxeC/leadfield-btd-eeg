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
# The hub keeps ALL local data under ~/data, so point MNE's downloader (fsaverage, sample) there
# instead of its own ~/mne_data default. setdefault, so an explicit MNE_DATA still wins.
MNE_DATA_DIR = os.environ.setdefault("MNE_DATA", str(Path.home() / "data" / "mne"))
# A key in ~/.mne/mne-python.json outranks MNE_DATA, so the sample dataset path is set explicitly as well.
os.environ.setdefault("MNE_DATASETS_SAMPLE_PATH", MNE_DATA_DIR)
NY_DIR = str(Path.home() / "data" / "nyhead")         # raw NY head model (not shipped; see nyhead.py)
