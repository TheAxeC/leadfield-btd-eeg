"""
Loader for the New York Head model (`sa_nyhead.mat`, Huang, Parra & Haufe 2016), the
realistic standardized volume conductor model used by the Sparse eLORETA study. Provides
a genuine deep-source volume grid where close/deep configurations are unresolvable.

The .mat is MATLAB v7.3 (HDF5); we read it with h5py. Field names are discovered at
runtime (see `inspect`). We extract a fixed-(surface-normal)-orientation lead field on a
downsampled cortex, plus source positions (mm) and electrode info, matching the usual
pipeline interface (L, pos, ch_pos).
"""
import os
from core.paths import ROOT, DATA_DIR, RESULTS_DIR, FIG_DIR
import numpy as np

NY_PATH = os.path.expanduser("~/mne_data/nyhead/sa_nyhead.mat")   # 711 MB raw model
# Cached derived lead field travels with the repo; the raw .mat does not need to.
NY_LF_LOCAL = os.path.join(DATA_DIR, "ny_leadfield.npz")
NY_LF_HOME = os.path.expanduser("~/mne_data/nyhead/ny_leadfield.npz")
NY_URL = "https://www.parralab.org/nyhead/sa_nyhead.mat"


def inspect(path=NY_PATH, max_depth=3):
    """Print the HDF5 tree (groups/datasets + shapes) to locate leadfield & cortex."""
    import h5py
    with h5py.File(path, "r") as f:
        def walk(g, prefix="", depth=0):
            for k in g.keys():
                item = g[k]
                if isinstance(item, h5py.Dataset):
                    print(f"{prefix}{k}: dataset {item.shape} {item.dtype}")
                else:
                    print(f"{prefix}{k}/  (group)")
                    if depth < max_depth:
                        walk(item, prefix + "  ", depth + 1)
        walk(f)


def _deref_str(f, ref):
    """Decode a MATLAB char array (stored as uint16) into a python str."""
    import h5py
    obj = f[ref] if isinstance(ref, h5py.Reference) else ref
    arr = np.array(obj).ravel()
    return "".join(chr(int(c)) for c in arr if c != 0)


def build_ny_leadfield(montage_10_10=True):
    """
    Extract the fixed-(surface-normal)-orientation lead field on the 2004-dipole cortex
    from the raw `sa_nyhead.mat`. Returns (L (C,N), pos (N,3) mm, ch_pos (C,3), labels).
    Used by the Sparse eLORETA study; needs the 711 MB raw model (see `NY_PATH`/`NY_URL`).
    """
    import h5py
    with h5py.File(NY_PATH, "r") as f:
        sa = f["sa"]
        labs = [_deref_str(f, sa["clab_electrodes"][i, 0]) for i in range(231)]
        keep = ([i for i, l in enumerate(labs) if not l.endswith("h")]
                if montage_10_10 else list(range(231)))     # 10-10 subset (drop 10-5 'h')
        Lfull = np.array(sa["cortex75K"]["V_fem_normal"]).T  # (231, 74382) surface-normal
        vc = np.array(sa["cortex75K"]["vc"]).T               # (74382, 3) mm
        idx = np.array(sa["cortex2K"]["in_from_cortex75K"]).ravel().astype(int) - 1
        L = Lfull[np.ix_(keep, idx)]                          # (C, 2004)
        pos = vc[idx]
        ch = np.array(sa["locs_3D"])[:3, keep].T
        labels = [labs[i] for i in keep]
    return L, pos, ch, labels


def load_ny_leadfield():
    """
    Return the New York head lead field (L, pos, ch_pos, labels), preferring the cached
    `.npz` that ships with the repo (so it travels when the directory is moved), then the
    home cache, and finally extracting from the raw `.mat` and caching the result.
    """
    for cache in (NY_LF_LOCAL, NY_LF_HOME):
        if os.path.exists(cache):
            d = np.load(cache, allow_pickle=True)
            return d["L"], d["pos"], d["ch"], list(d["labs"])
    if not os.path.exists(NY_PATH):
        raise FileNotFoundError(
            f"New York head model not found. Download it (~711 MB) to {NY_PATH}:\n"
            f"  curl -L -o {NY_PATH} {NY_URL}")
    L, pos, ch, labels = build_ny_leadfield()
    os.makedirs(os.path.dirname(NY_LF_LOCAL), exist_ok=True)
    np.savez(NY_LF_LOCAL, L=L, pos=pos, ch=ch, labs=labels)
    return L, pos, ch, labels


if __name__ == "__main__":
    import sys
    if not os.path.exists(NY_PATH):
        print("not downloaded yet:", NY_PATH); sys.exit(1)
    print(f"=== structure of {NY_PATH} ({os.path.getsize(NY_PATH)/1e6:.0f} MB) ===")
    inspect()
