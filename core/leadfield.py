"""
Open, fully reproducible EEG lead field via MNE-Python's analytic sphere head model.

No subject MRI or large dataset download is required: we fit a sphere to a standard
electrode montage, lay a regular volume grid of candidate dipoles inside it, build the
analytic EEG forward solution, and reduce the free-orientation gain to a single
radial-orientation column per location.

This mirrors the *role* of the lead field in the Sparse eLORETA paper (which used the
Cuban Brain Mapping Project / New York head models). To reproduce the paper exactly,
swap `build_leadfield` for a loader of those head models -- everything downstream
(simulation, solver, baselines, metrics) only needs `L (C,N)` and `pos (N,3) in mm`.
"""

import numpy as np
from core.paths import MNE_DATA_DIR  # noqa: F401  (sets MNE_DATA before mne downloads anything)


def build_leadfield(montage="biosemi64", grid_mm=16.0, mindist_mm=12.0, verbose=False):
    """
    Returns
    -------
    L      : (C, N) fixed-(radial)-orientation lead field
    pos    : (N, 3) source positions in millimetres
    ch_pos : (C, 3) electrode positions in millimetres
    info   : mne.Info (for plotting / topomaps)
    """
    import mne
    mne.set_log_level("WARNING" if verbose else "ERROR")

    mont = mne.channels.make_standard_montage(montage)
    info = mne.create_info(mont.ch_names, sfreq=200.0, ch_types="eeg")
    info.set_montage(mont)

    sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=info)
    src = mne.setup_volume_source_space(
        pos=grid_mm, sphere=sphere, mindist=mindist_mm, exclude=0.0)
    fwd = mne.make_forward_solution(
        info, trans=mne.transforms.Transform("head", "mri"),
        src=src, bem=sphere, eeg=True, meg=False)

    # free-orientation gain: (C, 3N)
    G = fwd["sol"]["data"]
    C = G.shape[0]
    pos_m = fwd["source_rr"]                 # (N, 3) in metres, head frame
    N = pos_m.shape[0]
    G = G.reshape(C, N, 3)

    # radial orientation = outward from the fitted sphere centre r0
    r0 = sphere["r0"]
    radial = pos_m - r0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True) + 1e-12
    L = np.einsum("cnk,nk->cn", G, radial)   # (C, N)

    # electrode positions (mm)
    ch_pos = np.array([info["chs"][i]["loc"][:3] for i in range(C)]) * 1000.0
    pos_mm = pos_m * 1000.0
    return L, pos_mm, ch_pos, info


def build_leadfield_bem(montage="biosemi64", spacing="oct5", verbose=False):
    """
    Realistic 3-layer **BEM** EEG lead field on the MNE `fsaverage` template head.

    Drop-in replacement for `build_leadfield`: same return signature, so the rest of
    the pipeline (simulate / solver / baselines / metrics / figures) is unchanged. The
    only differences are (a) a real boundary-element forward instead of the analytic
    sphere, and (b) a cortically-constrained surface source space with fixed
    (surface-normal) orientation -- exactly the head-model class used in the paper
    (Cuban Brain Mapping / New York head), but fully reproducible from open templates.

    No subject MRI is needed: `mne.datasets.fetch_fsaverage()` provides the template
    BEM solution, cortical surfaces, and the canonical EEG `trans` for standard montages.

    Parameters
    ----------
    spacing : str   cortical source-space decimation: 'oct5'(~2052), 'oct6'(~8196),
                    'ico4'(~5124). Coarser keeps the dense ISTA solver tractable.

    Returns
    -------
    L      : (C, N) fixed-(surface-normal)-orientation BEM lead field
    pos    : (N, 3) source positions in millimetres (head frame)
    ch_pos : (C, 3) electrode positions in millimetres
    info   : mne.Info
    """
    import os
    import mne
    mne.set_log_level("WARNING" if verbose else "ERROR")

    fs_dir = mne.datasets.fetch_fsaverage(verbose=verbose)
    subjects_dir = os.path.dirname(fs_dir)
    subject = "fsaverage"
    trans = "fsaverage"                       # MNE built-in EEG trans for fsaverage
    bem = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")

    mont = mne.channels.make_standard_montage(montage)
    info = mne.create_info(mont.ch_names, sfreq=200.0, ch_types="eeg")
    info.set_montage(mont)
    info = mne.io.RawArray(np.zeros((len(mont.ch_names), 1)), info,
                           verbose=False).set_eeg_reference(
                               "average", projection=True, verbose=False).info

    src = mne.setup_source_space(subject, spacing=spacing, add_dist=False,
                                 subjects_dir=subjects_dir, verbose=verbose)
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem,
                                    eeg=True, meg=False, mindist=5.0, verbose=verbose)
    # fixed orientation = cortical surface normal -> one gain column per source
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True,
                                       use_cps=True, verbose=verbose)

    L = fwd["sol"]["data"]                    # (C, N)
    pos_mm = fwd["source_rr"] * 1000.0        # (N, 3) head frame, mm
    picks = [info["ch_names"][i] for i in range(len(info["ch_names"]))]
    ch_pos = np.array([info["chs"][i]["loc"][:3] for i in range(L.shape[0])]) * 1000.0
    return L, pos_mm, ch_pos, info


def build_leadfield_bem_volume(montage="biosemi64", grid_mm=12.0, verbose=False):
    """
    Realistic 3-layer BEM EEG lead field on a *volume* source grid of the fsaverage head,
    i.e. dipoles filling the brain volume including genuinely deep (subcortical) locations.

    This mirrors the New York head volume grid used in the Sparse eLORETA study, where
    deep and close-deep configurations become unresolvable and every inverse method
    degrades. The surface source space (`build_leadfield_bem`) lacks such deep dipoles.
    Fixed orientation is radial (outward from the grid centroid), since volume dipoles
    have no surface normal. Returns the usual (L, pos, ch_pos, info).
    """
    import os
    import mne
    mne.set_log_level("WARNING" if verbose else "ERROR")

    fs_dir = mne.datasets.fetch_fsaverage(verbose=verbose)
    subjects_dir = os.path.dirname(fs_dir)
    bem = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    surf = os.path.join(fs_dir, "bem", "inner_skull.surf")

    mont = mne.channels.make_standard_montage(montage)
    info = mne.create_info(mont.ch_names, sfreq=200.0, ch_types="eeg")
    info.set_montage(mont)
    info = mne.io.RawArray(np.zeros((len(mont.ch_names), 1)), info, verbose=False
                           ).set_eeg_reference("average", projection=True,
                                               verbose=False).info

    src = mne.setup_volume_source_space("fsaverage", pos=grid_mm, surface=surf,
                                        subjects_dir=subjects_dir, verbose=verbose)
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem,
                                    eeg=True, meg=False, verbose=verbose)
    G = fwd["sol"]["data"]                        # (C, 3N) free orientation
    C = G.shape[0]
    pos_m = fwd["source_rr"]; N = pos_m.shape[0]
    G = G.reshape(C, N, 3)
    radial = pos_m - pos_m.mean(0)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True) + 1e-12
    L = np.einsum("cnk,nk->cn", G, radial)        # (C, N) radial fixed orientation
    ch_pos = np.array([info["chs"][i]["loc"][:3] for i in range(C)]) * 1000.0
    return L, pos_m * 1000.0, ch_pos, info


if __name__ == "__main__":
    import sys
    bem = "--bem" in sys.argv
    builder = build_leadfield_bem if bem else build_leadfield
    L, pos, ch, info = builder(verbose=True)
    print(f"[{'BEM/fsaverage' if bem else 'sphere'}] lead field L: {L.shape}  "
          f"(C channels x N sources)")
    print(f"sources pos:  {pos.shape}  extent mm "
          f"[{pos.min(0).round(1)} .. {pos.max(0).round(1)}]")
    print(f"channels:     {ch.shape}")
    print(f"L gain range: {np.abs(L).min():.2e} .. {np.abs(L).max():.2e}")
