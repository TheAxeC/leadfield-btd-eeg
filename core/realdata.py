"""
Real evoked-EEG sensor tensor + matching BEM lead field, from the open MNE `sample`
dataset (auditory / visual evoked responses, subject `sample`).

This is the "swap in real data" step: instead of a simulated tensor, we build the same
`M (C, T, K)` = channels x time x trials object the lead-field-constrained BTD consumes,
here from real single-trial EEG epochs, together with the subject's *own* 3-layer BEM
forward so head model and data are geometrically consistent (same trans / montage).

There is no ground-truth dipole for real data, but the expected localization is known:
- auditory conditions  -> bilateral superior-temporal (auditory) cortex,
- visual conditions    -> occipital (visual) cortex,
which serves as the qualitative check that replaces the simulation's `true_idx`.

`load_sample_eeg_tensor` returns the same (L, pos, ch_pos, info) as `leadfield.py`
plus the real tensor `M` and metadata, so the solver / baselines / metrics / figures
run unchanged.
"""

import os
import numpy as np
from core.paths import MNE_DATA_DIR  # noqa: F401  (sets MNE_DATA before mne downloads anything)

# event_id -> (label, expected cortex) for the sample paradigm
CONDITIONS = {
    "auditory/left":  (1, "left auditory cortex (superior temporal)"),
    "auditory/right": (2, "right auditory cortex (superior temporal)"),
    "visual/left":    (3, "left visual cortex (occipital)"),
    "visual/right":   (4, "right visual cortex (occipital)"),
}


def _subaverage(data, group, rng):
    """Average single trials in random groups of `group` -> denoised 'super-trials'.

    Lifts evoked SNR by ~sqrt(group) while preserving a trial (mode-3) axis with
    genuine across-group diversity -- the standard way to make weak evoked responses
    (e.g. the ~1-2 uV auditory N1) usable by a tensor model that exploits trial
    consistency, instead of letting ongoing alpha dominate the single-trial variance.
    """
    K = data.shape[0]
    order = rng.permutation(K)
    n_groups = K // group
    if n_groups < 2:
        return data
    order = order[:n_groups * group].reshape(n_groups, group)
    return np.stack([data[g].mean(0) for g in order])      # (n_groups, C, T)


def load_sample_eeg_tensor(condition="auditory/left", spacing="oct5",
                           tmin=-0.1, tmax=0.3, max_trials=None, group_trials=6,
                           baseline=(None, 0.0), seed=0, verbose=False):
    """
    Parameters
    ----------
    condition : key of CONDITIONS (auditory/visual, left/right)
    spacing   : BEM cortical source-space decimation (oct5 ~2052 sources)
    max_trials: cap number of epochs (trials) used; None = all good epochs

    Returns
    -------
    M      : (C, T, K) real EEG sensor tensor (channels x time x trials)
    L      : (C, N) fixed-orientation BEM lead field (channels aligned to M)
    pos    : (N, 3) source positions in millimetres
    ch_pos : (C, 3) electrode positions in millimetres
    info   : mne.Info (EEG, average reference) for plotting / topomaps
    meta   : dict(times, condition, expected, hemi, is_visual)
    """
    import mne
    mne.set_log_level("WARNING" if verbose else "ERROR")

    data_path = mne.datasets.sample.data_path()
    meg_dir = os.path.join(data_path, "MEG", "sample")
    subjects_dir = os.path.join(data_path, "subjects")
    raw_fname = os.path.join(meg_dir, "sample_audvis_filt-0-40_raw.fif")
    eve_fname = os.path.join(meg_dir, "sample_audvis_filt-0-40_raw-eve.fif")
    trans = os.path.join(meg_dir, "sample_audvis_raw-trans.fif")
    bem = os.path.join(subjects_dir, "sample", "bem",
                       "sample-5120-5120-5120-bem-sol.fif")

    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")
    event_id, expected = CONDITIONS[condition]

    # ---- real EEG epochs -> sensor tensor
    raw = mne.io.read_raw_fif(raw_fname, preload=True, verbose=verbose)
    raw.pick("eeg")                                   # EEG only
    raw.set_eeg_reference("average", projection=True, verbose=verbose)
    events = mne.read_events(eve_fname)
    epochs = mne.Epochs(raw, events, event_id={condition: event_id},
                        tmin=tmin, tmax=tmax, baseline=baseline,
                        preload=True, reject=None, verbose=verbose)
    epochs.apply_proj()
    if max_trials is not None:
        epochs = epochs[:max_trials]

    data = epochs.get_data(copy=True)                 # (K, C, T)
    if group_trials and group_trials > 1:
        data = _subaverage(data, group_trials, np.random.default_rng(seed))
    M = np.transpose(data, (1, 2, 0))                 # (C, T, K)
    M *= 1e6                                           # V -> uV (numerically saner)
    info = epochs.info

    # ---- matching BEM lead field on the SAME channels / montage / trans
    src = mne.setup_source_space("sample", spacing=spacing, add_dist=False,
                                 subjects_dir=subjects_dir, verbose=verbose)
    fwd = mne.make_forward_solution(info, trans=trans, src=src, bem=bem,
                                    eeg=True, meg=False, mindist=5.0, verbose=verbose)
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True,
                                       use_cps=True, verbose=verbose)
    # align channels: forward keeps only good EEG channels -> reorder M to match
    fwd_chs = fwd["info"]["ch_names"]
    idx = [info["ch_names"].index(ch) for ch in fwd_chs]
    M = M[idx]
    info = mne.pick_info(info, idx)

    L = fwd["sol"]["data"]                            # (C, N)
    pos_mm = fwd["source_rr"] * 1000.0
    ch_pos = np.array([info["chs"][i]["loc"][:3]
                       for i in range(L.shape[0])]) * 1000.0

    # per-source (hemi, surface-vertex) map, for anatomical-label readout downstream
    src_hemi = np.concatenate([np.zeros(len(s["vertno"]), int) + h
                               for h, s in enumerate(fwd["src"])])      # 0=lh,1=rh
    src_vertno = np.concatenate([s["vertno"] for s in fwd["src"]])

    meta = dict(times=epochs.times, condition=condition, expected=expected,
                hemi=("left" if "left" in condition else "right"),
                is_visual=("visual" in condition), n_trials=M.shape[2],
                src_hemi=src_hemi, src_vertno=src_vertno,
                subjects_dir=subjects_dir, subject="sample")
    return M, L, pos_mm, ch_pos, info, meta


if __name__ == "__main__":
    M, L, pos, ch, info, meta = load_sample_eeg_tensor(verbose=True)
    print(f"condition : {meta['condition']}  (expect peak near {meta['expected']})")
    print(f"tensor M  : {M.shape}  (C x T x K),  {meta['n_trials']} real trials")
    print(f"lead field: {L.shape}  ({pos.shape[0]} cortical sources)")
    print(f"channels  : {ch.shape}")
    print(f"M range   : {M.min():.2f} .. {M.max():.2f} uV")
