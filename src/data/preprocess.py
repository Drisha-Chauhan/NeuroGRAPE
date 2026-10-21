"""
preprocess.py
-------------
MNE-based preprocessing of FIF recordings for ds008861.

For each subject × task:
  1. Load raw FIF (MNE RawFIF, lazy by default).
  2. Apply SSP projectors already stored in the file.
  3. Band-pass filter (separately for MEG and EEG frequency ranges).
  4. Notch filter at 50 Hz (European power line).
  5. Parse stimulus-onset events from the BIDS events.tsv.
  6. Epoch from tmin to tmax relative to stimulus onset.
  7. Apply baseline correction.
  8. Resample to target frequency (reduce memory/compute).
  9. Separate EEG and MEG gradiometer streams.
  10. Cache as compressed NPZ files per (subject, task, modality).

Usage
-----
python src/data/preprocess.py --config configs/default.yaml --subjects G002 G003
python src/data/preprocess.py --config configs/default.yaml --subjects G002 --smoke-test
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_fif_path(raw_dir: Path, subject: str, task: str, session: str = "ses-vowels") -> Path:
    return raw_dir / f"sub-{subject}" / session / "meg" / \
           f"sub-{subject}_{session}_task-{task}_run-01_meg.fif"


def get_events_tsv_path(raw_dir: Path, subject: str, task: str, session: str = "ses-vowels") -> Path:
    return raw_dir / f"sub-{subject}" / session / "meg" / \
           f"sub-{subject}_{session}_task-{task}_run-01_events.tsv"


# Event code → 4-class label mapping
# From README: 10–50 = pv, 60–100 = nv, 110–150 = pn, 160–200 = nn
# We use only onset events (trial_type starting with 'o', no 'wg' suffix).
ONSET_EVENT_CODES = {
    "opv":  0,   # periodic vowel        → class 0
    "onv":  1,   # non-periodic vowel    → class 1
    "opn":  2,   # periodic non-vowel    → class 2
    "onn":  3,   # non-periodic non-vowel → class 3
}

# Also accept non-prefixed onset codes by value range
def value_to_class(val: int) -> Optional[int]:
    """Map stimulus event code to 4-class label. Returns None if not a stimulus event."""
    if 10 <= val <= 50:
        return 0  # pv
    elif 60 <= val <= 100:
        return 1  # nv
    elif 110 <= val <= 150:
        return 2  # pn
    elif 160 <= val <= 200:
        return 3  # nn
    return None


def parse_events_tsv(events_tsv: Path, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse BIDS events.tsv and extract onset events.

    Returns
    -------
    mne_events : ndarray, shape (n_events, 3) — [sample, 0, event_id]
        event_id is 1-indexed class label (MNE convention).
    labels : ndarray, shape (n_events,)
        0-indexed class labels.
    """
    import csv

    rows = []
    with open(events_tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)

    mne_events = []
    labels = []

    for row in rows:
        trial_type = row["trial_type"]
        # Skip gap and button events
        if "wg" in trial_type or trial_type == "buttonpress":
            continue
        # Must start with 'o' (onset)
        if not trial_type.startswith("o"):
            continue

        onset_sec = float(row["onset"])
        sample = int(round(onset_sec * sfreq))

        # Determine label from trial_type or value
        if trial_type in ONSET_EVENT_CODES:
            label = ONSET_EVENT_CODES[trial_type]
        else:
            try:
                val = int(row["value"])
                label = value_to_class(val)
                if label is None:
                    continue
            except (ValueError, KeyError):
                continue

        mne_events.append([sample, 0, label + 1])  # 1-indexed for MNE
        labels.append(label)

    if not mne_events:
        return np.zeros((0, 3), dtype=int), np.zeros(0, dtype=int)

    return np.array(mne_events, dtype=int), np.array(labels, dtype=int)


def preprocess_raw(raw, cfg: dict) -> object:
    """
    Apply filtering and SSP projectors to a Raw object.
    Modifies raw in place and returns it.
    """
    pp = cfg["preprocessing"]

    # Apply SSP projectors (stored in FIF)
    if pp.get("apply_ssp", True):
        raw.apply_proj()

    # Filter MEG channels
    raw.filter(
        l_freq=pp["meg_l_freq"],
        h_freq=pp["meg_h_freq"],
        picks="meg",
        method="iir",
        n_jobs=1,
        verbose=False,
    )

    # Filter EEG channels
    raw.filter(
        l_freq=pp["eeg_l_freq"],
        h_freq=pp["eeg_h_freq"],
        picks="eeg",
        method="iir",
        n_jobs=1,
        verbose=False,
    )

    # Notch filter
    raw.notch_filter(
        freqs=pp["notch_freq"],
        picks=["meg", "eeg"],
        method="spectrum_fit",
        n_jobs=1,
        verbose=False,
    )

    return raw


def epoch_and_split(raw, mne_events: np.ndarray, labels: np.ndarray, cfg: dict):
    """
    Create epochs from events and return separate MEG and EEG data arrays.

    Returns
    -------
    meg_data : ndarray, shape (n_epochs, n_meg_ch, n_times)
    eeg_data : ndarray, shape (n_epochs, n_eeg_ch, n_times)
    labels   : ndarray, shape (n_epochs,)
    """
    import mne

    pp = cfg["preprocessing"]
    tmin, tmax = pp["tmin"], pp["tmax"]
    baseline = tuple(pp["baseline"])
    resample_freq = pp["resample_freq"]

    if len(mne_events) == 0:
        return None, None, None

    # Create event_id mapping
    event_id = {str(i + 1): i + 1 for i in range(4)}

    # Rejection thresholds
    reject = {
        "grad": pp["reject_meg_grad"],
        "mag": pp["reject_meg_mag"],
        "eeg": pp["reject_eeg"],
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epochs = mne.Epochs(
            raw,
            mne_events,
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=baseline,
            reject=reject,
            preload=True,
            verbose=False,
            picks=["meg", "eeg"],
        )
        epochs.resample(resample_freq, verbose=False)

    if len(epochs) == 0:
        print("    WARNING: all epochs rejected!")
        return None, None, None

    # Track which events survived rejection
    # MNE stores the original event index in epochs.events[:,2] → use event row match
    surviving_event_samples = set(epochs.events[:, 0])
    surviving_mask = np.array([e[0] in surviving_event_samples for e in mne_events])
    surviving_labels = labels[surviving_mask]

    # Extract MEG gradiometers
    meg_grad_picks = mne.pick_types(epochs.info, meg="grad", eeg=False)
    meg_mag_picks = mne.pick_types(epochs.info, meg="mag", eeg=False)
    eeg_picks = mne.pick_types(epochs.info, meg=False, eeg=True)

    meg_data = epochs.get_data(picks=meg_grad_picks)   # (n, 204, times)
    eeg_data = epochs.get_data(picks=eeg_picks)         # (n, <=57, times)

    # Normalize each epoch per channel (robust z-score)
    meg_data = _robust_normalize(meg_data)
    eeg_data = _robust_normalize(eeg_data)

    return meg_data, eeg_data, surviving_labels


def _robust_normalize(data: np.ndarray) -> np.ndarray:
    """
    Robust z-score per channel per epoch:
    x = (x - median) / (IQR + eps)
    data shape: (n_epochs, n_channels, n_times)
    """
    eps = 1e-10
    median = np.median(data, axis=-1, keepdims=True)
    q75 = np.percentile(data, 75, axis=-1, keepdims=True)
    q25 = np.percentile(data, 25, axis=-1, keepdims=True)
    iqr = q75 - q25
    return (data - median) / (iqr + eps)


def save_processed(
    meg_data: np.ndarray,
    eeg_data: np.ndarray,
    labels: np.ndarray,
    processed_dir: Path,
    subject: str,
    task: str,
) -> None:
    """Save processed epoch data as compressed NPZ files."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / f"sub-{subject}_task-{task}.npz"
    np.savez_compressed(
        out_path,
        meg=meg_data,
        eeg=eeg_data,
        labels=labels,
        subject=np.array([subject]),
        task=np.array([task]),
    )
    print(f"    Saved: {out_path}  "
          f"(MEG: {meg_data.shape}, EEG: {eeg_data.shape}, labels: {labels.shape})")


def load_processed(processed_dir: Path, subject: str, task: str) -> dict | None:
    """Load cached processed data. Returns None if not found."""
    path = processed_dir / f"sub-{subject}_task-{task}.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------
# Main processing function
# ---------------------------------------------------------------------------

def process_subject(
    subject: str,
    cfg: dict,
    tasks: list[str] | None = None,
    smoke_test: bool = False,
) -> bool:
    """
    Preprocess all tasks for a single subject.
    Returns True if successful for at least one task.
    """
    import mne

    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    session = cfg["dataset"]["session"]
    tasks = tasks or cfg["dataset"]["tasks"]
    success = False

    for task in tasks:
        fif_path = get_fif_path(raw_dir, subject, task, session)
        events_tsv = get_events_tsv_path(raw_dir, subject, task, session)

        # Skip if already processed
        out_path = processed_dir / f"sub-{subject}_task-{task}.npz"
        if out_path.exists():
            print(f"  [cache] sub-{subject} task-{task} already processed, skipping.")
            success = True
            continue

        if not fif_path.exists():
            print(f"  [skip] FIF not found: {fif_path}")
            continue
        if not events_tsv.exists():
            print(f"  [skip] events.tsv not found: {events_tsv}")
            continue

        print(f"\n  Processing sub-{subject}  task-{task} ...")
        print(f"    FIF: {fif_path} ({fif_path.stat().st_size/(1<<20):.0f} MB)")

        # Load raw — preload=False to save RAM initially
        raw = mne.io.read_raw_fif(str(fif_path), preload=False, verbose=False)

        # In smoke test mode, crop to first 120 seconds
        if smoke_test:
            print("    [smoke test] Cropping to first 120 s")
            raw.crop(tmax=min(120.0, raw.times[-1]))

        # Load data into memory for filtering
        raw.load_data(verbose=False)

        sfreq = raw.info["sfreq"]
        print(f"    sfreq={sfreq} Hz, duration={raw.times[-1]:.1f} s, "
              f"n_ch={len(raw.ch_names)}")

        # Parse events
        events, labels = parse_events_tsv(events_tsv, sfreq)
        print(f"    Events parsed: {len(events)} onset stimuli")
        if len(events) == 0:
            print("    WARNING: No valid onset events found.")
            continue

        # Preprocess
        raw = preprocess_raw(raw, cfg)

        # Create epochs and split modalities
        meg_data, eeg_data, surviving_labels = epoch_and_split(raw, events, labels, cfg)

        if meg_data is None:
            print("    WARNING: Epoching produced no valid epochs.")
            continue

        print(f"    Epochs: {len(surviving_labels)} "
              f"(rejected: {len(events) - len(surviving_labels)})")

        # Save
        save_processed(meg_data, eeg_data, surviving_labels, processed_dir, subject, task)
        success = True

        # Free memory
        del raw

    return success


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Preprocess ds008861 MEG/EEG data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="Subject codes, e.g. G002 G003")
    parser.add_argument("--tasks", nargs="+", default=None,
                        help="Tasks to process (default: attended ignored)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Crop recordings to 120 s for quick testing")
    parser.add_argument("--force", action="store_true",
                        help="Re-process even if cache exists")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    subjects = args.subjects or cfg["dataset"]["pilot_subjects"]

    if args.force:
        # Clear cache for these subjects
        processed_dir = Path(cfg["paths"]["processed_dir"])
        for sub in subjects:
            for task in (args.tasks or cfg["dataset"]["tasks"]):
                p = processed_dir / f"sub-{sub}_task-{task}.npz"
                if p.exists():
                    p.unlink()
                    print(f"Cleared cache: {p}")

    print(f"Subjects: {subjects}")
    print(f"Tasks:    {args.tasks or cfg['dataset']['tasks']}")
    print(f"Smoke:    {args.smoke_test}")

    any_success = False
    for sub in subjects:
        ok = process_subject(sub, cfg, tasks=args.tasks, smoke_test=args.smoke_test)
        if ok:
            any_success = True

    if not any_success:
        print("\nNo subjects processed. Did you download the FIF files?")
        print("Run: python src/data/inspect_dataset.py --config configs/default.yaml "
              "--download-fif --subjects " + " ".join(subjects))
        sys.exit(1)

    print("\n=== Preprocessing complete ===")


if __name__ == "__main__":
    main()
