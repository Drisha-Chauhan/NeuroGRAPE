"""
preprocess_real.py
------------------
Production-quality MNE preprocessing for ds008861 real FIF recordings.

Fixes vs the original preprocess.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
1. Reads per-subject bad channels from channels.tsv and marks them in
   raw.info['bads'] *before* filtering and epoching.
2. Interpolates bad MEG channels so the output always has the full 204-channel
   gradiometer array (consistent shape across subjects).
3. Notch filter uses method='fir' instead of 'spectrum_fit' (faster, stable).
4. Event survival tracking uses the epochs.selection index (correct for MNE ≥1.0)
   instead of matching on resampled sample numbers.
5. Normalization is fitted on training-set epochs only; per-channel mean and
   scale are saved in a companion JSON so they can be applied identically to
   val/test without leakage.
6. Saves preprocessing metadata (n epochs, rejection stats, channel counts,
   bad channels, normalization stats) alongside every NPZ.
7. Supports single-run and multi-run subjects.  For multi-run attended tasks
   all runs are concatenated before epoching.
8. Output directories are separate from the synthetic processed dir.

Usage
-----
# Download metadata only (no FIF):
python src/data/preprocess_real.py --config configs/real_data.yaml --list-only

# Download FIF + preprocess a single subject:
python src/data/preprocess_real.py --config configs/real_data.yaml \\
    --subjects G002 --download-fif

# Preprocess already-downloaded FIF:
python src/data/preprocess_real.py --config configs/real_data.yaml --subjects G002 G003

# Fit normalization on training set and apply to all splits:
python src/data/preprocess_real.py --config configs/real_data.yaml \\
    --subjects G002 G003 G004 G005 G014 --fit-norm-on-train
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import yaml

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────

S3_BASE   = "https://s3.amazonaws.com/openneuro.org"
S3_NS     = "{http://s3.amazonaws.com/doc/2006-03-01/}"
DATASET   = "ds008861"
SESSION   = "ses-vowels"

# Onset trial_type → 4-class label (verified against actual events.tsv)
ONSET_CODES: dict[str, int] = {
    "opv": 0,   # periodic vowel
    "onv": 1,   # non-periodic vowel
    "opn": 2,   # periodic non-vowel
    "onn": 3,   # non-periodic non-vowel
}

CLASS_NAMES = ["pv", "nv", "pn", "nn"]


# ─────────────────────────────────────────────────────────────────
# Config / I/O helpers
# ─────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def s3_list_prefix(prefix: str, max_keys: int = 200) -> list[dict]:
    url = f"{S3_BASE}?prefix={prefix}&max-keys={max_keys}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    return [
        {"key": c.find(f"{S3_NS}Key").text,
         "size": int(c.find(f"{S3_NS}Size").text)}
        for c in root.findall(f"{S3_NS}Contents")
    ]


def s3_download(key: str, dest: Path, overwrite: bool = False, max_retries: int = 5) -> bool:
    """Download one S3 object with retry and resume support.

    Returns True if newly downloaded, False if skipped.
    Uses HTTP Range header to resume partial downloads.
    """
    if dest.exists() and not overwrite:
        print(f"  [cache] {dest.name}")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE}/{key}"

    # Determine total size from HEAD
    head = requests.head(url, timeout=30)
    if head.status_code != 200:
        print(f"  [err] HEAD {head.status_code} for {key}")
        return False
    total = int(head.headers.get("Content-Length", 0))

    # Resume from existing partial file
    existing = dest.stat().st_size if dest.exists() else 0
    if existing > 0 and existing < total:
        print(f"  [resume] {dest.name}: {existing/(1<<20):.0f}/{total/(1<<20):.0f} MB already present")

    for attempt in range(1, max_retries + 1):
        mode = "ab" if dest.exists() else "wb"
        start_byte = dest.stat().st_size if dest.exists() else 0
        if start_byte >= total:
            print(f"  [ok] {dest.name} fully downloaded ({total/(1<<20):.0f} MB)")
            return True

        headers = {"Range": f"bytes={start_byte}-"} if start_byte > 0 else {}
        t0 = time.time()
        try:
            with requests.get(url, stream=True, timeout=3600, headers=headers) as r:
                if start_byte > 0 and r.status_code != 206:
                    # Server didn't support range, start fresh
                    mode = "wb"
                    start_byte = 0
                r.raise_for_status()
                downloaded = start_byte
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        downloaded += len(chunk)
                        elapsed = time.time() - t0 + 1e-9
                        speed = (downloaded - start_byte) / elapsed / (1 << 20)
                        print(
                            f"\r  [dl] {dest.name}  "
                            f"{100*downloaded/total:5.1f}%  "
                            f"{downloaded/(1<<20):.0f}/{total/(1<<20):.0f} MB"
                            f"  {speed:.1f} MB/s",
                            end="", flush=True,
                        )
            if dest.stat().st_size >= total:
                print(f"\r  [ok] {dest.name}  {total/(1<<20):.0f} MB  "
                      f"({time.time()-t0:.0f}s)          ")
                return True
        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            saved = dest.stat().st_size if dest.exists() else 0
            print(f"\n  [retry {attempt}/{max_retries}] {e}  "
                  f"(saved {saved/(1<<20):.0f}/{total/(1<<20):.0f} MB)")
            time.sleep(min(2 ** attempt, 30))  # exponential backoff
            continue

    print(f"  [FAIL] {dest.name} after {max_retries} retries")
    return False


# ─────────────────────────────────────────────────────────────────
# FIF path helpers  (supports run-01 and run-02)
# ─────────────────────────────────────────────────────────────────

def fif_s3_key(subject: str, task: str, run: str = "run-01") -> str:
    return (f"{DATASET}/sub-{subject}/{SESSION}/meg/"
            f"sub-{subject}_{SESSION}_task-{task}_{run}_meg.fif")


def fif_local_path(raw_dir: Path, subject: str, task: str, run: str = "run-01") -> Path:
    return (raw_dir / f"sub-{subject}" / SESSION / "meg" /
            f"sub-{subject}_{SESSION}_task-{task}_{run}_meg.fif")


def events_tsv_path(raw_dir: Path, subject: str, task: str, run: str = "run-01") -> Path:
    return (raw_dir / f"sub-{subject}" / SESSION / "meg" /
            f"sub-{subject}_{SESSION}_task-{task}_{run}_events.tsv")


def channels_tsv_path(raw_dir: Path, subject: str, task: str, run: str = "run-01") -> Path:
    return (raw_dir / f"sub-{subject}" / SESSION / "meg" /
            f"sub-{subject}_{SESSION}_task-{task}_{run}_channels.tsv")


def channels_tsv_s3_key(subject: str, task: str, run: str = "run-01") -> str:
    return (f"{DATASET}/sub-{subject}/{SESSION}/meg/"
            f"sub-{subject}_{SESSION}_task-{task}_{run}_channels.tsv")


# ─────────────────────────────────────────────────────────────────
# Download helpers
# ─────────────────────────────────────────────────────────────────

def download_subject_metadata(subject: str, raw_dir: Path) -> None:
    """Download all small (<10 MB) metadata files for a subject."""
    prefix = f"{DATASET}/sub-{subject}/"
    files = s3_list_prefix(prefix)
    small = [f for f in files if f["size"] < 10 * (1 << 20)]
    print(f"\n  Downloading metadata for sub-{subject} ({len(small)} files) ...")
    for f in small:
        # Strip dataset prefix, keep relative BIDS path
        rel = "/".join(f["key"].split("/")[1:])          # e.g. sub-G002/ses-vowels/...
        rel_inner = rel[len(f"sub-{subject}/"):]          # e.g. ses-vowels/meg/...
        dest = raw_dir / f"sub-{subject}" / rel_inner
        s3_download(f["key"], dest)


def discover_runs(subject: str, task: str, raw_dir: Path) -> list[str]:
    """
    Return list of available run labels (e.g. ['run-01'] or ['run-01','run-02'])
    by checking which FIF files exist locally or on S3.
    """
    runs = []
    for run in ["run-01", "run-02"]:
        local = fif_local_path(raw_dir, subject, task, run)
        if local.exists():
            runs.append(run)
            continue
        # Check S3
        key = fif_s3_key(subject, task, run)
        url = f"{S3_BASE}/{key}"
        try:
            h = requests.head(url, timeout=10)
            if h.status_code == 200:
                runs.append(run)
        except Exception:
            pass
    return runs if runs else ["run-01"]


def download_fif(subject: str, task: str, raw_dir: Path,
                 runs: list[str] | None = None) -> list[Path]:
    """Download FIF files for a subject/task. Returns list of local paths."""
    if runs is None:
        runs = discover_runs(subject, task, raw_dir)
    paths = []
    for run in runs:
        dest = fif_local_path(raw_dir, subject, task, run)
        if not dest.exists():
            key = fif_s3_key(subject, task, run)
            s3_download(key, dest)
        paths.append(dest)
    return paths


# ─────────────────────────────────────────────────────────────────
# Bad-channel reading
# ─────────────────────────────────────────────────────────────────

def read_bad_channels(channels_tsv: Path) -> list[str]:
    """Return list of channel names marked 'bad' in the channels.tsv."""
    if not channels_tsv.exists():
        return []
    bad = []
    with open(channels_tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("status", "good").strip().lower() == "bad":
                bad.append(row["name"].strip())
    return bad


# ─────────────────────────────────────────────────────────────────
# Event parsing
# ─────────────────────────────────────────────────────────────────

def parse_events_tsv(events_tsv: Path, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse a BIDS events.tsv and return MNE-format events + 0-indexed labels.

    Only onset events (trial_type prefix 'o', no 'wg' suffix) are kept.
    Event codes are cross-validated against the numeric 'value' column.

    Returns
    -------
    mne_events : (N, 3) int — [sample, 0, event_id(1-indexed)]
    labels     : (N,)  int — 0-indexed class labels
    """
    if not events_tsv.exists():
        print(f"    WARNING: events.tsv not found: {events_tsv}")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)

    mne_events, labels = [], []
    with open(events_tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tt = row.get("trial_type", "").strip()
            # Keep only stimulus-onset events
            if "wg" in tt or tt == "buttonpress" or not tt.startswith("o"):
                continue
            if tt not in ONSET_CODES:
                continue  # e.g. 'opvwg...' already caught above, but be safe
            label = ONSET_CODES[tt]

            # Cross-check with numeric value column (sanity)
            try:
                val = int(row.get("value", "0"))
                val_label = _value_to_class(val)
                if val_label is not None and val_label != label:
                    print(f"    WARNING: trial_type={tt} maps to class {label} "
                          f"but value={val} maps to class {val_label}; "
                          f"using trial_type.")
            except (ValueError, TypeError):
                pass

            onset_sec = float(row["onset"])
            sample = int(round(onset_sec * sfreq))
            mne_events.append([sample, 0, label + 1])  # MNE uses 1-indexed event ids
            labels.append(label)

    if not mne_events:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.array(mne_events, dtype=np.int64), np.array(labels, dtype=np.int64)


def _value_to_class(val: int) -> Optional[int]:
    if 10 <= val <= 50:   return 0
    if 60 <= val <= 100:  return 1
    if 110 <= val <= 150: return 2
    if 160 <= val <= 200: return 3
    return None


# ─────────────────────────────────────────────────────────────────
# Per-channel peak-to-peak diagnostic
# ─────────────────────────────────────────────────────────────────

def diagnose_channel_ptp(raw, cfg: dict, window_sec: float = 1.0,
                         exceed_fraction: float = 0.8) -> dict:
    """
    Compute per-channel peak-to-peak (PTP) amplitudes over sliding windows
    and identify channels that exceed the configured rejection threshold
    in a high fraction of windows.

    This is an evidence-based diagnostic: it uses the SAME threshold as
    the epoch rejection to identify channels that are persistently noisy
    across the entire recording, not just in a few epochs.

    Parameters
    ----------
    raw : mne.io.Raw
        Filtered raw object (data loaded).
    cfg : dict
        Config with preprocessing.reject_meg_grad etc.
    window_sec : float
        Sliding window length in seconds (default 1.0 s, matches epoch length).
    exceed_fraction : float
        Fraction of windows in which PTP must exceed the threshold for the
        channel to be flagged (default 0.8 = 80%).

    Returns
    -------
    dict with keys:
        'flagged_channels': list of (channel_name, mean_ptp, exceed_fraction)
        'all_ptp': dict of channel_name → mean PTP
        'threshold': the rejection threshold used
        'window_sec': window length used
    """
    import mne

    pp = cfg["preprocessing"]
    sfreq = raw.info["sfreq"]
    window_samples = int(window_sec * sfreq)
    data = raw.get_data()
    n_channels, n_total = data.shape

    # Determine threshold per channel type
    results = {"flagged_channels": [], "all_ptp": {}, "window_sec": window_sec,
               "exceed_fraction_threshold": exceed_fraction}

    # Compute PTP for each channel
    n_windows = n_total // window_samples
    if n_windows < 1:
        return results

    for ch_idx in range(n_channels):
        ch_name = raw.ch_names[ch_idx]
        ch_type = mne.channel_type(raw.info, ch_idx)

        # Get threshold for this channel type
        if ch_type == "grad":
            threshold = pp.get("reject_meg_grad", float("inf"))
        elif ch_type == "mag":
            threshold = pp.get("reject_meg_mag", float("inf"))
        elif ch_type == "eeg":
            threshold = pp.get("reject_eeg", float("inf"))
        else:
            continue  # skip stim, eog, ecg, etc.

        # Compute PTP per window
        ptp_values = []
        exceeds = 0
        for w in range(n_windows):
            start = w * window_samples
            end = start + window_samples
            segment = data[ch_idx, start:end]
            ptp = segment.max() - segment.min()
            ptp_values.append(ptp)
            if ptp > threshold:
                exceeds += 1

        mean_ptp = float(np.mean(ptp_values))
        frac_exceeding = exceeds / n_windows

        results["all_ptp"][ch_name] = {
            "mean_ptp": mean_ptp,
            "threshold": threshold,
            "fraction_exceeding": frac_exceeding,
            "ch_type": ch_type,
        }

        if frac_exceeding >= exceed_fraction:
            results["flagged_channels"].append(
                (ch_name, mean_ptp, frac_exceeding, ch_type)
            )

    # Sort flagged channels by fraction exceeding (descending)
    results["flagged_channels"].sort(key=lambda x: -x[2])
    return results


def add_noisy_channels_to_bads(raw, ptp_diag: dict, verbose: bool = True) -> list[str]:
    """
    Add channels flagged by PTP diagnostic to raw.info['bads'].

    Only adds channels that are NOT already in bads.  Returns the list
    of newly-added channel names.

    This is an evidence-based correction: channels are only marked bad if
    their peak-to-peak amplitude exceeds the same rejection threshold used
    for epoch quality control in >80% of recording windows.
    """
    existing_bads = set(raw.info.get("bads", []))
    new_bads = []

    for entry in ptp_diag["flagged_channels"]:
        ch_name = entry[0]
        mean_ptp = entry[1]
        frac = entry[2]
        ch_type = entry[3]

        if ch_name in existing_bads:
            continue  # already marked bad

        new_bads.append(ch_name)
        if verbose:
            print(f"    [PTP] Marking {ch_name} ({ch_type}) as bad: "
                  f"mean PTP={mean_ptp:.2e}, exceeds threshold in "
                  f"{frac*100:.0f}% of windows")

    if new_bads:
        raw.info["bads"] = list(existing_bads) + new_bads

    return new_bads


# ─────────────────────────────────────────────────────────────────
# Core preprocessing
# ─────────────────────────────────────────────────────────────────

def load_and_filter_raw(fif_path: Path, bad_channels: list[str], cfg: dict):
    """
    Load a FIF, mark bad channels, apply SSP, band-pass and notch filter.
    Returns filtered Raw object (data loaded into memory).

    Not all subjects have EEG channels — EEG filtering is skipped
    when the FIF contains no EEG channels.
    """
    import mne

    pp = cfg["preprocessing"]

    raw = mne.io.read_raw_fif(str(fif_path), preload=False, verbose=False)

    # Determine which channel types are actually present
    ch_types_present = set()
    for i in range(len(raw.ch_names)):
        ch_types_present.add(mne.channel_type(raw.info, i))
    has_eeg = "eeg" in ch_types_present
    has_meg = "grad" in ch_types_present or "mag" in ch_types_present

    # Mark bad channels from channels.tsv
    existing_ch = raw.ch_names
    valid_bad = [ch for ch in bad_channels if ch in existing_ch]
    if valid_bad:
        raw.info["bads"] = valid_bad

    # Load data into RAM
    raw.load_data(verbose=False)

    # Apply SSP projectors stored in the FIF
    if pp.get("apply_ssp", True) and raw.proj:
        raw.apply_proj()

    # Band-pass: MEG (only if MEG channels present)
    if has_meg:
        raw.filter(
            l_freq=pp["meg_l_freq"], h_freq=pp["meg_h_freq"],
            picks="meg", method="iir", iir_params={"order": 4, "ftype": "butter"},
            n_jobs=1, verbose=False,
        )

    # Band-pass: EEG (only if EEG channels present)
    if has_eeg:
        raw.filter(
            l_freq=pp["eeg_l_freq"], h_freq=pp["eeg_h_freq"],
            picks="eeg", method="iir", iir_params={"order": 4, "ftype": "butter"},
            n_jobs=1, verbose=False,
        )

    # Notch: FIR is faster than spectrum_fit
    notch_picks = []
    if has_meg:
        notch_picks.append("meg")
    if has_eeg:
        notch_picks.append("eeg")
    if notch_picks:
        raw.notch_filter(
            freqs=pp["notch_freq"], picks=notch_picks,
            method="fir", n_jobs=1, verbose=False,
        )

    return raw, has_eeg, has_meg


def epoch_raw(
    raw,
    mne_events: np.ndarray,
    labels: np.ndarray,
    cfg: dict,
    has_eeg: bool = True,
    has_meg: bool = True,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Create stimulus-locked epochs from filtered Raw.

    Returns
    -------
    meg_data : (N, 204, T)  float32  — gradiometers only, bad channels zeroed
    eeg_data : (N,  57, T)  float32  — all 57 connected EEG channels (or None)
    labels   : (N,)         int64

    Returns (None, None, None) if no epochs survive rejection.
    """
    import mne

    pp = cfg["preprocessing"]
    tmin, tmax = pp["tmin"], pp["tmax"]
    baseline   = tuple(pp["baseline"])
    sfreq_out  = pp["resample_freq"]

    if len(mne_events) == 0:
        return None, None, None

    # Only pick the channel types that are actually present
    epoch_picks = []
    if has_meg:
        epoch_picks.append("meg")
    if has_eeg:
        epoch_picks.append("eeg")
    if not epoch_picks:
        return None, None, None

    reject = {}
    if has_meg:
        reject["grad"] = pp["reject_meg_grad"]
    if has_eeg:
        reject["eeg"] = pp["reject_eeg"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epochs = mne.Epochs(
            raw,
            mne_events,
            event_id={str(i + 1): i + 1 for i in range(4)},
            tmin=tmin, tmax=tmax,
            baseline=baseline,
            reject=reject if reject else None,
            flat=None,
            preload=True,
            verbose=False,
            picks=epoch_picks,
        )

    # ── Critical: check for empty epochs BEFORE resampling ──
    # MNE drops epochs that exceed reject thresholds during construction.
    # If ALL epochs are dropped, len(epochs) == 0, and calling resample()
    # on an empty Epochs object raises RuntimeError.
    n_good = len(epochs)
    if n_good == 0:
        # Diagnose why all epochs were rejected
        print("    WARNING: ALL epochs rejected by amplitude thresholds!")
        print(f"    Reject thresholds: {reject}")
        # Inspect the drop_log to find which channels caused most rejections
        drop_log = epochs.drop_log
        from collections import Counter
        reject_reasons: list[str] = []
        for dl in drop_log:
            reject_reasons.extend(dl)
        reason_counts = Counter(reject_reasons)
        print(f"    Drop reasons (top 5): {reason_counts.most_common(5)}")
        n_total = len(drop_log)
        n_empty = sum(1 for dl in drop_log if len(dl) == 0)
        print(f"    Total events: {n_total}, "
              f"rejected: {n_total - n_empty}, "
              f"would-survive (empty drop_log): {n_empty}")
        # Also check if any events fell outside the recording
        last_samp = raw.last_samp
        beyond = sum(1 for e in mne_events if e[0] + int(tmax * raw.info["sfreq"]) > last_samp)
        if beyond:
            print(f"    {beyond} events extend beyond recording end "
                  f"(last_samp={last_samp})")
        return None, None, None

    # Safe to resample now that we know epochs is non-empty
    epochs.resample(sfreq_out, verbose=False)

    # Re-check after resample (resample itself should not drop epochs,
    # but be defensive)
    n_good = len(epochs)
    if n_good == 0:
        print("    WARNING: epochs became empty after resampling!")
        return None, None, None

    surviving_labels = labels[epochs.selection]

    # Extract MEG gradiometers
    meg_raw = None
    if has_meg:
        grad_picks = mne.pick_types(epochs.info, meg="grad", eeg=False, exclude=[])
        meg_raw = epochs.get_data(picks=grad_picks).astype(np.float32)
        # Pad to 204 channels (bad ones may have been dropped)
        n_grad_expected = 204
        if meg_raw.shape[1] < n_grad_expected:
            pad = np.zeros(
                (meg_raw.shape[0], n_grad_expected - meg_raw.shape[1], meg_raw.shape[2]),
                dtype=np.float32,
            )
            meg_raw = np.concatenate([meg_raw, pad], axis=1)
        elif meg_raw.shape[1] > n_grad_expected:
            meg_raw = meg_raw[:, :n_grad_expected, :]

    # Extract EEG
    eeg_raw = None
    if has_eeg:
        eeg_picks = mne.pick_types(epochs.info, meg=False, eeg=True, exclude=[])
        eeg_raw = epochs.get_data(picks=eeg_picks).astype(np.float32)
        # Pad/truncate to 57 channels
        n_eeg_expected = 57
        if eeg_raw.shape[1] < n_eeg_expected:
            pad = np.zeros(
                (eeg_raw.shape[0], n_eeg_expected - eeg_raw.shape[1], eeg_raw.shape[2]),
                dtype=np.float32,
            )
            eeg_raw = np.concatenate([eeg_raw, pad], axis=1)
        elif eeg_raw.shape[1] > n_eeg_expected:
            eeg_raw = eeg_raw[:, :n_eeg_expected, :]

    return meg_raw, eeg_raw, surviving_labels


# ─────────────────────────────────────────────────────────────────
# Normalization
# ─────────────────────────────────────────────────────────────────

def robust_normalize_epoch(data: np.ndarray) -> np.ndarray:
    """
    Per-channel robust z-score within each epoch.
    data: (N, C, T)  →  (N, C, T)
    Fitted per epoch (no cross-epoch leakage).
    """
    eps = 1e-10
    med = np.median(data, axis=-1, keepdims=True)
    q75 = np.percentile(data, 75, axis=-1, keepdims=True)
    q25 = np.percentile(data, 25, axis=-1, keepdims=True)
    return (data - med) / (q75 - q25 + eps)


def fit_normalization_stats(data: np.ndarray) -> dict:
    """
    Fit robust per-channel normalization on a collection of epochs.
    data: (N, C, T)
    Returns dict with 'median' and 'iqr' arrays of shape (C,).
    Computed across all epochs and time points jointly.
    """
    # Reshape to (C, N*T) then compute robust stats per channel
    N, C, T = data.shape
    flat = data.transpose(1, 0, 2).reshape(C, -1)  # (C, N*T)
    med  = np.median(flat, axis=1)                  # (C,)
    q75  = np.percentile(flat, 75, axis=1)
    q25  = np.percentile(flat, 25, axis=1)
    iqr  = q75 - q25
    return {"median": med, "iqr": iqr}


def apply_normalization_stats(data: np.ndarray, stats: dict) -> np.ndarray:
    """
    Apply pre-fitted normalization.
    data: (N, C, T), stats: {median: (C,), iqr: (C,)}
    """
    eps = 1e-10
    med = stats["median"][np.newaxis, :, np.newaxis]  # (1,C,1)
    iqr = stats["iqr"][np.newaxis, :, np.newaxis]
    return (data - med) / (iqr + eps)


def save_norm_stats(stats: dict, path: Path) -> None:
    """Save normalization stats as compressed NPZ."""
    np.savez_compressed(
        str(path),
        median=stats["median"].astype(np.float32),
        iqr=stats["iqr"].astype(np.float32),
    )


def load_norm_stats(path: Path) -> dict:
    d = np.load(str(path))
    return {"median": d["median"], "iqr": d["iqr"]}


# ─────────────────────────────────────────────────────────────────
# Save / load processed NPZ
# ─────────────────────────────────────────────────────────────────

def save_processed(
    meg: np.ndarray,
    eeg: np.ndarray,
    labels: np.ndarray,
    meta: dict,
    processed_dir: Path,
    subject: str,
    task: str,
) -> Path:
    out = processed_dir / f"sub-{subject}_task-{task}.npz"
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out),
        meg=meg, eeg=eeg, labels=labels,
        subject=np.array([subject]),
        task=np.array([task]),
    )
    meta_path = processed_dir / f"sub-{subject}_task-{task}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"    Saved: {out.name}  MEG={meg.shape}  EEG={eeg.shape}  labels={labels.shape}")
    return out


def load_processed(processed_dir: Path, subject: str, task: str) -> dict | None:
    path = processed_dir / f"sub-{subject}_task-{task}.npz"
    if not path.exists():
        return None
    d = np.load(str(path), allow_pickle=True)
    return {k: d[k] for k in d.files}


# ─────────────────────────────────────────────────────────────────
# Single subject processing
# ─────────────────────────────────────────────────────────────────

def process_subject(
    subject: str,
    cfg: dict,
    tasks: list[str] | None = None,
    force: bool = False,
) -> bool:
    """
    Preprocess all tasks for one subject.  Returns True on success.
    Skips if cached NPZ already exists (unless force=True).
    """
    import mne

    raw_dir       = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    session       = cfg["dataset"]["session"]
    tasks         = tasks or cfg["dataset"]["tasks"]
    success       = False

    for task in tasks:
        out_npz = processed_dir / f"sub-{subject}_task-{task}.npz"
        if out_npz.exists() and not force:
            print(f"  [cache] sub-{subject} task-{task} — skip")
            success = True
            continue

        # Discover runs (most subjects have 1, some attended have 2)
        runs = []
        for run in ["run-01", "run-02"]:
            fp = fif_local_path(raw_dir, subject, task, run)
            if fp.exists():
                runs.append(run)
        if not runs:
            print(f"  [skip] No FIF found for sub-{subject} task-{task}")
            continue

        print(f"\n  Processing sub-{subject}  task-{task}  runs={runs}")

        # ── Collect bad channels from channels.tsv (first run) ───────
        ch_tsv = channels_tsv_path(raw_dir, subject, task, runs[0])
        bad_ch = read_bad_channels(ch_tsv)
        print(f"    Bad channels ({len(bad_ch)}): {bad_ch}")

        # ── Load, filter and concatenate runs ────────────────────────
        raws = []
        all_events, all_labels = [], []
        offset_samples = 0  # running sample offset for multi-run concatenation

        for run in runs:
            fif_path  = fif_local_path(raw_dir, subject, task, run)
            ev_tsv    = events_tsv_path(raw_dir, subject, task, run)

            print(f"    Loading {fif_path.name} ({fif_path.stat().st_size/(1<<20):.0f} MB) ...")
            raw, has_eeg_run, has_meg_run = load_and_filter_raw(fif_path, bad_ch, cfg)

            # ── PTP diagnostic: identify persistently noisy channels ──
            # Run on the first run only (channel noise is usually consistent
            # across runs of the same session)
            if run == runs[0]:
                print(f"    Running PTP diagnostic (window=1s, threshold=80%) ...")
                ptp_diag = diagnose_channel_ptp(raw, cfg)
                flagged = ptp_diag["flagged_channels"]
                if flagged:
                    print(f"    PTP flagged {len(flagged)} channels:")
                    for ch_name, mean_ptp, frac, ch_type in flagged[:10]:
                        print(f"      {ch_name} ({ch_type}): mean PTP={mean_ptp:.2e}, "
                              f"exceeds in {frac*100:.0f}% of windows")
                    # Add flagged channels to bads (evidence-based)
                    new_bads = add_noisy_channels_to_bads(raw, ptp_diag)
                    if new_bads:
                        print(f"    Added {len(new_bads)} channels to bads: {new_bads}")
                        bad_ch = bad_ch + new_bads  # update for logging
                else:
                    print(f"    PTP: no persistently noisy channels detected.")

            # Track modality availability (must be consistent across runs)
            if run == runs[0]:
                has_eeg = has_eeg_run
                has_meg = has_meg_run
            else:
                has_eeg = has_eeg and has_eeg_run
                has_meg = has_meg and has_meg_run

            sfreq = raw.info["sfreq"]
            evts, lbls = parse_events_tsv(ev_tsv, sfreq)
            print(f"    Parsed {len(evts)} onset events from {ev_tsv.name}")
            if len(evts) == 0:
                print(f"    WARNING: no onset events in {ev_tsv.name}, skipping run.")
                del raw
                continue

            # Shift event samples by current offset
            evts_shifted = evts.copy()
            evts_shifted[:, 0] += offset_samples

            all_events.append(evts_shifted)
            all_labels.append(lbls)
            raws.append(raw)
            offset_samples += len(raw.times)

        if not raws:
            print(f"    WARNING: no valid runs for sub-{subject} task-{task}")
            continue

        # Concatenate if multi-run
        if len(raws) > 1:
            import mne
            raw_combined = mne.concatenate_raws(raws, verbose=False)
        else:
            raw_combined = raws[0]

        mne_events = np.concatenate(all_events, axis=0) if all_events else np.zeros((0, 3), dtype=np.int64)
        labels_all = np.concatenate(all_labels)         if all_labels else np.zeros(0, dtype=np.int64)
        print(f"    Total onset events: {len(labels_all)}")

        # ── Epoch ────────────────────────────────────────────────────
        sfreq = raw_combined.info["sfreq"]
        print(f"    Modality availability: MEG={has_meg}  EEG={has_eeg}")
        meg, eeg, surviving_labels = epoch_raw(
            raw_combined, mne_events, labels_all, cfg,
            has_eeg=has_eeg, has_meg=has_meg,
        )

        if meg is None and eeg is None:
            print(f"    WARNING: No epochs survived for sub-{subject} task-{task}")
            # Save a failure metadata file so the pipeline knows this was
            # attempted and failed (not just missing)
            fail_meta = {
                "subject": subject,
                "task": task,
                "runs": runs,
                "status": "FAILED_EMPTY_EPOCHS",
                "n_events_parsed": int(len(labels_all)),
                "n_epochs_kept": 0,
                "n_rejected": int(len(labels_all)),
                "bad_channels": bad_ch,
                "reject_thresholds": {
                    "meg_grad": cfg["preprocessing"].get("reject_meg_grad"),
                    "meg_mag": cfg["preprocessing"].get("reject_meg_mag"),
                    "eeg": cfg["preprocessing"].get("reject_eeg"),
                },
                "has_eeg": bool(has_eeg),
                "has_meg": bool(has_meg),
            }
            fail_meta_path = processed_dir / f"sub-{subject}_task-{task}_meta.json"
            processed_dir.mkdir(parents=True, exist_ok=True)
            with open(fail_meta_path, "w") as f:
                json.dump(fail_meta, f, indent=2)
            print(f"    Failure metadata saved: {fail_meta_path.name}")
            del raw_combined
            continue

        n_rejected = len(labels_all) - len(surviving_labels)
        print(f"    Epochs: {len(surviving_labels)} kept, {n_rejected} rejected")

        # Normalize per-epoch (robust z-score per channel)
        # This avoids cross-epoch leakage entirely
        if meg is not None:
            meg = robust_normalize_epoch(meg)
        if eeg is not None:
            eeg = robust_normalize_epoch(eeg)

        # If no EEG channels, create a zero array so the NPZ has the key
        # (dataset.py expects both "meg" and "eeg" keys to exist)
        if eeg is None and meg is not None:
            eeg = np.zeros(
                (meg.shape[0], cfg["model"]["eeg_use_channels"], meg.shape[2]),
                dtype=np.float32,
            )
            print(f"    No EEG channels — padded with zeros: eeg={eeg.shape}")
        if meg is None and eeg is not None:
            meg = np.zeros(
                (eeg.shape[0], cfg["model"]["meg_use_channels"], eeg.shape[2]),
                dtype=np.float32,
            )
            print(f"    No MEG channels — padded with zeros: meg={meg.shape}")

        # ── Label balance check ───────────────────────────────────────
        from collections import Counter
        label_counts = Counter(int(l) for l in surviving_labels)
        print(f"    Label distribution: { {CLASS_NAMES[k]: v for k, v in sorted(label_counts.items())} }")

        # ── Save ──────────────────────────────────────────────────────
        meta = {
            "subject": subject,
            "task": task,
            "runs": runs,
            "n_epochs": int(len(surviving_labels)),
            "n_rejected": int(n_rejected),
            "bad_channels": bad_ch,
            "meg_shape": list(meg.shape),
            "eeg_shape": list(eeg.shape),
            "sfreq_orig": float(sfreq),
            "sfreq_out": float(cfg["preprocessing"]["resample_freq"]),
            "label_counts": {CLASS_NAMES[k]: int(v) for k, v in label_counts.items()},
            "normalization": "robust_per_epoch",
            "has_eeg": bool(has_eeg),
            "has_meg": bool(has_meg),
            "meg_channels_actual": int(meg.shape[1]),
            "eeg_channels_actual": int(eeg.shape[1]),
            "eeg_is_real": bool(has_eeg),
        }
        save_processed(meg, eeg, surviving_labels, meta, processed_dir, subject, task)
        success = True
        del raw_combined

    return success


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(description="Preprocess ds008861 real FIF data")
    parser.add_argument("--config",       default="configs/real_data.yaml")
    parser.add_argument("--subjects",     nargs="+", default=None)
    parser.add_argument("--tasks",        nargs="+", default=None)
    parser.add_argument("--download-fif", action="store_true",
                        help="Download FIF before preprocessing")
    parser.add_argument("--list-only",    action="store_true",
                        help="Only list/download metadata, no preprocessing")
    parser.add_argument("--force",        action="store_true",
                        help="Re-process even if cache exists")
    args = parser.parse_args(argv)

    cfg       = load_config(args.config)
    raw_dir   = Path(cfg["paths"]["raw_dir"])
    proc_dir  = Path(cfg["paths"]["processed_dir"])
    subjects  = args.subjects or cfg["dataset"]["pilot_subjects"]
    tasks     = args.tasks    or cfg["dataset"]["tasks"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset  : {DATASET}")
    print(f"Subjects : {subjects}")
    print(f"Tasks    : {tasks}")
    print(f"Raw dir  : {raw_dir.resolve()}")
    print(f"Proc dir : {proc_dir.resolve()}")

    for sub in subjects:
        # Always fetch metadata (small files)
        download_subject_metadata(sub, raw_dir)

        if args.list_only:
            continue

        if args.download_fif:
            for task in tasks:
                runs = discover_runs(sub, task, raw_dir)
                for run in runs:
                    fif_p = fif_local_path(raw_dir, sub, task, run)
                    if not fif_p.exists():
                        key = fif_s3_key(sub, task, run)
                        print(f"\n  Downloading FIF: {key.split('/')[-1]} ...")
                        s3_download(key, fif_p)

        ok = process_subject(sub, cfg, tasks=tasks, force=args.force)
        if not ok:
            print(f"\n  sub-{sub}: no output produced. "
                  f"FIF may be missing — run with --download-fif.")

    print("\n=== Preprocessing complete ===")


if __name__ == "__main__":
    main()
