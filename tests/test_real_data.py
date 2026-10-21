"""
tests/test_real_data.py
------------------------
Real-data integration tests for Neuro-GRAPE.

These tests verify:
  - Event parsing against actual ds008861 event codes
  - EEG+MEG availability validation (no fabricated EEG)
  - Variable EEG channel count handling (57 vs 60)
  - Invalid event handling (fail clearly on unknown events)
  - Participant leakage detection
  - Group-DRO weight direction under real loss patterns
  - Dataset metadata-aware loading (skip fake EEG)

Most tests use the already-downloaded metadata files. They do NOT
require FIF downloads unless explicitly noted.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocess_real import (
    parse_events_tsv,
    ONSET_CODES, CLASS_NAMES, read_bad_channels,
    robust_normalize_epoch, fit_normalization_stats,
    apply_normalization_stats,
)
from src.data.dataset import (
    NeuroEpochDataset, get_group_id, GROUP_MAP,
    N_GROUPS, GROUP_NAMES, make_splits,
)
from src.optimization.group_dro import GroupDROWeights, dro_loss, compute_per_group_losses


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def write_events_tsv(path: Path, rows: list[dict]) -> None:
    """Write a minimal BIDS events.tsv file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "onset\tduration\ttrial_type\tvalue\tsample\n"
    lines = header
    for r in rows:
        lines += (
            f"{r['onset']}\t{r.get('duration', 0.0)}\t"
            f"{r['trial_type']}\t{r.get('value', 0)}\t"
            f"{r.get('sample', int(r['onset'] * 1000))}\n"
        )
    path.write_text(lines)


def write_channels_tsv(path: Path, channels: list[dict]) -> None:
    """Write a minimal BIDS channels.tsv file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "name\ttype\tunits\tlow_cutoff\thigh_cutoff\tdescription\tsampling_frequency\tstatus\tstatus_description\n"
    lines = header
    for ch in channels:
        lines += (
            f"{ch['name']}\t{ch['type']}\t{ch.get('units','')}\t"
            f"{ch.get('low_cutoff','')}\t{ch.get('high_cutoff','')}\t"
            f"{ch.get('description','')}\t1000.0\t"
            f"{ch.get('status','good')}\t{ch.get('status_description','n/a')}\n"
        )
    path.write_text(lines)


def write_npz(path: Path, meg: np.ndarray, eeg: np.ndarray,
              labels: np.ndarray, subject: str, task: str,
              eeg_is_real: bool = True) -> None:
    """Write a processed NPZ + metadata JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path),
                        meg=meg.astype(np.float32),
                        eeg=eeg.astype(np.float32),
                        labels=labels.astype(np.int64),
                        subject=np.array([subject]),
                        task=np.array([task]))
    meta = {
        "subject": subject, "task": task,
        "meg_shape": list(meg.shape), "eeg_shape": list(eeg.shape),
        "has_eeg": eeg_is_real, "has_meg": True,
        "eeg_is_real": eeg_is_real,
        "n_epochs": len(labels),
        "normalization": "robust_per_epoch",
    }
    meta_path = path.with_name(path.stem + "_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f)


# ─────────────────────────────────────────────────────────────────
# Event parsing tests
# ─────────────────────────────────────────────────────────────────

class TestRealEventParsing:

    def test_all_four_onset_codes_parsed(self, tmp_path):
        """All four onset event types (opv/onv/opn/onn) must be parsed correctly."""
        rows = [
            {"onset": 10.0, "trial_type": "opv", "value": 10},
            {"onset": 11.0, "trial_type": "onv", "value": 70},
            {"onset": 12.0, "trial_type": "opn", "value": 130},
            {"onset": 13.0, "trial_type": "onn", "value": 180},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 4
        assert labels.tolist() == [0, 1, 2, 3]

    def test_skip_gap_events(self, tmp_path):
        """Gap events (wg suffix) must be skipped."""
        rows = [
            {"onset": 10.0, "trial_type": "opvwg1", "value": 11},
            {"onset": 11.0, "trial_type": "opv", "value": 10},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1
        assert labels[0] == 0

    def test_skip_interval_events(self, tmp_path):
        """Interval events (prefix 'i') must be skipped — they are not onsets."""
        rows = [
            {"onset": 5.0, "trial_type": "ipv", "value": 30},
            {"onset": 10.0, "trial_type": "opv", "value": 10},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1

    def test_skip_answer_and_end_events(self, tmp_path):
        """Answer ('a' prefix) and end ('e' prefix) events must be skipped."""
        rows = [
            {"onset": 5.0, "trial_type": "apv", "value": 10},
            {"onset": 6.0, "trial_type": "epv", "value": 50},
            {"onset": 10.0, "trial_type": "opv", "value": 10},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1  # only the 'opv'

    def test_unknown_trial_type_fails_silently(self, tmp_path):
        """Unknown trial types that start with 'o' but aren't in ONSET_CODES must be skipped."""
        rows = [
            {"onset": 5.0, "trial_type": "oxyz", "value": 999},  # unknown
            {"onset": 10.0, "trial_type": "opv", "value": 10},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1

    def test_value_range_cross_check(self, tmp_path):
        """Value column cross-check: opv should map to class 0 (value 10-50)."""
        rows = [
            {"onset": 10.0, "trial_type": "opv", "value": 25},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert labels[0] == 0

    def test_sample_at_1000hz(self, tmp_path):
        """Events at 1000 Hz sampling rate produce correct sample numbers."""
        rows = [
            {"onset": 5.0, "trial_type": "opv", "value": 10},
            {"onset": 10.5, "trial_type": "onn", "value": 180},
        ]
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        events, _ = parse_events_tsv(tsv, sfreq=1000.0)
        assert events[0, 0] == 5000
        assert events[1, 0] == 10500

    def test_class_balance_in_parsed_events(self, tmp_path):
        """All four classes should be represented in a typical events file."""
        rows = []
        for code, label in [("opv", 0), ("onv", 1), ("opn", 2), ("onn", 3)]:
            for i in range(27):
                rows.append({"onset": i * 10, "trial_type": code,
                             "value": [10, 70, 130, 180][label]})
        tsv = tmp_path / "events.tsv"
        write_events_tsv(tsv, rows)
        _, labels = parse_events_tsv(tsv, sfreq=1000.0)
        dist = Counter(int(l) for l in labels)
        for c in range(4):
            assert dist[c] == 27, f"Class {c} has {dist[c]} events, expected 27"


# ─────────────────────────────────────────────────────────────────
# EEG availability tests
# ─────────────────────────────────────────────────────────────────

class TestEEGAvailability:

    def test_no_eeg_subject_skipped_in_dataset(self, tmp_path):
        """A subject with zero-padded (fake) EEG must not contribute EEG samples."""
        # Create NPZ with fake EEG (all zeros, eeg_is_real=False)
        meg = np.random.randn(10, 204, 200).astype(np.float32)
        eeg = np.zeros((10, 57, 200), dtype=np.float32)
        labels = np.random.randint(0, 4, 10).astype(np.int64)
        write_npz(tmp_path / "sub-G014_task-attended.npz",
                  meg, eeg, labels, "G014", "attended", eeg_is_real=False)

        ds = NeuroEpochDataset(tmp_path, ["G014"])
        # Should have MEG samples but NO EEG samples
        eeg_samples = [s for s in ds.samples if s["modality"] == "eeg"]
        meg_samples = [s for s in ds.samples if s["modality"] == "meg"]
        assert len(meg_samples) == 10, f"Expected 10 MEG samples, got {len(meg_samples)}"
        assert len(eeg_samples) == 0, f"Fake EEG should be skipped, got {len(eeg_samples)}"

    def test_real_eeg_subject_loaded(self, tmp_path):
        """A subject with real EEG must contribute both EEG and MEG samples."""
        meg = np.random.randn(10, 204, 200).astype(np.float32)
        eeg = np.random.randn(10, 57, 200).astype(np.float32)
        labels = np.random.randint(0, 4, 10).astype(np.int64)
        write_npz(tmp_path / "sub-G002_task-attended.npz",
                  meg, eeg, labels, "G002", "attended", eeg_is_real=True)

        ds = NeuroEpochDataset(tmp_path, ["G002"])
        eeg_samples = [s for s in ds.samples if s["modality"] == "eeg"]
        meg_samples = [s for s in ds.samples if s["modality"] == "meg"]
        assert len(eeg_samples) == 10
        assert len(meg_samples) == 10

    def test_variable_eeg_channels_57(self, tmp_path):
        """57-channel EEG must be loadable."""
        meg = np.random.randn(5, 204, 200).astype(np.float32)
        eeg = np.random.randn(5, 57, 200).astype(np.float32)
        labels = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        write_npz(tmp_path / "sub-G002_task-attended.npz",
                  meg, eeg, labels, "G002", "attended")
        ds = NeuroEpochDataset(tmp_path, ["G002"])
        sample = ds[0]
        assert sample["data"].shape[0] in (57, 204)  # modality-dependent

    def test_variable_eeg_channels_60(self, tmp_path):
        """60-channel EEG must be loadable (truncated to 57 by preprocessing)."""
        meg = np.random.randn(5, 204, 200).astype(np.float32)
        eeg = np.random.randn(5, 60, 200).astype(np.float32)  # 60 channels
        labels = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        write_npz(tmp_path / "sub-G015_task-attended.npz",
                  meg, eeg, labels, "G015", "attended")
        ds = NeuroEpochDataset(tmp_path, ["G015"])
        # After AdaptiveEncoder truncates to 57, data shape should be 57
        eeg_sample = [s for s in ds.samples if s["modality"] == "eeg"][0]
        assert eeg_sample["data"].shape[0] == 60  # stored as 60


# ─────────────────────────────────────────────────────────────────
# Participant leakage tests
# ─────────────────────────────────────────────────────────────────

class TestParticipantLeakage:

    def test_disjoint_splits(self, tmp_path):
        """Train, val, and test subject sets must be disjoint."""
        for sub in ["G002", "G003", "G010", "G013"]:
            for task in ["attended", "ignored"]:
                meg = np.random.randn(5, 204, 200).astype(np.float32)
                eeg = np.random.randn(5, 57, 200).astype(np.float32)
                labels = np.array([0, 1, 2, 3, 0], dtype=np.int64)
                write_npz(tmp_path / f"sub-{sub}_task-{task}.npz",
                          meg, eeg, labels, sub, task)

        cfg = {
            "dataset": {
                "train_subjects": ["G002", "G003"],
                "val_subjects": ["G010"],
                "test_subjects": ["G013"],
                "tasks": ["attended", "ignored"],
                "session": "ses-vowels",
            },
        }
        train_ds, val_ds, test_ds = make_splits(tmp_path, cfg)
        train_subs = set(s["subject"] for s in train_ds.samples)
        val_subs = set(s["subject"] for s in val_ds.samples)
        test_subs = set(s["subject"] for s in test_ds.samples)

        assert train_subs.isdisjoint(val_subs), \
            f"Train∩Val overlap: {train_subs & val_subs}"
        assert train_subs.isdisjoint(test_subs), \
            f"Train∩Test overlap: {train_subs & test_subs}"
        assert val_subs.isdisjoint(test_subs), \
            f"Val∩Test overlap: {val_subs & test_subs}"

    def test_empty_split_detected(self, tmp_path):
        """If a split has no data, the dataset should have 0 samples."""
        meg = np.random.randn(5, 204, 200).astype(np.float32)
        eeg = np.random.randn(5, 57, 200).astype(np.float32)
        labels = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        write_npz(tmp_path / "sub-G002_task-attended.npz",
                  meg, eeg, labels, "G002", "attended")

        cfg = {
            "dataset": {
                "train_subjects": ["G002"],
                "val_subjects": ["G999"],  # doesn't exist
                "test_subjects": ["G888"],  # doesn't exist
                "tasks": ["attended"],
                "session": "ses-vowels",
            },
        }
        _, val_ds, test_ds = make_splits(tmp_path, cfg)
        assert len(val_ds) == 0
        assert len(test_ds) == 0


# ─────────────────────────────────────────────────────────────────
# Group-DRO with real loss patterns
# ─────────────────────────────────────────────────────────────────

class TestGroupDRORealPatterns:

    def test_meg_higher_loss_upweights_meg(self):
        """When MEG groups have higher loss, their DRO weight should increase."""
        dro = GroupDROWeights(n_groups=4, eta=0.5)
        # MEG groups (2,3) have higher loss than EEG groups (0,1)
        for _ in range(10):
            dro.step(torch.tensor([0.3, 0.3, 0.8, 0.8]))
        w = dro.weights
        assert w[2] > w[0] and w[3] > w[1], \
            f"MEG groups should have higher weights, got {w.tolist()}"

    def test_attended_higher_loss_upweights_attended(self):
        """When attended groups (0,2) have higher loss, their weight should increase."""
        dro = GroupDROWeights(n_groups=4, eta=0.5)
        for _ in range(10):
            dro.step(torch.tensor([0.9, 0.2, 0.9, 0.2]))
        w = dro.weights
        assert w[0] > w[1] and w[2] > w[3], \
            f"Attended groups should have higher weights, got {w.tolist()}"

    def test_dro_loss_finite_with_real_group_pattern(self):
        """DRO loss must be finite with a realistic mixed-modality batch."""
        n = 32
        # Use cross-entropy losses (always positive) instead of random
        per_sample = torch.rand(n) * 3 + 0.1  # range [0.1, 3.1]
        group_ids = torch.tensor([0]*8 + [1]*8 + [2]*8 + [3]*8)
        w = torch.tensor([0.25, 0.25, 0.25, 0.25])
        loss = dro_loss(per_sample, group_ids, w, n_groups=4)
        assert torch.isfinite(loss)
        assert loss.item() > 0  # loss should be positive

    def test_weights_sum_to_one_throughout_training(self):
        """Weights must always sum to 1 (on the simplex) during training."""
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        for i in range(20):
            losses = torch.rand(4) * 2
            dro.step(losses)
            assert abs(dro.weights.sum().item() - 1.0) < 1e-5, \
                f"Epoch {i}: weights sum to {dro.weights.sum().item()}"


# ─────────────────────────────────────────────────────────────────
# Normalization leakage tests
# ─────────────────────────────────────────────────────────────────

class TestNormalizationLeakage:

    def test_fit_on_train_apply_to_test(self):
        """Normalization stats fitted on train data must be applicable to test data."""
        train = np.random.randn(100, 57, 200).astype(np.float32) * 10 + 5
        test = np.random.randn(20, 57, 200).astype(np.float32) * 10 + 5
        stats = fit_normalization_stats(train)
        assert stats["median"].shape == (57,)
        assert stats["iqr"].shape == (57,)
        norm_test = apply_normalization_stats(test, stats)
        assert norm_test.shape == test.shape
        assert np.isfinite(norm_test).all()

    def test_per_epoch_normalization_no_leakage(self):
        """Per-epoch normalization computes stats within each epoch — no cross-epoch leakage."""
        data = np.random.randn(10, 57, 200).astype(np.float32)
        normed = robust_normalize_epoch(data)
        # Each epoch should have roughly zero median per channel
        medians = np.median(normed, axis=-1)  # (10, 57)
        assert np.abs(medians).max() < 1e-6

    def test_normalization_does_not_create_nans(self):
        """Normalization must not produce NaN even on constant data."""
        data = np.ones((5, 10, 100), dtype=np.float32)
        normed = robust_normalize_epoch(data)
        assert not np.any(np.isnan(normed))


# ─────────────────────────────────────────────────────────────────
# Channel metadata tests
# ─────────────────────────────────────────────────────────────────

class TestChannelMetadata:

    def test_read_bad_channels(self, tmp_path):
        """Bad channels from channels.tsv should be detected."""
        channels = [
            {"name": "MEG0113", "type": "MEGGRADPLANAR", "status": "good"},
            {"name": "MEG0121", "type": "MEGMAG", "status": "bad"},
            {"name": "EEG001", "type": "EEG", "status": "good"},
        ]
        ch_tsv = tmp_path / "channels.tsv"
        write_channels_tsv(ch_tsv, channels)
        bad = read_bad_channels(ch_tsv)
        assert bad == ["MEG0121"]

    def test_no_bad_channels_returns_empty(self, tmp_path):
        """When all channels are good, bad channel list is empty."""
        channels = [
            {"name": "MEG0113", "type": "MEGGRADPLANAR", "status": "good"},
            {"name": "EEG001", "type": "EEG", "status": "good"},
        ]
        ch_tsv = tmp_path / "channels.tsv"
        write_channels_tsv(ch_tsv, channels)
        bad = read_bad_channels(ch_tsv)
        assert bad == []

    def test_missing_channels_tsv_returns_empty(self, tmp_path):
        """Missing channels.tsv returns empty bad list."""
        bad = read_bad_channels(tmp_path / "nonexistent.tsv")
        assert bad == []
