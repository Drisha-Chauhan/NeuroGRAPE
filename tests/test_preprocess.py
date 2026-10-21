"""
tests/test_preprocess.py
------------------------
Unit tests for preprocessing utilities.

Tests run on synthetic data to avoid needing real FIF files.
"""

import numpy as np
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocess import (
    parse_events_tsv,
    _robust_normalize,
    value_to_class,
    ONSET_EVENT_CODES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_events_tsv(tmp_path, rows: list[dict]) -> Path:
    """Write a minimal BIDS events.tsv file."""
    tsv = tmp_path / "events.tsv"
    header = "onset\tduration\ttrial_type\tvalue\tsample\n"
    lines = header
    for r in rows:
        lines += (
            f"{r['onset']}\t{r.get('duration', 0.0)}\t"
            f"{r['trial_type']}\t{r.get('value', 0)}\t"
            f"{r.get('sample', int(r['onset'] * 1000))}\n"
        )
    tsv.write_text(lines)
    return tsv


# ---------------------------------------------------------------------------
# value_to_class
# ---------------------------------------------------------------------------

class TestValueToClass:
    def test_pv_range(self):
        for v in [10, 25, 50]:
            assert value_to_class(v) == 0

    def test_nv_range(self):
        for v in [60, 80, 100]:
            assert value_to_class(v) == 1

    def test_pn_range(self):
        for v in [110, 130, 150]:
            assert value_to_class(v) == 2

    def test_nn_range(self):
        for v in [160, 180, 200]:
            assert value_to_class(v) == 3

    def test_out_of_range(self):
        assert value_to_class(5) is None
        assert value_to_class(240) is None  # buttonpress code


# ---------------------------------------------------------------------------
# parse_events_tsv
# ---------------------------------------------------------------------------

class TestParseEventsTsv:
    def test_basic_parsing(self, tmp_path):
        rows = [
            {"onset": 10.0, "trial_type": "opv",  "value": 10},
            {"onset": 11.0, "trial_type": "onv",  "value": 70},
            {"onset": 12.0, "trial_type": "opn",  "value": 130},
            {"onset": 13.0, "trial_type": "onn",  "value": 180},
        ]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 4
        assert labels.tolist() == [0, 1, 2, 3]

    def test_skip_gap_events(self, tmp_path):
        rows = [
            {"onset": 10.0, "trial_type": "opvwg1", "value": 11},
            {"onset": 11.0, "trial_type": "opv",    "value": 10},
        ]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1
        assert labels[0] == 0

    def test_skip_buttonpress(self, tmp_path):
        rows = [
            {"onset": 5.0,  "trial_type": "buttonpress", "value": 240},
            {"onset": 10.0, "trial_type": "opv",          "value": 10},
        ]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1

    def test_skip_interval_events(self, tmp_path):
        rows = [
            {"onset": 5.0,  "trial_type": "ipv",  "value": 30},  # interval
            {"onset": 10.0, "trial_type": "opv",   "value": 10},
        ]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 1

    def test_sample_computation(self, tmp_path):
        rows = [{"onset": 5.0, "trial_type": "opv", "value": 10}]
        tsv = make_events_tsv(tmp_path, rows)
        events, _ = parse_events_tsv(tsv, sfreq=1000.0)
        assert events[0, 0] == 5000  # 5.0 s * 1000 Hz

    def test_mne_event_id_1indexed(self, tmp_path):
        """MNE expects event_id starting from 1."""
        rows = [{"onset": 1.0, "trial_type": "opv", "value": 10}]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        # event_id in MNE events array should be label + 1
        assert events[0, 2] == labels[0] + 1

    def test_empty_file(self, tmp_path):
        rows = []
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 0
        assert len(labels) == 0

    def test_all_non_onset(self, tmp_path):
        rows = [
            {"onset": 1.0, "trial_type": "ann", "value": 27},
            {"onset": 2.0, "trial_type": "inn", "value": 180},
            {"onset": 3.0, "trial_type": "enn", "value": 200},
        ]
        tsv = make_events_tsv(tmp_path, rows)
        events, labels = parse_events_tsv(tsv, sfreq=1000.0)
        assert len(events) == 0


# ---------------------------------------------------------------------------
# _robust_normalize
# ---------------------------------------------------------------------------

class TestRobustNormalize:
    def test_shape_preserved(self):
        data = np.random.randn(10, 57, 200).astype(np.float32)
        out = _robust_normalize(data)
        assert out.shape == data.shape

    def test_no_nans(self):
        data = np.random.randn(5, 10, 100).astype(np.float32)
        out = _robust_normalize(data)
        assert not np.any(np.isnan(out))

    def test_constant_channel_no_nan(self):
        """A constant channel should not produce NaN (eps in denominator)."""
        data = np.ones((3, 4, 50), dtype=np.float32)
        out = _robust_normalize(data)
        assert not np.any(np.isnan(out))

    def test_reduces_scale(self):
        """Output should have smaller variance than input (normalized)."""
        data = np.random.randn(20, 10, 200).astype(np.float32) * 1000
        out = _robust_normalize(data)
        assert np.abs(out).max() < np.abs(data).max()
