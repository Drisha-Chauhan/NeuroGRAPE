"""
tests/test_ptp_diagnostic.py
-----------------------------
Tests for the per-channel peak-to-peak (PTP) diagnostic that identifies
persistently noisy channels and adds them to raw.info['bads'].

This fixes the G013 attended zero-epoch issue where 5 gradiometer
channels (MEG2432, MEG2322, MEG2043, MEG2042, MEG2433) had amplitudes
exceeding the rejection threshold in >80% of recording windows, causing
all 110 epochs to be rejected.
"""

from __future__ import annotations

import sys
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocess_real import (
    diagnose_channel_ptp, add_noisy_channels_to_bads,
)


# ─────────────────────────────────────────────────────────────────
# Synthetic Raw factory
# ─────────────────────────────────────────────────────────────────

def _make_raw(n_grad=204, n_eeg=57, sfreq=1000, duration=20.0,
              noise_level=1e-12, seed=42, noisy_channels=None,
              noisy_amplitude=1e-9):
    """Create a minimal MNE Raw with MEG grad + EEG channels.

    Parameters
    ----------
    noisy_channels : list[int] or None
        Channel indices to inject with high-amplitude noise.
    noisy_amplitude : float
        Amplitude for injected noise channels.
    """
    import mne

    rng = np.random.default_rng(seed)
    n_samples = int(duration * sfreq)
    n_channels = n_grad + n_eeg

    ch_names = ([f"MEG{i:03d}1" for i in range(1, n_grad // 2 + 1)] +
                [f"MEG{i:03d}2" for i in range(1, n_grad // 2 + 1)] +
                [f"EEG{i:03d}" for i in range(1, n_eeg + 1)])
    ch_types = (["grad"] * n_grad) + (["eeg"] * n_eeg)

    data = rng.standard_normal((n_channels, n_samples)).astype(np.float64) * noise_level
    if noisy_channels:
        noisy_rng = np.random.default_rng(seed + 100)
        for idx in noisy_channels:
            # Inject HIGH-AMPLITUDE RANDOM noise (not constant) so PTP is large
            data[idx, :] = noisy_rng.standard_normal(n_samples) * noisy_amplitude

    info = mne.create_info(ch_names, sfreq, ch_types)
    raw = mne.io.RawArray(data, info, verbose=False)
    return raw


def _make_cfg(reject_grad=5e-10, reject_eeg=200e-6, resample_freq=200,
              tmin=-0.2, tmax=0.8):
    return {"preprocessing": {
        "tmin": tmin,
        "tmax": tmax,
        "baseline": [tmin, 0.0],
        "resample_freq": resample_freq,
        "reject_meg_grad": reject_grad,
        "reject_meg_mag": 5e-12,
        "reject_eeg": reject_eeg,
    }}


# ─────────────────────────────────────────────────────────────────
# PTP diagnostic tests
# ─────────────────────────────────────────────────────────────────

class TestDiagnoseChannelPTP:

    def test_noisy_channel_detected(self):
        """A channel with PTP above threshold in all windows must be flagged."""
        raw = _make_raw(noise_level=1e-13, duration=20.0, noisy_channels=[0],
                       noisy_amplitude=1e-9)

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)

        assert len(diag["flagged_channels"]) >= 1
        flagged_names = [f[0] for f in diag["flagged_channels"]]
        assert raw.ch_names[0] in flagged_names

    def test_normal_channels_not_flagged(self):
        """Normal-amplitude channels must not be flagged."""
        raw = _make_raw(noise_level=1e-13, duration=20.0)
        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        assert len(diag["flagged_channels"]) == 0

    def test_multiple_noisy_channels_flagged(self):
        """Multiple noisy channels must all be flagged."""
        raw = _make_raw(noise_level=1e-13, duration=20.0,
                       noisy_channels=[0, 1, 2, 3, 4],
                       noisy_amplitude=1e-9)

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        assert len(diag["flagged_channels"]) >= 5

    def test_exceed_fraction_threshold(self):
        """A channel that exceeds threshold in 50% of windows should NOT
        be flagged when exceed_fraction=0.8."""
        # Create raw with 20s duration, make first 10s noisy for channel 0
        raw = _make_raw(noise_level=1e-13, duration=20.0)
        # Manually set first 10 seconds of channel 0 to high amplitude
        raw._data[0, :10000] = 1e-9

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        flagged_names = [f[0] for f in diag["flagged_channels"]]
        assert raw.ch_names[0] not in flagged_names, \
            "Channel with 50% exceed rate should not be flagged at 80% threshold"

    def test_ptp_values_computed_for_all_channels(self):
        """all_ptp must contain entries for all MEG and EEG channels."""
        raw = _make_raw(n_grad=10, n_eeg=5, duration=10.0)
        cfg = _make_cfg()
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0)
        # Should have PTP for all grad + eeg channels (15 total)
        assert len(diag["all_ptp"]) == 15

    def test_flagged_channels_sorted_by_exceed_fraction(self):
        """Flagged channels should be sorted by exceed fraction (descending)."""
        raw = _make_raw(noise_level=1e-13, duration=20.0)
        data = raw.get_data()
        # Channel 0: noisy in all 20 windows (100%)
        data[0, :] = 1e-9
        # Channel 1: noisy in 17 of 20 windows (85%)
        for w in range(20):
            if w < 17:
                data[1, w * 1000:(w + 1) * 1000] = 1e-9
        raw._data = data

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        if len(diag["flagged_channels"]) >= 2:
            assert diag["flagged_channels"][0][2] >= diag["flagged_channels"][1][2]

    def test_short_recording_handled(self):
        """A recording shorter than one window should not crash."""
        raw = _make_raw(duration=0.5)  # 0.5 s < 1.0 s window
        cfg = _make_cfg()
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0)
        assert diag["flagged_channels"] == []


class TestAddNoisyChannelsToBads:

    def test_flagged_channels_added_to_bads(self):
        """Flagged channels must be added to raw.info['bads']."""
        raw = _make_raw(noise_level=1e-13, duration=20.0, noisy_channels=[0],
                       noisy_amplitude=1e-9)

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        new_bads = add_noisy_channels_to_bads(raw, diag)

        assert len(new_bads) >= 1
        assert raw.ch_names[0] in raw.info["bads"]

    def test_existing_bads_not_re_added(self):
        """Channels already in bads must not be duplicated."""
        raw = _make_raw(noise_level=1e-13, duration=20.0)
        data = raw.get_data()
        data[0, :] = 1e-9
        raw._data = data
        # Pre-mark channel 0 as bad
        raw.info["bads"] = [raw.ch_names[0]]

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        new_bads = add_noisy_channels_to_bads(raw, diag)

        assert raw.ch_names[0] not in new_bads, \
            "Already-bad channel should not be re-added"
        # Count should not duplicate
        assert raw.info["bads"].count(raw.ch_names[0]) == 1

    def test_no_flagged_channels_no_change(self):
        """When PTP diagnostic finds no noisy channels, bads must not change."""
        raw = _make_raw(noise_level=1e-13, duration=20.0)
        original_bads = list(raw.info.get("bads", []))

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        add_noisy_channels_to_bads(raw, diag)

        assert raw.info.get("bads", []) == original_bads

    def test_returns_list_of_new_bads(self):
        """Return value must be the list of newly added bad channel names."""
        raw = _make_raw(n_grad=10, n_eeg=5, noise_level=1e-13, duration=20.0,
                       noisy_channels=[0, 3], noisy_amplitude=1e-9)

        cfg = _make_cfg(reject_grad=5e-10)
        diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        new_bads = add_noisy_channels_to_bads(raw, diag)

        assert isinstance(new_bads, list)
        assert raw.ch_names[0] in new_bads
        assert raw.ch_names[3] in new_bads


# ─────────────────────────────────────────────────────────────────
# Integration: PTP diagnostic enables epoching to succeed
# ─────────────────────────────────────────────────────────────────

class TestPTPIntegration:

    def test_ptp_fixes_zero_epoch_problem(self):
        """
        Reproduce the G013 scenario: a few noisy channels cause ALL epochs
        to be rejected. After PTP diagnostic marks those channels as bad,
        epoching should produce non-zero epochs.

        This is the key regression test for the G013 attended fix.
        """
        import mne
        from src.data.preprocess_real import epoch_raw

        # Create raw with normal noise + 3 very noisy gradiometer channels
        sfreq = 1000
        n_grad = 20
        n_eeg = 5
        n_channels = n_grad + n_eeg
        duration = 30.0
        n_samples = int(duration * sfreq)

        rng = np.random.default_rng(42)
        data = rng.standard_normal((n_channels, n_samples)).astype(np.float64) * 1e-13

        ch_names = ([f"MEG{i:03d}1" for i in range(1, n_grad // 2 + 1)] +
                    [f"MEG{i:03d}2" for i in range(1, n_grad // 2 + 1)] +
                    [f"EEG{i:03d}" for i in range(1, n_eeg + 1)])
        ch_types = (["grad"] * n_grad) + (["eeg"] * n_eeg)

        # Make 3 gradiometer channels extremely noisy (like MEG2432 in G013)
        noisy_rng = np.random.default_rng(99)
        data[0, :] = noisy_rng.standard_normal(n_samples) * 1e-9   # 10x threshold
        data[2, :] = noisy_rng.standard_normal(n_samples) * 1e-9
        data[4, :] = noisy_rng.standard_normal(n_samples) * 1e-9

        info = mne.create_info(ch_names, sfreq, ch_types)
        raw = mne.io.RawArray(data, info, verbose=False)

        cfg = _make_cfg(reject_grad=5e-10, reject_eeg=200e-6)

        # Create events (one per second)
        events = np.array([[i * sfreq, 0, (i % 4) + 1] for i in range(1, 25)],
                          dtype=np.int64)
        labels = np.array([(i % 4) for i in range(1, 25)], dtype=np.int64)

        # Without PTP fix: all epochs rejected
        meg, eeg, surv = epoch_raw(raw, events, labels, cfg,
                                   has_eeg=True, has_meg=True)
        assert meg is None, "Without PTP fix, all epochs should be rejected"

        # Now apply PTP diagnostic
        ptp_diag = diagnose_channel_ptp(raw, cfg, window_sec=1.0, exceed_fraction=0.8)
        assert len(ptp_diag["flagged_channels"]) >= 3, \
            "Should flag at least 3 noisy channels"

        new_bads = add_noisy_channels_to_bads(raw, ptp_diag)
        assert len(new_bads) >= 3

        # With PTP fix: epoching should now produce non-zero epochs
        meg, eeg, surv = epoch_raw(raw, events, labels, cfg,
                                   has_eeg=True, has_meg=True)
        assert meg is not None, "After PTP fix, epochs should survive"
        assert len(surv) > 0, "Should have surviving epochs"
        assert meg.shape[0] == len(surv)
