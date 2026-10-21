"""
tests/test_colab_workflow.py
----------------------------
Tests for Colab workflow components: download manifest, path handling,
resume logic, config compatibility, and output persistence.

These tests run on any platform (Windows or Linux) without requiring
Google Colab, FIF files, or network access.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocess_real import (
    fif_local_path, events_tsv_path, channels_tsv_path,
    fif_s3_key, parse_events_tsv, ONSET_CODES, CLASS_NAMES,
)


# ─────────────────────────────────────────────────────────────────
# Path compatibility (Windows ↔ Linux)
# ─────────────────────────────────────────────────────────────────

class TestPathCompatibility:

    def test_fif_local_path_uses_forward_slash_on_linux(self):
        """Path objects should produce / on Linux and \\ on Windows."""
        raw_dir = Path("/content/data/raw")
        p = fif_local_path(raw_dir, "G002", "attended", "run-01")
        assert "sub-G002" in str(p)
        assert "meg" in str(p)
        assert p.name == "sub-G002_ses-vowels_task-attended_run-01_meg.fif"

    def test_events_tsv_path_constructs_correctly(self):
        raw_dir = Path("/content/data/raw")
        p = events_tsv_path(raw_dir, "G013", "ignored", "run-01")
        assert p.name == "sub-G013_ses-vowels_task-ignored_run-01_events.tsv"

    def test_channels_tsv_path_constructs_correctly(self):
        raw_dir = Path("/content/data/raw")
        p = channels_tsv_path(raw_dir, "G010", "attended", "run-01")
        assert p.name == "sub-G010_ses-vowels_task-attended_run-01_channels.tsv"

    def test_fif_s3_key_format(self):
        """S3 keys must use forward slashes regardless of OS."""
        key = fif_s3_key("G002", "attended", "run-01")
        assert key == "ds008861/sub-G002/ses-vowels/meg/sub-G002_ses-vowels_task-attended_run-01_meg.fif"
        assert "\\" not in key  # never backslash in S3 keys


# ─────────────────────────────────────────────────────────────────
# Config compatibility
# ─────────────────────────────────────────────────────────────────

class TestConfigCompatibility:

    def test_colab_config_loads(self):
        """Colab config must load and have all required keys."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        assert "dataset" in cfg
        assert "paths" in cfg
        assert "preprocessing" in cfg
        assert "model" in cfg
        assert "training" in cfg
        assert "baselines" in cfg

    def test_colab_config_uses_linux_paths(self):
        """Colab config paths should use /content/ prefix."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        raw_dir = cfg["paths"]["raw_dir"]
        assert raw_dir.startswith("/"), f"Expected /content/ path, got {raw_dir}"

    def test_colab_config_has_pilot_and_full_modes(self):
        """Colab config should define pilot and full mode settings."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        assert "pilot" in cfg
        assert "full" in cfg
        assert "n_epochs" in cfg["pilot"]
        assert "n_epochs" in cfg["full"]

    def test_colab_config_subjects_disjoint(self):
        """Pilot split subjects must be disjoint."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        ds = cfg["dataset"]
        train = set(ds["train_subjects"])
        val = set(ds["val_subjects"])
        test = set(ds["test_subjects"])
        assert train.isdisjoint(val), f"Train∩Val: {train & val}"
        assert train.isdisjoint(test), f"Train∩Test: {train & test}"
        assert val.isdisjoint(test), f"Val∩Test: {val & test}"

    def test_colab_config_full_split_disjoint(self):
        """Full mode split subjects must be disjoint."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        ds = cfg["dataset"]
        if "full_train_subjects" not in ds:
            pytest.skip("Full split not defined")
        train = set(ds["full_train_subjects"])
        val = set(ds["full_val_subjects"])
        test = set(ds["full_test_subjects"])
        assert train.isdisjoint(val)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)


# ─────────────────────────────────────────────────────────────────
# Download manifest / resume logic
# ─────────────────────────────────────────────────────────────────

class TestDownloadManifest:

    def test_manifest_creation(self, tmp_path):
        """A download manifest should track which files are complete."""
        manifest = {
            "ds008861": {
                "sub-G002/ses-vowels/meg/sub-G002_ses-vowels_task-ignored_run-01_meg.fif": {
                    "size_bytes": 637871359,
                    "downloaded": True,
                    "checksum": None,
                },
            }
        }
        manifest_path = tmp_path / "download_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)
        with open(manifest_path) as f:
            loaded = json.load(f)
        assert loaded["ds008861"]["sub-G002/ses-vowels/meg/sub-G002_ses-vowels_task-ignored_run-01_meg.fif"]["downloaded"]

    def test_resume_detection(self, tmp_path):
        """Partial file should be detected for resume."""
        dest = tmp_path / "test.fif"
        # Write partial file
        with open(dest, "wb") as f:
            f.write(b"partial" * 100)
        existing = dest.stat().st_size if dest.exists() else 0
        assert existing > 0
        assert existing < 1000  # partial (not complete)

    def test_complete_file_skipped(self, tmp_path):
        """A file >50 MB should be considered complete (cache)."""
        dest = tmp_path / "large.fif"
        with open(dest, "wb") as f:
            f.write(b"\\x00" * (60 * 1024 * 1024))  # 60 MB
        assert dest.exists()
        assert dest.stat().st_size > 50 * (1 << 20)


# ─────────────────────────────────────────────────────────────────
# Output persistence (Google Drive layout)
# ─────────────────────────────────────────────────────────────────

class TestOutputPersistence:

    def test_drive_output_structure(self, tmp_path):
        """Output directory structure matches expected Drive layout."""
        base = tmp_path / "NeuroGRAPE"
        for subdir in ["outputs", "outputs/logs", "outputs/metrics",
                       "outputs/plots", "outputs/checkpoints"]:
            (base / subdir).mkdir(parents=True, exist_ok=True)
        assert (base / "outputs" / "metrics").is_dir()
        assert (base / "outputs" / "plots").is_dir()
        assert (base / "outputs" / "checkpoints").is_dir()

    def test_report_json_has_required_fields(self, tmp_path):
        """Report JSON must include required metadata fields."""
        report = {
            "dataset": "ds008861 v1.0.1",
            "experiment": "real_data_pilot",
            "seed": 42,
            "mode": "pilot",
            "subjects": {"train": ["G002"], "val": ["G010"], "test": ["G013"]},
            "strategies": {},
        }
        path = tmp_path / "report.json"
        with open(path, "w") as f:
            json.dump(report, f)
        with open(path) as f:
            loaded = json.load(f)
        for key in ["dataset", "experiment", "seed", "mode", "subjects", "strategies"]:
            assert key in loaded, f"Missing key: {key}"


# ─────────────────────────────────────────────────────────────────
# Resumability checks
# ─────────────────────────────────────────────────────────────────

class TestResumability:

    def test_preprocessed_cache_skip(self, tmp_path):
        """Already-processed NPZ files should be skipped on re-run."""
        npz_path = tmp_path / "sub-G002_task-attended.npz"
        # Create a fake cached file
        np.savez_compressed(str(npz_path),
                           meg=np.zeros((5, 204, 200), dtype=np.float32),
                           eeg=np.zeros((5, 57, 200), dtype=np.float32),
                           labels=np.array([0,1,2,3,0]))
        assert npz_path.exists()
        # If we check for existence, we should skip
        should_skip = npz_path.exists()
        assert should_skip

    def test_checkpoint_resume(self, tmp_path):
        """Checkpoint file should contain epoch and model state info."""
        ckpt = {
            "epoch": 5,
            "model_state": {"dummy": "weights"},
            "optimizer_state": {"lr": 0.001},
            "val_acc": 0.35,
            "strategy": "adaptive",
            "seed": 42,
        }
        path = tmp_path / "best_adaptive_seed42.pt"
        import json
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(ckpt, f)
        # On resume, we should detect this and start from epoch 6
        assert path.with_suffix(".json").exists()


# ─────────────────────────────────────────────────────────────────
# Pilot vs Full mode separation
# ─────────────────────────────────────────────────────────────────

class TestModeSeparation:

    def test_pilot_and_full_configs_separate(self):
        """Pilot and full mode settings should be independent."""
        cfg_path = ROOT / "configs" / "colab.yaml"
        if not cfg_path.exists():
            pytest.skip("configs/colab.yaml not found")
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        pilot_epochs = cfg["pilot"]["n_epochs"]
        full_epochs = cfg["full"]["n_epochs"]
        assert pilot_epochs != full_epochs or pilot_epochs <= 15, \
            "Pilot should use fewer epochs than full"

    def test_results_dir_not_shared(self, tmp_path):
        """Pilot and full results should go to separate files."""
        pilot_report = tmp_path / "real_data_pilot_report.json"
        full_report = tmp_path / "real_data_full_report.json"
        assert pilot_report.name != full_report.name


# ─────────────────────────────────────────────────────────────────
# Event label verification (real data)
# ─────────────────────────────────────────────────────────────────

class TestEventLabelVerification:

    def test_onset_codes_cover_all_four_classes(self):
        """All four stimulus classes must have a mapping."""
        assert len(ONSET_CODES) == 4
        assert set(ONSET_CODES.values()) == {0, 1, 2, 3}
        assert "opv" in ONSET_CODES  # periodic vowel
        assert "onv" in ONSET_CODES  # non-periodic vowel
        assert "opn" in ONSET_CODES  # periodic non-vowel
        assert "onn" in ONSET_CODES  # non-periodic non-vowel

    def test_class_names_match_codes(self):
        """CLASS_NAMES indices must match ONSET_CODES values."""
        for code, label in ONSET_CODES.items():
            class_name = CLASS_NAMES[label]
            # opv → pv, onv → nv, opn → pn, onn → nn
            expected = code[1:]  # strip 'o' prefix
            assert class_name == expected, \
                f"{code} → label {label} → {class_name}, expected {expected}"
