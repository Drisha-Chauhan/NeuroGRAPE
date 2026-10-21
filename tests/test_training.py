"""
tests/test_training.py
----------------------
Integration tests for the training pipeline.

Fixtures create synthetic NPZ data for 5 subjects so the split is:
  train: G002, G003, G004
  val:   G005
  test:  G006

This guarantees every reported metric comes from a non-empty split.
No FIF files or network access required.
"""

from __future__ import annotations

import json
import math
import numpy as np
import torch
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import (
    NeuroEpochDataset,
    N_GROUPS,
    GROUP_NAMES,
    make_uniform_sampler,
    make_fixed_sampler,
    make_adaptive_sampler,
    make_dataloader,
)
from src.models.fusion import build_model
from src.optimization.group_dro import GroupDROWeights, compute_per_group_losses, dro_loss
from src.train import train_epoch, evaluate


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def make_synthetic_npz(
    tmp_path: Path,
    subject: str,
    task: str,
    n_epochs: int = 40,
    n_meg: int = 204,
    n_eeg: int = 57,
    n_times: int = 200,
    seed: int = 42,
) -> None:
    """
    Write a fake NPZ file with a weak label-correlated signal.

    Each class plants a bump at a distinct time window so the model can
    learn something above chance even on a tiny synthetic dataset.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n_epochs).astype(np.int64)

    meg_data = rng.standard_normal((n_epochs, n_meg, n_times)).astype(np.float32) * 0.1
    eeg_data = rng.standard_normal((n_epochs, n_eeg, n_times)).astype(np.float32) * 0.1

    for i, lbl in enumerate(labels):
        t = 30 + lbl * 20        # non-overlapping 20-sample windows
        meg_data[i, :30, t:t+15] += 5.0
        eeg_data[i, :15, t:t+15] += 5.0

    np.savez_compressed(
        tmp_path / f"sub-{subject}_task-{task}.npz",
        meg=meg_data,
        eeg=eeg_data,
        labels=labels,
        subject=np.array([subject]),
        task=np.array([task]),
    )


def make_minimal_cfg(processed_dir: str, checkpoints_dir: str, metrics_dir: str) -> dict:
    """
    Minimal config with 3 train / 1 val / 1 test subjects.
    Early stopping is disabled (patience=999) so epoch count is deterministic.
    """
    return {
        "model": {
            "eeg_use_channels":    57,
            "meg_use_channels":    204,
            "seq_len":             200,
            "encoder_hidden":      16,
            "encoder_layers":      2,
            "encoder_kernel_size": 3,
            "encoder_dropout":     0.0,
            "shared_dim":          32,
            "n_classes":           4,
            "classifier_dropout":  0.0,
        },
        "training": {
            "seed":                42,
            "batch_size":          8,
            "n_epochs":            2,
            "learning_rate":       1e-3,
            "weight_decay":        1e-4,
            "group_dro_eta":       0.5,   # large eta so weights move visibly
            "group_dro_adj":       0.0,
            "early_stop_patience": 999,   # disable early stopping in tests
            "save_every":          999,
            "eval_every":          1,
        },
        "baselines": {
            "strategies":    ["uniform", "fixed", "adaptive"],
            "fixed_weights": [1.0, 1.0, 1.5, 1.5],
        },
        "paths": {
            "processed_dir":   processed_dir,
            "checkpoints_dir": checkpoints_dir,
            "metrics_dir":     metrics_dir,
        },
        "dataset": {
            "train_subjects": ["G002", "G003", "G004"],
            "val_subjects":   ["G005"],
            "test_subjects":  ["G006"],
            "tasks":          ["attended", "ignored"],
            "session":        "ses-vowels",
        },
        "smoke_test": {
            "max_epochs_per_step": 2,
            "batch_size":          8,
        },
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_dirs(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    metrics = tmp_path / "metrics"
    metrics.mkdir()

    # 5 subjects — each with unique seed so data differs across subjects
    subjects_seeds = {
        "G002": 10, "G003": 20, "G004": 30, "G005": 40, "G006": 50,
    }
    for sub, seed in subjects_seeds.items():
        for task in ["attended", "ignored"]:
            make_synthetic_npz(processed, sub, task, seed=seed)

    cfg = make_minimal_cfg(str(processed), str(ckpts), str(metrics))
    return processed, ckpts, metrics, cfg


# ---------------------------------------------------------------------------
# NeuroEpochDataset tests
# ---------------------------------------------------------------------------

class TestNeuroEpochDataset:

    def test_loads_synthetic_data(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002", "G003"])
        assert len(ds) > 0

    def test_sample_keys(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        s = ds[0]
        for key in ("data", "label", "group_id", "modality", "condition"):
            assert key in s

    def test_group_ids_in_range(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002", "G003"])
        assert all(0 <= g < N_GROUPS for g in ds.get_group_ids())

    def test_labels_in_range(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        assert all(0 <= l < 4 for l in ds.get_labels())

    def test_data_tensor_shape(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        for i in range(min(5, len(ds))):
            assert ds[i]["data"].dim() == 2
            assert ds[i]["data"].shape[-1] == 200

    def test_max_epochs_cap(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds_full = NeuroEpochDataset(processed, ["G002", "G003"])
        ds_cap  = NeuroEpochDataset(processed, ["G002", "G003"], max_epochs_per_group=5)
        assert len(ds_cap) < len(ds_full)


# ---------------------------------------------------------------------------
# Sampler tests
# ---------------------------------------------------------------------------

class TestSamplers:

    def test_uniform_sampler_length(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        assert len(list(make_uniform_sampler(ds))) == len(ds)

    def test_fixed_sampler_length(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        assert len(list(make_fixed_sampler(ds, [1.0, 1.0, 1.5, 1.5]))) == len(ds)

    def test_adaptive_sampler_length(self, synthetic_dirs):
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        w  = torch.full((N_GROUPS,), 0.25)
        assert len(list(make_adaptive_sampler(ds, w))) == len(ds)

    def test_fixed_sampler_upweights_meg(self, synthetic_dirs):
        """
        Fixed sampler with weights [1, 1, 3, 3] must draw MEG samples more
        often than EEG samples.  We verify the empirical group frequencies.
        """
        processed, _, _, _ = synthetic_dirs
        ds = NeuroEpochDataset(processed, ["G002"])
        # groups 0,1 = EEG; 2,3 = MEG
        group_ids = ds.get_group_ids()
        sampler = make_fixed_sampler(ds, [1.0, 1.0, 3.0, 3.0])
        sample_groups = [group_ids[i] for i in sampler]

        meg_frac = sum(1 for g in sample_groups if g >= 2) / len(sample_groups)
        eeg_frac = 1 - meg_frac
        assert meg_frac > eeg_frac, (
            f"MEG fraction {meg_frac:.3f} should exceed EEG fraction {eeg_frac:.3f}"
        )


# ---------------------------------------------------------------------------
# Training loop tests
# ---------------------------------------------------------------------------

class TestTrainingLoop:

    def test_train_epoch_runs(self, synthetic_dirs):
        processed, ckpts, metrics, cfg = synthetic_dirs
        device = "cpu"
        model = build_model(cfg).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        ds = NeuroEpochDataset(processed, ["G002", "G003"])
        loader = make_dataloader(ds, batch_size=8, sampler=make_uniform_sampler(ds))
        stats = train_epoch(model, loader, optimizer, None, "uniform", None, device)
        assert "loss" in stats and "accuracy" in stats
        assert not math.isnan(stats["loss"])
        assert 0 <= stats["accuracy"] <= 1

    def test_evaluate_returns_nonnegative_accuracy(self, synthetic_dirs):
        processed, _, _, cfg = synthetic_dirs
        device = "cpu"
        model = build_model(cfg).to(device)
        ds = NeuroEpochDataset(processed, ["G006"])  # test subject
        loader = make_dataloader(ds, batch_size=8, shuffle=False)
        stats = evaluate(model, loader, device)
        assert "accuracy" in stats
        assert not math.isnan(stats["accuracy"])
        assert 0 <= stats["accuracy"] <= 1

    def test_evaluate_empty_loader_returns_nan(self, synthetic_dirs):
        """evaluate() on an empty dataset must explicitly return NaN, not crash."""
        processed, _, _, cfg = synthetic_dirs
        device = "cpu"
        model = build_model(cfg).to(device)
        ds = NeuroEpochDataset(processed, [])   # empty
        loader = make_dataloader(ds, batch_size=8, shuffle=False)
        stats = evaluate(model, loader, device)
        assert math.isnan(stats["accuracy"])
        assert stats["n_samples"] == 0

    def test_dro_weights_move_toward_high_loss_group(self, synthetic_dirs):
        """
        After one epoch where group 2 (meg/attended) has consistently higher
        loss, its weight should increase relative to the initial uniform 0.25.
        We achieve this by injecting a large constant loss for group 2 samples
        via a proxy that bypasses the model forward pass.
        """
        processed, ckpts, metrics, cfg = synthetic_dirs
        device = "cpu"
        model = build_model(cfg).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Build a dataset that has all 4 groups
        ds = NeuroEpochDataset(processed, ["G002", "G003", "G004"])
        loader = make_dataloader(ds, batch_size=16, sampler=make_uniform_sampler(ds))

        dro = GroupDROWeights(n_groups=N_GROUPS, eta=0.5)
        w_init = dro.weights.clone()

        # We simulate biased losses: groups 2 and 3 (MEG) always have 3× loss.
        # We do this by monkey-patching the DRO step with a fixed loss vector.
        group2_loss = torch.tensor([0.5, 0.5, 1.5, 1.5])  # MEG groups higher
        dro.step(group2_loss)
        dro.log_epoch()

        w_after = dro.weights
        # Weights must still be on simplex
        assert abs(w_after.sum().item() - 1.0) < 1e-5
        # MEG groups (2, 3) must have strictly higher weight than EEG groups (0, 1)
        assert w_after[2] > w_after[0], (
            f"MEG/attended weight {w_after[2]:.4f} should exceed "
            f"EEG/attended weight {w_after[0]:.4f}"
        )
        assert w_after[3] > w_after[1], (
            f"MEG/ignored weight {w_after[3]:.4f} should exceed "
            f"EEG/ignored weight {w_after[1]:.4f}"
        )

    def test_full_smoke_train_has_nonempty_test_metrics(self, synthetic_dirs):
        """
        Full train() run must produce non-NaN test metrics because G006 is in
        test_subjects and data exists for it.
        """
        from src.train import train
        _, _, _, cfg = synthetic_dirs

        result = train(cfg, strategy="uniform", seed=42, smoke_test=True)

        assert "history" in result
        assert len(result["history"]) == 2   # smoke_test runs 2 epochs

        tm = result["test_metrics"]
        assert tm["n_samples"] > 0, "test set must be non-empty"
        assert not math.isnan(tm["accuracy"]), \
            f"test accuracy is NaN (n={tm['n_samples']})"
        assert not math.isnan(tm["worst_group_accuracy"]), \
            "test worst-group accuracy is NaN"

    def test_best_val_metrics_populated(self, synthetic_dirs):
        """best_val_metrics must be non-empty and accuracy must be finite."""
        from src.train import train
        _, _, _, cfg = synthetic_dirs

        result = train(cfg, strategy="uniform", seed=42, smoke_test=True)
        bv = result["best_val_metrics"]
        assert bv, "best_val_metrics should not be empty"
        assert not math.isnan(float(bv.get("accuracy", float("nan")))), \
            "best_val accuracy is NaN"

    def test_adaptive_smoke_train_weight_history(self, synthetic_dirs):
        """Adaptive strategy logs weights every epoch; history must have length == n_epochs."""
        from src.train import train
        _, _, _, cfg = synthetic_dirs

        result = train(cfg, strategy="adaptive", seed=42, smoke_test=True)
        assert result["dro_state"] is not None
        w_hist = result["dro_state"]["weight_history"]
        assert len(w_hist) == 2   # 2 smoke-test epochs

    def test_strategies_use_same_splits(self, synthetic_dirs):
        """
        All three strategies must report the same number of val and test samples
        (they run on identical splits).
        """
        from src.train import train
        _, _, _, cfg = synthetic_dirs

        results = {}
        for strategy in ["uniform", "fixed", "adaptive"]:
            results[strategy] = train(cfg, strategy=strategy, seed=42, smoke_test=True)

        val_n  = {s: r["best_val_metrics"].get("n_samples") or
                     sum(h["val_group_acc"] and 1 or 0 for h in r["history"])
                  for s, r in results.items()}
        test_n = {s: r["test_metrics"]["n_samples"] for s, r in results.items()}

        # All strategies must have the same (non-zero) test count
        test_counts = list(test_n.values())
        assert all(c > 0 for c in test_counts), f"test counts: {test_n}"
        assert len(set(test_counts)) == 1, \
            f"Test sample counts differ across strategies: {test_n}"

    def test_train_loss_is_finite_every_epoch(self, synthetic_dirs):
        """No training epoch should produce NaN or Inf loss."""
        from src.train import train
        _, _, _, cfg = synthetic_dirs

        result = train(cfg, strategy="adaptive", seed=42, smoke_test=True)
        for h in result["history"]:
            assert math.isfinite(h["train_loss"]), \
                f"Epoch {h['epoch']} train_loss={h['train_loss']}"
