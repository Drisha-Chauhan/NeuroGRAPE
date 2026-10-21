"""
run_smoke_experiment.py
-----------------------
Corrected smoke experiment with synthetic data.

Split (5 subjects, no leakage):
  train  : G002, G003, G004   (3 subjects)
  val    : G005               (1 subject)
  test   : G006               (1 subject)

Signal design:
  Each class plants a 5-unit bump in a *non-overlapping* 20-sample window
  on the first 30 MEG channels and 15 EEG channels.  Low background noise
  (0.1 std) makes the bump clearly detectable.  Subjects receive different
  random seeds so generalisation across subjects is non-trivial.

Changes vs previous version:
  - test_subjects is non-empty → test metrics are never NaN.
  - Each strategy is seeded identically via train() → set_seed(seed).
  - Result JSON now contains best_val_metrics and final_val_metrics
    in addition to test_metrics.
  - Plots use val fallback when test group_accuracy is absent.
  - Final table reports source (test / best_val) alongside accuracy.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def make_synthetic_data(
    processed_dir: Path,
    subjects: list[str],
    n_epochs: int = 80,
    n_meg: int = 204,
    n_eeg: int = 57,
    n_times: int = 200,
    base_seed: int = 0,
) -> None:
    """
    Generate one NPZ per (subject, task).

    Each subject uses base_seed + subject_index as its RNG seed so data
    varies between subjects (realistic cross-subject generalisation scenario).
    Signal: class k → non-overlapping bump at time window [30+k*20, 30+k*20+15].
    """
    for idx, sub in enumerate(subjects):
        rng = np.random.default_rng(base_seed + idx * 100)
        for task in ["attended", "ignored"]:
            labels = rng.integers(0, 4, n_epochs).astype(np.int64)
            meg = (rng.standard_normal((n_epochs, n_meg, n_times)) * 0.1).astype(np.float32)
            eeg = (rng.standard_normal((n_epochs, n_eeg, n_times)) * 0.1).astype(np.float32)
            for i, lbl in enumerate(labels):
                t = 30 + lbl * 20          # distinct, non-overlapping windows
                meg[i, :30, t:t + 15] += 5.0
                eeg[i, :15, t:t + 15] += 5.0
            np.savez_compressed(
                processed_dir / f"sub-{sub}_task-{task}.npz",
                meg=meg, eeg=eeg, labels=labels,
                subject=np.array([sub]), task=np.array([task]),
            )
    print(f"  Synthetic data written for {len(subjects)} subjects × 2 tasks")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    smoke_dir   = ROOT / "outputs" / "smoke_experiment"
    processed   = smoke_dir / "processed"
    ckpts       = smoke_dir / "checkpoints"
    metrics_dir = smoke_dir / "metrics"
    plots_dir   = smoke_dir / "plots"
    for d in [processed, ckpts, metrics_dir, plots_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── 5 subjects: 3 train / 1 val / 1 test ─────────────────────────────
    ALL_SUBJECTS = ["G002", "G003", "G004", "G005", "G006"]
    print("Generating synthetic data …")
    make_synthetic_data(processed, ALL_SUBJECTS, n_epochs=80, base_seed=42)

    # ── Config ────────────────────────────────────────────────────────────
    cfg = {
        "model": {
            "eeg_use_channels":    57,
            "meg_use_channels":    204,
            "seq_len":             200,
            "encoder_hidden":      32,
            "encoder_layers":      3,
            "encoder_kernel_size": 5,
            "encoder_dropout":     0.1,
            "shared_dim":          64,
            "n_classes":           4,
            "classifier_dropout":  0.2,
        },
        "training": {
            "seed":                42,
            "batch_size":          32,
            "n_epochs":            15,
            "learning_rate":       1e-3,
            "weight_decay":        1e-4,
            "group_dro_eta":       0.05,
            "group_dro_adj":       0.0,
            # Disable file-based early stopping in the smoke run;
            # we use the in-memory best-model logic instead.
            "early_stop_patience": 999,
            "save_every":          999,
            "eval_every":          1,
        },
        "baselines": {
            "strategies":    ["uniform", "fixed", "adaptive"],
            "fixed_weights": [1.0, 1.0, 1.5, 1.5],
        },
        "smoke_test": {
            "max_epochs_per_step": 15,
            "batch_size":          32,
        },
        "paths": {
            "processed_dir":   str(processed),
            "checkpoints_dir": str(ckpts),
            "metrics_dir":     str(metrics_dir),
            "plots_dir":       str(plots_dir),
        },
        "dataset": {
            "train_subjects": ["G002", "G003", "G004"],
            "val_subjects":   ["G005"],
            "test_subjects":  ["G006"],           # ← always non-empty
            "tasks":          ["attended", "ignored"],
            "session":        "ses-vowels",
        },
    }

    from src.baselines import run_baselines
    from src.plot_results import (
        plot_learning_curves,
        plot_worst_group_curves,
        plot_weight_trajectories,
        plot_group_accuracy_comparison,
        plot_confusion_matrices,
        plot_runtime_comparison,
    )
    from src.evaluate import compare_strategies, print_comparison

    print("\n" + "=" * 70)
    print("SMOKE EXPERIMENT  —  3 strategies × 15 epochs × synthetic data")
    print("  train: G002 G003 G004   val: G005   test: G006")
    print("=" * 70)

    t0 = time.time()
    # smoke_test=False so best-model checkpoint is saved to disk and
    # test is evaluated from best-val in-memory state (not final epoch).
    results = run_baselines(
        cfg,
        strategies=["uniform", "fixed", "adaptive"],
        seed=42,
        smoke_test=False,
    )
    total_time = time.time() - t0

    # ── Plots ─────────────────────────────────────────────────────────────
    print("\nGenerating plots …")
    plot_learning_curves(results, plots_dir)
    plot_worst_group_curves(results, plots_dir)
    plot_weight_trajectories(results, plots_dir)
    plot_group_accuracy_comparison(results, plots_dir)
    plot_confusion_matrices(results, plots_dir)
    plot_runtime_comparison(results, plots_dir)

    # ── Comparison table ──────────────────────────────────────────────────
    comparison = compare_strategies(results)
    print_comparison(comparison)

    # ── Verify no NaN in reported metrics ─────────────────────────────────
    print("\nNaN-check on reported metrics:")
    all_ok = True
    for tag, m in comparison.items():
        acc_ok = not math.isnan(float(m["accuracy"]))
        wg_ok  = not math.isnan(float(m["worst_group_acc"]))
        status = "OK" if acc_ok and wg_ok else "FAIL"
        if not (acc_ok and wg_ok):
            all_ok = False
        print(f"  [{status}] {tag}  acc={m['accuracy']}  worst_group={m['worst_group_acc']}")
    if all_ok:
        print("  All metrics are finite — no NaN reported.")
    else:
        print("  WARNING: NaN values remain in some metrics.")

    # ── Detailed per-epoch table ───────────────────────────────────────────
    print("\nDetailed per-epoch results:")
    for tag, r in sorted(results.items()):
        h = r.get("history", [])
        best_ep = r.get("best_epoch", -1)
        print(f"\n  {tag}  (best val at epoch {best_ep + 1}):")
        print(f"  {'Ep':>3}  {'TrAcc':>7}  {'ValAcc':>7}  {'WrstGrp':>9}  {'Weights'}")
        for row in h:
            w = row.get("group_weights")
            if w:
                w_str = "[" + " ".join(f"{x:.2f}" for x in w) + "]"
            else:
                w_str = "uniform"
            marker = " *" if row["epoch"] == best_ep else "  "
            print(
                f"{marker} {row['epoch']+1:>3}  "
                f"{row['train_acc']:>7.4f}  "
                f"{row['val_acc']:>7.4f}  "
                f"{row['val_worst_group_acc']:>9.4f}  "
                f"{w_str}"
            )
        # Print test metrics
        tm = r["test_metrics"]
        bv = r.get("best_val_metrics", {})
        print(f"  Test   acc={tm['accuracy']:.4f}  "
              f"worst-group={tm['worst_group_accuracy']:.4f}  "
              f"n={tm['n_samples']}")
        print(f"  BestVal acc={bv.get('accuracy', float('nan')):.4f}  "
              f"worst-group={bv.get('worst_group_accuracy', float('nan')):.4f}")

    # ── Summary JSON ──────────────────────────────────────────────────────
    summary: dict = {
        "experiment":        "smoke_synthetic_v2",
        "n_epochs":          15,
        "subjects":          {"train": 3, "val": 1, "test": 1},
        "total_wall_time_s": round(total_time, 1),
        "seed":              42,
        "nan_check_passed":  all_ok,
        "strategies":        {},
    }
    for tag, r in results.items():
        h    = r.get("history", [])
        tm   = r["test_metrics"]
        bv   = r.get("best_val_metrics", {})
        fv   = r.get("final_val_metrics", {})
        dro  = r.get("dro_state")
        summary["strategies"][tag] = {
            "best_epoch":          r.get("best_epoch"),
            "best_val_acc":        round(float(bv.get("accuracy", float("nan"))), 4),
            "best_val_wg":         round(float(bv.get("worst_group_accuracy", float("nan"))), 4),
            "final_val_acc":       round(float(fv.get("accuracy", float("nan"))), 4),
            "test_acc":            round(float(tm["accuracy"]), 4),
            "test_wg":             round(float(tm["worst_group_accuracy"]), 4),
            "test_n":              tm["n_samples"],
            "test_group_acc":      tm.get("group_accuracy", {}),
            "dro_final_weights":   dro["q"] if dro else None,
        }

    out_path = ROOT / "outputs" / "smoke_experiment_summary_v2.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Smoke experiment done in {total_time:.1f}s")
    print(f"Summary : {out_path}")
    print(f"Plots   : {plots_dir.resolve()}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
