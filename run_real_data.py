"""
run_real_data.py
----------------
End-to-end real-data pipeline for Neuro-GRAPE.

Executes the following stages sequentially, stopping on any error:

  A. Metadata inspection (S3, no FIF download)
  B. FIF download for pilot subjects (resumable)
  C. Preprocessing (MNE → NPZ)
  D. Label and tensor validation
  E. Forward/backward sanity check
  F. Training (uniform, fixed, adaptive)
  G. Evaluation + plots + JSON results

Usage:
  python run_real_data.py                    # full pipeline
  python run_real_data.py --skip-download   # reuse existing FIFs
  python run_real_data.py --stage preprocess # run only up to preprocessing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────
# Stage A: Metadata inspection
# ─────────────────────────────────────────────────────────────────

def stage_a_inspect(cfg: dict) -> dict:
    """Inspect all pilot subjects' metadata from S3 without downloading FIFs."""
    from src.data.preprocess_real import (
        download_subject_metadata, read_bad_channels,
        channels_tsv_path, events_tsv_path,
        parse_events_tsv, CLASS_NAMES,
    )
    raw_dir = Path(cfg["paths"]["raw_dir"])
    pilot_subjects = cfg["dataset"]["pilot_subjects"]
    print(f"\n{'='*70}")
    print("STAGE A: METADATA INSPECTION")
    print(f"  Subjects: {pilot_subjects}")
    print(f"{'='*70}")

    audit = {}
    for sub in pilot_subjects:
        download_subject_metadata(sub, raw_dir)

        sub_audit = {}
        for task in cfg["dataset"]["tasks"]:
            ch_tsv = channels_tsv_path(raw_dir, sub, task, "run-01")
            ev_tsv = events_tsv_path(raw_dir, sub, task, "run-01")

            bad_ch = read_bad_channels(ch_tsv)

            import csv
            ch_types: dict[str, int] = {}
            if ch_tsv.exists():
                with open(ch_tsv) as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                ch_types = dict(Counter(r.get("type", "") for r in rows))
            n_eeg = ch_types.get("EEG", 0)
            n_meg_grad = ch_types.get("MEGGRADPLANAR", 0)
            n_meg_mag = ch_types.get("MEGMAG", 0)

            # Parse events
            sfreq = 1000.0  # known from README
            events, labels = parse_events_tsv(ev_tsv, sfreq)
            label_dist = Counter(int(l) for l in labels)
            label_dict = {CLASS_NAMES[k]: v for k, v in sorted(label_dist.items())}

            sub_audit[task] = {
                "n_eeg_channels": n_eeg,
                "n_meg_grad": n_meg_grad,
                "n_meg_mag": n_meg_mag,
                "bad_channels": bad_ch,
                "n_onset_events": len(labels),
                "label_distribution": label_dict,
                "has_eeg": n_eeg > 0,
                "has_meg": n_meg_grad > 0,
            }
            print(f"  sub-{sub} task-{task}: EEG={n_eeg}ch, "
                  f"MEG_grad={n_meg_grad}ch, "
                  f"bad={len(bad_ch)}, "
                  f"onsets={len(labels)}, "
                  f"labels={label_dict}")
        audit[sub] = sub_audit

    # Save audit
    out = Path(cfg["paths"]["metrics_dir"]) / "metadata_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\n  Audit saved: {out}")

    # Verify all pilot subjects have EEG+MEG
    all_ok = True
    for sub, tasks in audit.items():
        for task, info in tasks.items():
            if not info["has_eeg"] or not info["has_meg"]:
                print(f"  WARNING: sub-{sub} task-{task} missing EEG or MEG!")
                all_ok = False
    if all_ok:
        print("  All pilot subjects have EEG+MEG. OK.")
    else:
        print("  WARNING: Some subjects missing a modality.")
    return audit


# ─────────────────────────────────────────────────────────────────
# Stage B: FIF download
# ─────────────────────────────────────────────────────────────────

def stage_b_download(cfg: dict, skip_download: bool = False) -> None:
    """Download FIF files for all pilot subjects (resumable)."""
    from src.data.preprocess_real import (
        s3_download, fif_s3_key, fif_local_path,
        discover_runs, download_subject_metadata,
    )
    raw_dir = Path(cfg["paths"]["raw_dir"])
    subjects = cfg["dataset"]["pilot_subjects"]
    tasks = cfg["dataset"]["tasks"]

    print(f"\n{'='*70}")
    print("STAGE B: FIF DOWNLOAD")
    print(f"{'='*70}")

    if skip_download:
        print("  --skip-download: skipping FIF downloads")
        for sub in subjects:
            for task in tasks:
                runs = discover_runs(sub, task, raw_dir)
                for run in runs:
                    fp = fif_local_path(raw_dir, sub, task, run)
                    if fp.exists():
                        print(f"  [ok] {fp.name} ({fp.stat().st_size/(1<<20):.0f} MB)")
                    else:
                        print(f"  [MISSING] {fp.name}")
        return

    for sub in subjects:
        download_subject_metadata(sub, raw_dir)
        for task in tasks:
            runs = discover_runs(sub, task, raw_dir)
            for run in runs:
                dest = fif_local_path(raw_dir, sub, task, run)
                if dest.exists() and dest.stat().st_size > 100 * (1 << 20):
                    print(f"  [cache] {dest.name} ({dest.stat().st_size/(1<<20):.0f} MB)")
                    continue
                key = fif_s3_key(sub, task, run)
                print(f"\n  Downloading {dest.name} ...")
                s3_download(key, dest)


# ─────────────────────────────────────────────────────────────────
# Stage C: Preprocessing
# ─────────────────────────────────────────────────────────────────

def stage_c_preprocess(cfg: dict) -> None:
    """Preprocess all pilot subjects."""
    from src.data.preprocess_real import process_subject
    subjects = cfg["dataset"]["pilot_subjects"]
    tasks = cfg["dataset"]["tasks"]

    print(f"\n{'='*70}")
    print("STAGE C: PREPROCESSING")
    print(f"{'='*70}")

    for sub in subjects:
        ok = process_subject(sub, cfg, tasks=tasks)
        if not ok:
            print(f"  WARNING: sub-{sub} produced no output!")


# ─────────────────────────────────────────────────────────────────
# Stage D: Label and tensor validation
# ─────────────────────────────────────────────────────────────────

def stage_d_validate(cfg: dict) -> dict:
    """Validate processed NPZ files: shapes, labels, finite values, class balance."""
    processed_dir = Path(cfg["paths"]["processed_dir"])
    subjects = cfg["dataset"]["pilot_subjects"]
    tasks = cfg["dataset"]["tasks"]

    print(f"\n{'='*70}")
    print("STAGE D: TENSOR & LABEL VALIDATION")
    print(f"{'='*70}")

    all_valid = {}
    for sub in subjects:
        for task in tasks:
            npz_path = processed_dir / f"sub-{sub}_task-{task}.npz"
            if not npz_path.exists():
                print(f"  [MISSING] {npz_path.name}")
                continue

            d = np.load(str(npz_path), allow_pickle=True)
            meg = d["meg"]
            eeg = d["eeg"]
            labels = d["labels"]

            # Shape checks
            assert meg.ndim == 3, f"MEG must be 3D, got {meg.shape}"
            assert eeg.ndim == 3, f"EEG must be 3D, got {eeg.shape}"
            assert labels.ndim == 1, f"labels must be 1D, got {labels.shape}"
            assert meg.shape[0] == eeg.shape[0] == labels.shape[0], \
                f"Mismatch: meg={meg.shape[0]} eeg={eeg.shape[0]} labels={labels.shape[0]}"

            # Finite values
            meg_finite = np.isfinite(meg).all()
            eeg_finite = np.isfinite(eeg).all()
            labels_in_range = all(0 <= int(l) <= 3 for l in labels)

            # Class balance
            label_dist = Counter(int(l) for l in labels)
            min_class = min(label_dist.values()) if label_dist else 0

            # Time dimension
            n_times = meg.shape[2]
            expected_times = int(
                (cfg["preprocessing"]["tmax"] - cfg["preprocessing"]["tmin"])
                * cfg["preprocessing"]["resample_freq"]
            ) + 1

            ok = meg_finite and eeg_finite and labels_in_range and min_class > 0
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] sub-{sub} task-{task}: "
                  f"MEG={meg.shape} EEG={eeg.shape} labels={label_dist} "
                  f"finite={'Y' if meg_finite and eeg_finite else 'N'} "
                  f"min_class={min_class} n_times={n_times}(exp={expected_times})")

            all_valid[f"sub-{sub}_task-{task}"] = {
                "meg_shape": list(meg.shape),
                "eeg_shape": list(eeg.shape),
                "label_dist": dict(label_dist),
                "meg_finite": bool(meg_finite),
                "eeg_finite": bool(eeg_finite),
                "labels_in_range": bool(labels_in_range),
                "min_class": int(min_class),
                "n_times": int(n_times),
                "expected_times": int(expected_times),
                "valid": bool(ok),
            }

    # Save validation report
    out = Path(cfg["paths"]["metrics_dir"]) / "tensor_validation.json"
    with open(out, "w") as f:
        json.dump(all_valid, f, indent=2)
    print(f"\n  Validation report: {out}")

    all_ok = all(v["valid"] for v in all_valid.values())
    if not all_ok:
        print("  VALIDATION FAILED — fix before proceeding!")
        sys.exit(1)
    print("  All tensors valid. OK.")
    return all_valid


# ─────────────────────────────────────────────────────────────────
# Stage E: Forward/backward sanity check
# ─────────────────────────────────────────────────────────────────

def stage_e_forward_backward(cfg: dict) -> None:
    """One-batch forward/backward test on real data."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.data.dataset import NeuroEpochDataset, make_dataloader
    from src.models.fusion import build_model
    from src.optimization.group_dro import GroupDROWeights, dro_loss
    from src.data.dataset import N_GROUPS

    print(f"\n{'='*70}")
    print("STAGE E: FORWARD/BACKWARD SANITY CHECK")
    print(f"{'='*70}")

    processed_dir = Path(cfg["paths"]["processed_dir"])
    train_subjects = cfg["dataset"]["train_subjects"]
    ds = NeuroEpochDataset(processed_dir, train_subjects)
    if len(ds) == 0:
        print("  ERROR: No training samples found!")
        sys.exit(1)

    loader = make_dataloader(ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    batch = next(iter(loader))
    print(f"  Batch: data={batch['data'].shape}, labels={batch['label'].shape}, "
          f"groups={batch['group_id'].tolist()}")
    print(f"  Modalities in batch: {set(batch['modality'])}")

    device = "cpu"
    model = build_model(cfg).to(device)
    data = batch["data"].to(device)
    labels = batch["label"].to(device)
    group_ids = batch["group_id"].to(device)
    modalities = list(batch["modality"])

    # Forward
    logits = model(data, modalities)
    print(f"  Forward: logits={logits.shape}")
    assert logits.shape[0] == data.shape[0]
    assert logits.shape[1] == cfg["model"]["n_classes"]
    assert torch.isfinite(logits).all(), "Logits contain NaN/Inf!"

    # Loss + backward
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                  for p in model.parameters() if p.requires_grad)
    print(f"  Loss: {loss.item():.4f}  Backward grads finite: {grad_ok}")
    assert grad_ok, "Gradients contain NaN/Inf!"

    # DRO loss test
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    dro = GroupDROWeights(n_groups=N_GROUPS, eta=cfg["training"]["group_dro_eta"])
    dro_loss_val = dro_loss(per_sample, group_ids, dro.weights, N_GROUPS)
    print(f"  DRO loss (uniform weights): {dro_loss_val.item():.4f}")
    assert torch.isfinite(dro_loss_val), "DRO loss is NaN/Inf!"

    print("  Forward/backward check PASSED.")


# ─────────────────────────────────────────────────────────────────
# Stage F: Training
# ─────────────────────────────────────────────────────────────────

def stage_f_train(cfg: dict) -> dict:
    """Train all three strategies."""
    from src.baselines import run_baselines
    strategies = cfg["baselines"]["strategies"]
    seed = cfg["training"]["seed"]
    n_epochs = cfg["training"]["n_epochs"]

    print(f"\n{'='*70}")
    print("STAGE F: TRAINING")
    print(f"  Strategies: {strategies}")
    print(f"  Epochs: {n_epochs}  Seed: {seed}")
    print(f"{'='*70}")

    results = run_baselines(
        cfg,
        strategies=strategies,
        seed=seed,
        smoke_test=False,
    )
    return results


# ─────────────────────────────────────────────────────────────────
# Stage G: Evaluation + plots + JSON
# ─────────────────────────────────────────────────────────────────

def stage_g_evaluate(cfg: dict, results: dict) -> None:
    """Generate plots, comparison table, and save final JSON report."""
    from src.plot_results import (
        plot_learning_curves, plot_worst_group_curves,
        plot_weight_trajectories, plot_group_accuracy_comparison,
        plot_confusion_matrices, plot_runtime_comparison,
    )
    from src.evaluate import compare_strategies, print_comparison

    plots_dir = Path(cfg["paths"]["plots_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("STAGE G: EVALUATION & PLOTS")
    print(f"{'='*70}")

    # Plots
    plot_learning_curves(results, plots_dir)
    plot_worst_group_curves(results, plots_dir)
    plot_weight_trajectories(results, plots_dir)
    plot_group_accuracy_comparison(results, plots_dir)
    plot_confusion_matrices(results, plots_dir)
    plot_runtime_comparison(results, plots_dir)

    # Comparison table
    comparison = compare_strategies(results)
    print_comparison(comparison)

    # NaN check
    print("\nNaN check on reported metrics:")
    all_ok = True
    for tag, m in comparison.items():
        acc_ok = not math.isnan(float(m["accuracy"]))
        wg_ok = not math.isnan(float(m["worst_group_acc"]))
        status = "OK" if acc_ok and wg_ok else "FAIL"
        if not (acc_ok and wg_ok):
            all_ok = False
        print(f"  [{status}] {tag}  acc={m['accuracy']}  worst_group={m['worst_group_acc']}")

    # Full report
    report = {
        "dataset": "ds008861 v1.0.1",
        "experiment": "real_data_pilot",
        "config_file": "configs/real_data.yaml",
        "seed": cfg["training"]["seed"],
        "n_epochs": cfg["training"]["n_epochs"],
        "subjects": {
            "train": cfg["dataset"]["train_subjects"],
            "val": cfg["dataset"]["val_subjects"],
            "test": cfg["dataset"]["test_subjects"],
        },
        "limitation": "Only 2 training participants — results are not generalizable.",
        "nan_check_passed": all_ok,
        "strategies": {},
    }
    for tag, r in results.items():
        tm = r["test_metrics"]
        bv = r.get("best_val_metrics", {})
        fv = r.get("final_val_metrics", {})
        report["strategies"][tag] = {
            "best_epoch": r.get("best_epoch"),
            "best_val_acc": round(float(bv.get("accuracy", float("nan"))), 4),
            "best_val_wg": round(float(bv.get("worst_group_accuracy", float("nan"))), 4),
            "final_val_acc": round(float(fv.get("accuracy", float("nan"))), 4),
            "test_acc": round(float(tm["accuracy"]), 4),
            "test_wg": round(float(tm["worst_group_accuracy"]), 4),
            "test_n": tm["n_samples"],
            "test_group_acc": tm.get("group_accuracy", {}),
            "dro_weights": r["dro_state"]["q"] if r.get("dro_state") else None,
        }

    out = metrics_dir / "real_data_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report: {out}")
    print(f"  Plots:  {plots_dir.resolve()}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Real-data Neuro-GRAPE pipeline")
    parser.add_argument("--config", default="configs/real_data.yaml")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip FIF download stage (reuse existing files)")
    parser.add_argument("--stage", default="all",
                        choices=["inspect", "download", "preprocess",
                                 "validate", "forward", "train", "all"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Config: {args.config}")
    print(f"Train subjects: {cfg['dataset']['train_subjects']}")
    print(f"Val subjects:   {cfg['dataset']['val_subjects']}")
    print(f"Test subjects:  {cfg['dataset']['test_subjects']}")

    t0 = time.time()

    if args.stage in ("inspect", "all"):
        stage_a_inspect(cfg)

    if args.stage in ("download", "all"):
        stage_b_download(cfg, skip_download=args.skip_download)

    if args.stage in ("preprocess", "all"):
        stage_c_preprocess(cfg)

    if args.stage in ("validate", "all"):
        stage_d_validate(cfg)

    if args.stage in ("forward", "all"):
        stage_e_forward_backward(cfg)

    if args.stage in ("train", "all"):
        results = stage_f_train(cfg)
        stage_g_evaluate(cfg, results)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"Pipeline complete in {elapsed:.0f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
