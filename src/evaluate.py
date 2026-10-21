"""
evaluate.py
-----------
Evaluation utilities for Neuro-GRAPE.

Computes:
  - Per-class accuracy, precision, recall, F1
  - Per-group accuracy
  - Worst-group accuracy
  - Per-subject accuracy
  - Confusion matrix

Usage
-----
python src/evaluate.py --config configs/default.yaml --results-dir outputs/metrics
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import N_GROUPS, GROUP_NAMES, make_splits, make_dataloader
from src.models.fusion import build_model


CLASS_NAMES = ["pv", "nv", "pn", "nn"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean()) if len(labels) > 0 else float("nan")


def per_class_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 4,
) -> dict:
    """Return per-class precision, recall, F1, and support."""
    result = {}
    for c in range(n_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        support = (labels == c).sum()

        prec  = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        rec   = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1    = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float("nan")

        result[CLASS_NAMES[c]] = {
            "precision": float(prec),
            "recall":    float(rec),
            "f1":        float(f1),
            "support":   int(support),
        }
    return result


def macro_f1(preds: np.ndarray, labels: np.ndarray, n_classes: int = 4) -> float:
    metrics = per_class_metrics(preds, labels, n_classes)
    f1s = [v["f1"] for v in metrics.values() if not np.isnan(v["f1"])]
    return float(np.mean(f1s)) if f1s else float("nan")


def confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 4,
) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for p, l in zip(preds, labels):
        if 0 <= int(l) < n_classes and 0 <= int(p) < n_classes:
            cm[int(l), int(p)] += 1
    return cm


def per_group_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> dict:
    result = {}
    for k in range(N_GROUPS):
        mask = groups == k
        if mask.sum() == 0:
            result[GROUP_NAMES[k]] = {"accuracy": float("nan"), "n": 0}
            continue
        acc = accuracy(preds[mask], labels[mask])
        result[GROUP_NAMES[k]] = {"accuracy": acc, "n": int(mask.sum())}
    return result


def worst_group_accuracy(per_group: dict) -> float:
    accs = [v["accuracy"] for v in per_group.values()
            if not np.isnan(v["accuracy"]) and v["n"] > 0]
    return float(min(accs)) if accs else float("nan")


def per_subject_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    subjects: list[str],
) -> dict:
    result = {}
    unique = set(subjects)
    for sub in sorted(unique):
        mask = np.array([s == sub for s in subjects])
        if mask.sum() == 0:
            continue
        result[sub] = {
            "accuracy": accuracy(preds[mask], labels[mask]),
            "n": int(mask.sum()),
        }
    return result


# ---------------------------------------------------------------------------
# Full evaluation pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def full_evaluate(
    model,
    loader,
    device: str,
    n_classes: int = 4,
) -> dict:
    """Run model on loader and compute all metrics."""
    model.eval()

    all_preds: list[int] = []
    all_labels: list[int] = []
    all_groups: list[int] = []
    all_subjects: list[str] = []
    all_losses: list[float] = []

    for batch in loader:
        data = batch["data"].to(device)
        labels = batch["label"].to(device)
        group_ids = batch["group_id"]
        modalities = batch["modality"]
        subjects = batch["subject"]

        # Always use mixed-batch routing (handles padded channel dims)
        logits = model(data, list(modalities))

        losses = F.cross_entropy(logits, labels, reduction="none")
        preds = logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_groups.extend(group_ids.tolist())
        all_subjects.extend(subjects)
        all_losses.extend(losses.cpu().tolist())

    preds_arr = np.array(all_preds)
    labels_arr = np.array(all_labels)
    groups_arr = np.array(all_groups)

    pg = per_group_metrics(preds_arr, labels_arr, groups_arr)
    pcm = per_class_metrics(preds_arr, labels_arr, n_classes)
    ps = per_subject_metrics(preds_arr, labels_arr, all_subjects)
    cm = confusion_matrix(preds_arr, labels_arr, n_classes)

    return {
        "accuracy": accuracy(preds_arr, labels_arr),
        "macro_f1": macro_f1(preds_arr, labels_arr, n_classes),
        "per_class": pcm,
        "per_group": pg,
        "worst_group_accuracy": worst_group_accuracy(pg),
        "per_subject": ps,
        "confusion_matrix": cm.tolist(),
        "mean_loss": float(np.mean(all_losses)) if all_losses else float("nan"),
        "n_samples": len(preds_arr),
    }


# ---------------------------------------------------------------------------
# Compare strategies from saved results
# ---------------------------------------------------------------------------

def load_results(results_dir: Path) -> dict[str, dict]:
    """Load all result JSON files from results_dir."""
    results = {}
    for p in results_dir.glob("result_*.json"):
        with open(p) as f:
            r = json.load(f)
        key = p.stem.replace("result_", "")
        results[key] = r
    return results


def compare_strategies(results: dict[str, dict]) -> dict:
    """
    Compare metrics across strategies.

    Prefers test_metrics when the test set is non-empty; falls back to
    best_val_metrics so the table is never blank.
    """
    comparison = {}
    for tag, r in results.items():
        tm = r.get("test_metrics", {})
        bv = r.get("best_val_metrics", {})

        # Determine which source to use
        test_n = tm.get("n_samples", 0) or 0
        if test_n > 0:
            acc  = tm.get("accuracy", float("nan"))
            wg   = tm.get("worst_group_accuracy", float("nan"))
            gacc = tm.get("group_accuracy", {})
            src  = "test"
        else:
            # Fall back to best-val metrics
            acc  = bv.get("accuracy", float("nan"))
            wg   = bv.get("worst_group_accuracy", float("nan"))
            gacc = bv.get("group_accuracy", {})
            src  = "best_val (no test subjects)"

        comparison[tag] = {
            "strategy":    r.get("strategy", tag),
            "source":      src,
            "accuracy":    acc,
            "worst_group_acc": wg,
            "group_acc":   gacc,
            "best_epoch":  r.get("best_epoch", None),
        }
    return comparison


def print_comparison(comparison: dict) -> None:
    """Pretty-print strategy comparison table."""
    print("\n" + "="*76)
    print(f"{'Strategy':<28} {'Source':<22} {'Acc':>7} {'Worst-Grp':>10}")
    print("-"*76)
    for tag, m in sorted(comparison.items()):
        acc = m["accuracy"]
        wg  = m["worst_group_acc"]
        acc_str = f"{acc:.4f}" if not np.isnan(acc) else "   n/a"
        wg_str  = f"{wg:.4f}"  if not np.isnan(wg)  else "    n/a"
        src = m.get("source", "")[:21]
        print(f"  {tag:<26} {src:<22} {acc_str:>7} {wg_str:>10}")
    print("="*76)

    print("\nPer-group accuracy breakdown:")
    for tag, m in sorted(comparison.items()):
        print(f"\n  {tag}  [source: {m.get('source','')}]:")
        for gname, gacc in m.get("group_acc", {}).items():
            if not np.isnan(float(gacc)):
                print(f"    {gname:<20} {float(gacc):.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Neuro-GRAPE results")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results-dir", default="outputs/metrics")
    parser.add_argument("--checkpoint", default=None,
                        help="Specific checkpoint to evaluate (optional)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = Path(args.results_dir)

    # Load and compare saved results
    results = load_results(results_dir)
    if results:
        comparison = compare_strategies(results)
        print_comparison(comparison)

        # Save comparison
        comp_path = results_dir / "comparison.json"
        with open(comp_path, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"\nComparison saved to: {comp_path}")
    else:
        print(f"No result files found in {results_dir}")
        print("Run: python src/baselines.py --config configs/default.yaml")

    # Optionally re-evaluate from checkpoint
    if args.checkpoint and Path(args.checkpoint).exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(args.checkpoint, map_location=device)
        model = build_model(cfg).to(device)
        model.load_state_dict(ckpt["model_state"])

        processed_dir = Path(cfg["paths"]["processed_dir"])
        _, val_ds, test_ds = make_splits(processed_dir, cfg)
        ds = test_ds if args.split == "test" else val_ds
        loader = make_dataloader(ds, batch_size=32, shuffle=False)
        metrics = full_evaluate(model, loader, device)

        print(f"\nCheckpoint evaluation ({args.split}):")
        print(f"  Accuracy:     {metrics['accuracy']:.4f}")
        print(f"  Macro-F1:     {metrics['macro_f1']:.4f}")
        print(f"  Worst-group:  {metrics['worst_group_accuracy']:.4f}")
        for gname, gm in metrics["per_group"].items():
            print(f"  {gname:<20} acc={gm['accuracy']:.4f}  n={gm['n']}")


if __name__ == "__main__":
    main()
