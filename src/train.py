"""
train.py
--------
Training loop for Neuro-GRAPE with configurable sampling strategy.

Supports three strategies:
  uniform  : each sample drawn with equal probability
  fixed    : fixed per-group weights (up-weights MEG groups by default)
  adaptive : Group-DRO adaptive weights updated each epoch

Changes vs v1
~~~~~~~~~~~~~
- Early stopping with configurable patience (default 5 epochs).
- Result JSON now stores both ``best_val_metrics`` (checkpoint epoch) and
  ``final_val_metrics`` (last epoch) separately, in addition to test metrics.
- Best model is loaded for test evaluation even in smoke-test mode (in-memory,
  no file I/O required).
- Seed is reset at the start of each call so strategies are comparable.
- test_stats is never allowed to be NaN-filled when test_ds is non-empty.

Usage
-----
python src/train.py --config configs/default.yaml --strategy adaptive --seed 42
python src/train.py --config configs/default.yaml --smoke-test
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import (
    N_GROUPS,
    GROUP_NAMES,
    NeuroEpochDataset,
    make_splits,
    make_uniform_sampler,
    make_fixed_sampler,
    make_adaptive_sampler,
    make_dataloader,
)
from src.models.fusion import build_model
from src.optimization.group_dro import (
    GroupDROWeights,
    compute_per_group_losses,
    dro_loss,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))


def load_checkpoint(path: Path, model: nn.Module, optimizer, device: str) -> dict:
    ckpt = torch.load(str(path), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


# ---------------------------------------------------------------------------
# One training epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader,
    optimizer,
    criterion: nn.Module,
    strategy: str,
    dro_weights: GroupDROWeights | None,
    device: str,
) -> dict:
    """Run one training epoch. Returns per-epoch statistics dict."""
    model.train()
    total_loss = 0.0
    correct = 0
    n_samples = 0

    group_losses = torch.zeros(N_GROUPS)
    group_counts = torch.zeros(N_GROUPS)

    for batch in loader:
        data = batch["data"].to(device)
        labels = batch["label"].to(device)
        group_ids = batch["group_id"].to(device)
        modalities = batch["modality"]

        logits = model(data, list(modalities))
        per_sample_losses = F.cross_entropy(logits, labels, reduction="none")

        if strategy == "adaptive" and dro_weights is not None:
            loss = dro_loss(
                per_sample_losses, group_ids, dro_weights.weights, N_GROUPS
            )
        else:
            loss = per_sample_losses.mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        n_samples += len(labels)

        with torch.no_grad():
            for k in range(N_GROUPS):
                mask = group_ids == k
                if mask.any():
                    group_losses[k] += per_sample_losses[mask].mean().item()
                    group_counts[k] += 1

    # Average per-group losses over batches
    per_group_avg = torch.full((N_GROUPS,), float("nan"))
    for k in range(N_GROUPS):
        if group_counts[k] > 0:
            per_group_avg[k] = group_losses[k] / group_counts[k]

    # Update DRO weights after completing the epoch.
    # Order is: step() updates _q from this epoch's losses, then log_epoch()
    # records the newly updated weights and the EMA that was updated inside step().
    if strategy == "adaptive" and dro_weights is not None:
        dro_weights.step(per_group_avg)
        dro_weights.log_epoch()   # records post-step weights (correct for plotting)

    return {
        "loss": total_loss / max(n_samples, 1),
        "accuracy": correct / max(n_samples, 1),
        "per_group_loss": per_group_avg.tolist(),
        # weights *after* this epoch's update (or None for non-adaptive)
        "group_weights": (dro_weights.weights.tolist() if dro_weights else None),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: str,
) -> dict:
    """Evaluate model; return metrics dict. Never returns NaN if loader is non-empty."""
    model.eval()
    total_loss = 0.0
    correct = 0
    n_samples = 0

    all_preds: list[int] = []
    all_labels: list[int] = []
    all_groups: list[int] = []

    for batch in loader:
        data = batch["data"].to(device)
        labels = batch["label"].to(device)
        group_ids = batch["group_id"]
        modalities = batch["modality"]

        logits = model(data, list(modalities))
        losses = F.cross_entropy(logits, labels, reduction="none")
        preds = logits.argmax(dim=-1)

        total_loss += losses.sum().item()
        correct += (preds == labels).sum().item()
        n_samples += len(labels)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_groups.extend(group_ids.tolist())

    if n_samples == 0:
        # Empty loader — return explicit NaN dict so callers can detect it
        return {
            "loss": float("nan"),
            "accuracy": float("nan"),
            "group_accuracy": {},
            "worst_group_accuracy": float("nan"),
            "n_samples": 0,
        }

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_groups = np.array(all_groups)

    group_acc: dict[str, float] = {}
    for k in range(N_GROUPS):
        mask = all_groups == k
        if mask.sum() > 0:
            group_acc[GROUP_NAMES[k]] = float((all_preds[mask] == all_labels[mask]).mean())

    worst_group_acc = min(group_acc.values()) if group_acc else float("nan")

    return {
        "loss": total_loss / n_samples,
        "accuracy": correct / n_samples,
        "group_accuracy": group_acc,
        "worst_group_accuracy": worst_group_acc,
        "n_samples": n_samples,
    }


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------

def train(
    cfg: dict,
    strategy: str = "adaptive",
    seed: int = 42,
    smoke_test: bool = False,
    resume_from: str | None = None,
    extra_tag: str = "",
) -> dict:
    """
    Full training run for one strategy.

    Returns result dict with keys:
      history            : list of per-epoch dicts
      best_val_metrics   : metrics at the best-validation epoch
      final_val_metrics  : metrics at the last epoch
      test_metrics       : metrics on the test set (from best-val model)
      dro_state          : Group-DRO state dict (adaptive only)
      best_epoch         : 0-indexed epoch of best validation accuracy
      config_tag         : unique run identifier string
    """
    # Always reset the seed at the start so strategies are comparable.
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"Strategy: {strategy}  |  Seed: {seed}  |  Device: {device}")
    print(f"{'='*60}")

    # Apply smoke-test overrides
    if smoke_test:
        cfg = dict(cfg)
        cfg["training"] = dict(cfg["training"])
        cfg["training"]["n_epochs"] = cfg["smoke_test"]["max_epochs_per_step"]
        cfg["training"]["batch_size"] = cfg["smoke_test"]["batch_size"]
        cfg["training"]["save_every"] = 999

    t_cfg = cfg["training"]
    n_epochs   = t_cfg["n_epochs"]
    batch_size = t_cfg["batch_size"]
    lr         = t_cfg["learning_rate"]
    wd         = t_cfg["weight_decay"]
    # Early-stopping patience: number of epochs without val-acc improvement.
    patience   = int(t_cfg.get("early_stop_patience", 5))

    processed_dir = Path(cfg["paths"]["processed_dir"])
    ckpt_dir      = Path(cfg["paths"]["checkpoints_dir"])
    metrics_dir   = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────────
    train_ds, val_ds, test_ds = make_splits(processed_dir, cfg)
    if len(train_ds) == 0:
        raise RuntimeError("No training samples found. Run preprocessing first.")

    # ── Model & optimiser ─────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    # ── DRO weights ───────────────────────────────────────────────────────
    dro_weights: GroupDROWeights | None = None
    if strategy == "adaptive":
        dro_weights = GroupDROWeights(
            n_groups=N_GROUPS,
            eta=t_cfg["group_dro_eta"],
            adj=t_cfg["group_dro_adj"],
        )

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch = 0
    if resume_from and Path(resume_from).exists():
        ckpt = load_checkpoint(Path(resume_from), model, optimizer, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        if dro_weights and "dro_state" in ckpt:
            dro_weights.load_state_dict(ckpt["dro_state"])
        print(f"Resumed from epoch {start_epoch}")

    # ── Training loop ─────────────────────────────────────────────────────
    history: list[dict] = []
    tag = f"{strategy}_seed{seed}{extra_tag}"

    best_val_acc    = -1.0
    best_epoch      = 0
    best_val_stats: dict = {}
    # In-memory copy of best model weights (avoids file I/O in smoke test)
    best_model_state: dict = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(start_epoch, n_epochs):
        t_start = time.time()

        # Rebuild sampler each epoch (adaptive updates weights every epoch)
        if strategy == "uniform":
            sampler = make_uniform_sampler(train_ds)
        elif strategy == "fixed":
            sampler = make_fixed_sampler(train_ds, cfg["baselines"]["fixed_weights"])
        elif strategy == "adaptive":
            sampler = make_adaptive_sampler(train_ds, dro_weights.weights)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        train_loader = make_dataloader(train_ds, batch_size, sampler=sampler)
        val_loader   = make_dataloader(val_ds,   batch_size, shuffle=False)

        train_stats = train_epoch(
            model, train_loader, optimizer, criterion,
            strategy, dro_weights, device,
        )
        scheduler.step()
        val_stats = evaluate(model, val_loader, device)

        elapsed = time.time() - t_start

        row = {
            "epoch":               epoch,
            "train_loss":          train_stats["loss"],
            "train_acc":           train_stats["accuracy"],
            "val_loss":            val_stats["loss"],
            "val_acc":             val_stats["accuracy"],
            "val_worst_group_acc": val_stats["worst_group_accuracy"],
            "per_group_train_loss":train_stats["per_group_loss"],
            "group_weights":       train_stats["group_weights"],
            "val_group_acc":       val_stats["group_accuracy"],
            "elapsed_sec":         elapsed,
        }
        history.append(row)

        wg = val_stats["worst_group_accuracy"]
        wg_str = f"{wg:.3f}" if not np.isnan(wg) else " n/a"
        print(
            f"  Epoch {epoch+1:3d}/{n_epochs}"
            f"  train_loss={train_stats['loss']:.4f}"
            f"  train_acc={train_stats['accuracy']:.3f}"
            f"  val_acc={val_stats['accuracy']:.3f}"
            f"  worst-group={wg_str}"
            f"  ({elapsed:.1f}s)"
        )
        if dro_weights:
            w_str = "  ".join(
                f"{GROUP_NAMES[k]}={dro_weights.weights[k]:.3f}"
                for k in range(N_GROUPS)
            )
            print(f"    weights: {w_str}")

        # Track best model in memory (always, including smoke test)
        val_acc_now = val_stats["accuracy"]
        if not np.isnan(val_acc_now) and val_acc_now > best_val_acc:
            best_val_acc   = val_acc_now
            best_epoch     = epoch
            best_val_stats = val_stats
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0

            # Persist to disk only when not in smoke-test mode
            if not smoke_test:
                save_checkpoint(
                    {
                        "epoch":            epoch,
                        "model_state":      model.state_dict(),
                        "optimizer_state":  optimizer.state_dict(),
                        "val_acc":          best_val_acc,
                        "dro_state":        dro_weights.state_dict() if dro_weights else None,
                        "config":           cfg,
                        "strategy":         strategy,
                        "seed":             seed,
                    },
                    ckpt_dir / f"best_{tag}.pt",
                )
        else:
            epochs_no_improve += 1

        # Periodic checkpoint
        save_every = t_cfg.get("save_every", 5)
        if not smoke_test and (epoch + 1) % save_every == 0:
            save_checkpoint(
                {
                    "epoch":           epoch,
                    "model_state":     model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "history":         history,
                    "dro_state":       dro_weights.state_dict() if dro_weights else None,
                    "config":          cfg,
                    "strategy":        strategy,
                    "seed":            seed,
                },
                ckpt_dir / f"ckpt_{tag}_ep{epoch+1}.pt",
            )

        # Early stopping
        if epochs_no_improve >= patience and not smoke_test:
            print(f"  Early stopping triggered at epoch {epoch+1} "
                  f"(no improvement for {patience} epochs)")
            break

    # ── Final-epoch val metrics ───────────────────────────────────────────
    final_val_stats = history[-1] if history else {}
    final_val_metrics = {
        "accuracy":           final_val_stats.get("val_acc", float("nan")),
        "worst_group_accuracy": final_val_stats.get("val_worst_group_acc", float("nan")),
        "group_accuracy":     final_val_stats.get("val_group_acc", {}),
        "loss":               final_val_stats.get("val_loss", float("nan")),
    }

    # ── Test evaluation on best-val model ─────────────────────────────────
    # Restore in-memory best weights (works in both smoke-test and full mode)
    model.load_state_dict(best_model_state)
    print(f"  Best val_acc={best_val_acc:.4f} at epoch {best_epoch+1}")

    test_loader = make_dataloader(test_ds, batch_size, shuffle=False)
    if len(test_ds) > 0:
        test_stats = evaluate(model, test_loader, device)
        print(
            f"  Test accuracy={test_stats['accuracy']:.4f}  "
            f"worst-group={test_stats['worst_group_accuracy']:.4f}  "
            f"n={test_stats['n_samples']}"
        )
    else:
        test_stats = {
            "accuracy":            float("nan"),
            "worst_group_accuracy": float("nan"),
            "group_accuracy":      {},
            "loss":                float("nan"),
            "n_samples":           0,
            "note":                "No test subjects available in this pilot split.",
        }
        print("  WARNING: No test subjects — test metrics are NaN by design.")

    # ── Persist result JSON ───────────────────────────────────────────────
    result = {
        "strategy":          strategy,
        "seed":              seed,
        "history":           history,
        "best_epoch":        best_epoch,
        "best_val_metrics":  best_val_stats,
        "final_val_metrics": final_val_metrics,
        "test_metrics":      test_stats,
        "dro_state":         dro_weights.state_dict() if dro_weights else None,
        "config_tag":        tag,
    }
    out_path = metrics_dir / f"result_{tag}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Metrics saved: {out_path}")

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Neuro-GRAPE model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--strategy", default="adaptive",
                        choices=["uniform", "fixed", "adaptive"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    train(cfg, strategy=args.strategy, seed=args.seed,
          smoke_test=args.smoke_test, resume_from=args.resume)


if __name__ == "__main__":
    main()
