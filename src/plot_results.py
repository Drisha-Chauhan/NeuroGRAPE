"""
plot_results.py
---------------
Generate publication-quality plots from experiment results.

Plots produced:
  1. Learning curves: train/val loss and accuracy per epoch per strategy
  2. Weight trajectories: Group-DRO weights over epochs (adaptive only)
  3. Group accuracy bar chart: per-group accuracy comparison across strategies
  4. Worst-group accuracy comparison: bar chart
  5. Confusion matrices per strategy

Usage
-----
python src/plot_results.py --config configs/default.yaml --results-dir outputs/metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import GROUP_NAMES, N_GROUPS


# ---------------------------------------------------------------------------
# Matplotlib setup (non-interactive backend for headless runs)
# ---------------------------------------------------------------------------

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    MPLOK = True
except ImportError:
    MPLOK = False
    print("[plot] matplotlib not available, skipping plots.")


STRATEGY_COLORS = {
    "uniform": "#4C72B0",
    "fixed":   "#DD8452",
    "adaptive": "#55A868",
}

STRATEGY_LABELS = {
    "uniform":  "Uniform",
    "fixed":    "Fixed",
    "adaptive": "Adaptive (Group-DRO)",
}


def _strategy_from_tag(tag: str) -> str:
    for s in ["uniform", "fixed", "adaptive"]:
        if s in tag:
            return s
    return tag


# ---------------------------------------------------------------------------
# 1. Learning curves
# ---------------------------------------------------------------------------

def plot_learning_curves(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for tag, r in sorted(results.items()):
        history = r.get("history", [])
        if not history:
            continue
        strategy = _strategy_from_tag(tag)
        color = STRATEGY_COLORS.get(strategy, "gray")
        label = STRATEGY_LABELS.get(strategy, strategy)

        epochs = [h["epoch"] + 1 for h in history]
        train_loss = [h["train_loss"] for h in history]
        val_loss   = [h["val_loss"]   for h in history]
        train_acc  = [h["train_acc"]  for h in history]
        val_acc    = [h["val_acc"]    for h in history]

        axes[0].plot(epochs, train_loss, "--", color=color, alpha=0.6, linewidth=1)
        axes[0].plot(epochs, val_loss,   "-",  color=color, label=label, linewidth=2)
        axes[1].plot(epochs, train_acc,  "--", color=color, alpha=0.6, linewidth=1)
        axes[1].plot(epochs, val_acc,    "-",  color=color, label=label, linewidth=2)

    for ax, title, ylabel in [
        (axes[0], "Loss Curves (solid=val, dashed=train)", "Cross-Entropy Loss"),
        (axes[1], "Accuracy Curves", "Accuracy"),
    ]:
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = plots_dir / "learning_curves.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 2. Worst-group accuracy per epoch
# ---------------------------------------------------------------------------

def plot_worst_group_curves(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))

    for tag, r in sorted(results.items()):
        history = r.get("history", [])
        if not history:
            continue
        strategy = _strategy_from_tag(tag)
        color = STRATEGY_COLORS.get(strategy, "gray")
        label = STRATEGY_LABELS.get(strategy, strategy)

        epochs = [h["epoch"] + 1 for h in history]
        wg = [h.get("val_worst_group_acc", float("nan")) for h in history]

        ax.plot(epochs, wg, "-", color=color, label=label, linewidth=2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Worst-Group Val Accuracy")
    ax.set_title("Worst-Group Accuracy over Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = plots_dir / "worst_group_curves.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 3. Group-DRO weight trajectories
# ---------------------------------------------------------------------------

def plot_weight_trajectories(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return

    for tag, r in results.items():
        strategy = _strategy_from_tag(tag)
        if strategy != "adaptive":
            continue

        dro_state = r.get("dro_state")
        if not dro_state or not dro_state.get("weight_history"):
            continue

        weight_history = np.array(dro_state["weight_history"])  # (epochs, n_groups)
        n_epochs, n_groups = weight_history.shape

        fig, ax = plt.subplots(figsize=(9, 4))
        epochs = np.arange(1, n_epochs + 1)
        colors = plt.cm.tab10(np.linspace(0, 1, n_groups))

        for k in range(n_groups):
            ax.plot(epochs, weight_history[:, k], label=GROUP_NAMES[k],
                    color=colors[k], linewidth=2)

        ax.axhline(y=1.0 / n_groups, color="gray", linestyle="--",
                   label="Uniform (1/K)", alpha=0.7)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Group Weight")
        ax.set_title(f"Group-DRO Weight Trajectories â€” {tag}")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out = plots_dir / f"weight_trajectories_{tag}.png"
        plt.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")


def _pick_eval_metrics(r: dict) -> tuple[dict, str]:
    """
    Return the best available evaluation metrics dict and a source label.
    Prefers test_metrics (when non-empty), then best_val_metrics, then
    final_val_metrics.
    """
    tm = r.get("test_metrics", {})
    if tm.get("n_samples", 0) and tm.get("n_samples", 0) > 0:
        return tm, "test"
    bv = r.get("best_val_metrics", {})
    if bv.get("accuracy") is not None and not np.isnan(float(bv.get("accuracy", float("nan")))):
        return bv, "best_val"
    return r.get("final_val_metrics", {}), "final_val"


# ---------------------------------------------------------------------------
# 4. Per-group accuracy comparison
# ---------------------------------------------------------------------------

def plot_group_accuracy_comparison(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return

    # Collect group accuracies, preferring test > best_val > final_val
    data: dict[str, tuple[dict, str]] = {}
    for tag, r in sorted(results.items()):
        metrics, src = _pick_eval_metrics(r)
        group_acc = metrics.get("group_accuracy", {})
        if not group_acc:
            continue
        strategy = _strategy_from_tag(tag)
        label = f"{STRATEGY_LABELS.get(strategy, tag)} ({src})"
        data[label] = group_acc

    if not data:
        print("  [plot] No group accuracy data available to plot.")
        return

    n_strategies = len(data)
    n_groups = len(GROUP_NAMES)
    x = np.arange(n_groups)
    width = 0.8 / n_strategies

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (strat_label, group_acc) in enumerate(data.items()):
        accs = [group_acc.get(gn, float("nan")) for gn in GROUP_NAMES]
        offset = (i - n_strategies / 2 + 0.5) * width
        ax.bar(x + offset, accs, width=width * 0.9, label=strat_label, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_NAMES, rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Group Accuracy by Strategy (test or best-val)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    out = plots_dir / "group_accuracy_comparison.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 5. Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrices(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return

    CLASS_NAMES = ["pv", "nv", "pn", "nn"]

    for tag, r in results.items():
        # Prefer test, then best_val, then final_val
        metrics, src = _pick_eval_metrics(r)
        cm = metrics.get("confusion_matrix")
        if cm is None:
            continue
        cm = np.array(cm)
        if cm.sum() == 0:
            continue

        # Normalize
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, where=row_sums > 0)

        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        n = len(CLASS_NAMES)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix â€” {tag}\n({src})")

        for i in range(n):
            for j in range(n):
                val = cm_norm[i, j]
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        color=color, fontsize=9)

        plt.tight_layout()
        out = plots_dir / f"confusion_{tag}.png"
        plt.savefig(str(out), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Runtime comparison
# ---------------------------------------------------------------------------

def plot_runtime_comparison(results: dict[str, dict], plots_dir: Path) -> None:
    if not MPLOK:
        return

    tags, times = [], []
    for tag, r in sorted(results.items()):
        wt = r.get("wall_time_sec")
        if wt is None:
            # Try summing epoch times
            history = r.get("history", [])
            if history:
                wt = sum(h.get("elapsed_sec", 0) for h in history)
        if wt is not None:
            strategy = _strategy_from_tag(tag)
            tags.append(STRATEGY_LABELS.get(strategy, tag))
            times.append(wt / 60)  # convert to minutes

    if not tags:
        return

    fig, ax = plt.subplots(figsize=(6, 3))
    colors = [STRATEGY_COLORS.get(_strategy_from_tag(t), "gray") for t in tags]
    bars = ax.barh(tags, times, color=colors, alpha=0.85)
    ax.set_xlabel("Wall Time (minutes)")
    ax.set_title("Training Runtime Comparison")
    ax.grid(True, axis="x", alpha=0.3)
    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{t:.1f}m", va="center", fontsize=9)
    plt.tight_layout()
    out = plots_dir / "runtime_comparison.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Plot Neuro-GRAPE results")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results-dir", default="outputs/metrics")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    plots_dir = Path(cfg["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)

    # Load results
    results = {}
    for p in results_dir.glob("result_*.json"):
        with open(p) as f:
            r = json.load(f)
        key = p.stem.replace("result_", "")
        results[key] = r

    if not results:
        print(f"No results found in {results_dir}. Run baselines first.")
        return

    print(f"Loaded {len(results)} result file(s). Generating plots...")

    plot_learning_curves(results, plots_dir)
    plot_worst_group_curves(results, plots_dir)
    plot_weight_trajectories(results, plots_dir)
    plot_group_accuracy_comparison(results, plots_dir)
    plot_confusion_matrices(results, plots_dir)
    plot_runtime_comparison(results, plots_dir)

    print(f"\nAll plots saved to: {plots_dir.resolve()}")


if __name__ == "__main__":
    main()


