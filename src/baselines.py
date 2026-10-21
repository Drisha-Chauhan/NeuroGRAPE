"""
baselines.py
------------
Run all three sampling strategies under identical conditions and record results.

Strategies:
  uniform  : uniform random sampling
  fixed    : fixed nonuniform group weights (up-weight MEG)
  adaptive : Group-DRO adaptive sampling

All strategies use:
  - the same architecture
  - the same train/val/test subject splits
  - the same random seed
  - the same number of training epochs

Usage
-----
python src/baselines.py --config configs/default.yaml --seed 42
python src/baselines.py --config configs/default.yaml --smoke-test
python src/baselines.py --config configs/default.yaml --strategies uniform adaptive
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import train, load_config
from src.evaluate import compare_strategies, print_comparison


def run_baselines(
    cfg: dict,
    strategies: list[str] | None = None,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, dict]:
    """
    Run all specified strategies and return results dict keyed by strategy tag.

    Each strategy gets the same seed so model initialisation, dataset order
    and train/val/test splits are identical across baselines.  The seed is
    passed into train() which calls set_seed() at the very start, ensuring
    reproducible and comparable runs.
    """
    strategies = strategies or cfg["baselines"]["strategies"]
    results = {}
    t0 = time.time()

    for strategy in strategies:
        print(f"\n{'#'*60}")
        print(f"# Running strategy: {strategy}  (seed={seed})")
        print(f"{'#'*60}")
        t_start = time.time()
        # train() calls set_seed(seed) internally — same seed, same splits/init
        result = train(
            cfg,
            strategy=strategy,
            seed=seed,
            smoke_test=smoke_test,
        )
        elapsed = time.time() - t_start
        result["wall_time_sec"] = elapsed
        results[f"{strategy}_seed{seed}"] = result
        print(f"  Done in {elapsed:.1f}s")

    total_elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"All baselines done in {total_elapsed:.1f}s")

    # Print comparison
    comparison = compare_strategies(results)
    print_comparison(comparison)

    # Save summary
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_path = metrics_dir / f"baselines_seed{seed}.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "seed": seed,
                "strategies": strategies,
                "comparison": comparison,
                "total_wall_time_sec": total_elapsed,
                "smoke_test": smoke_test,
            },
            f,
            indent=2,
        )
    print(f"\nSummary saved to: {summary_path}")

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run all Neuro-GRAPE baselines")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--strategies", nargs="+", default=None,
                        choices=["uniform", "fixed", "adaptive"],
                        help="Strategies to run (default: all three)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_baselines(
        cfg,
        strategies=args.strategies,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
