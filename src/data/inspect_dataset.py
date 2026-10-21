"""
inspect_dataset.py
------------------
Inspect the OpenNeuro ds008861 BIDS structure via S3 and download
the small metadata files + FIF recordings for a pilot subset of subjects.

Usage
-----
python src/data/inspect_dataset.py --config configs/default.yaml --subjects G002 G003
python src/data/inspect_dataset.py --config configs/default.yaml --list-only
"""

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import yaml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
S3_BASE = "https://s3.amazonaws.com/openneuro.org"
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
DATASET_ID = "ds008861"
SESSION = "ses-vowels"
TASKS = ["attended", "ignored"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def s3_list_prefix(prefix: str, max_keys: int = 1000) -> list[dict]:
    """List S3 objects under prefix. Returns list of dicts with key & size."""
    url = f"{S3_BASE}?prefix={prefix}&max-keys={max_keys}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return [
        {
            "key": c.find(f"{S3_NS}Key").text,
            "size": int(c.find(f"{S3_NS}Size").text),
        }
        for c in root.findall(f"{S3_NS}Contents")
    ]


def s3_download(s3_key: str, dest_path: Path, overwrite: bool = False) -> None:
    """Download a single S3 object to dest_path with progress reporting."""
    if dest_path.exists() and not overwrite:
        print(f"  [skip] {dest_path.name} (already exists)")
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{S3_BASE}/{s3_key}"
    print(f"  [dl] {s3_key}  ->  {dest_path}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        t0 = time.time()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = 100 * downloaded / total
                    elapsed = time.time() - t0
                    speed = downloaded / (elapsed + 1e-9) / (1 << 20)
                    print(
                        f"\r    {pct:5.1f}%  {downloaded/(1<<20):.0f}/{total/(1<<20):.0f} MB"
                        f"  {speed:.1f} MB/s",
                        end="",
                        flush=True,
                    )
    print()


# ---------------------------------------------------------------------------
# Dataset inspection
# ---------------------------------------------------------------------------

def inspect_top_level(raw_dir: Path) -> dict:
    """Fetch and display top-level BIDS files (README, participants, description)."""
    print("\n=== Top-level dataset files ===")
    top_files = {
        "README": f"{DATASET_ID}/README",
        "dataset_description.json": f"{DATASET_ID}/dataset_description.json",
        "participants.tsv": f"{DATASET_ID}/participants.tsv",
    }
    info = {}
    for name, key in top_files.items():
        dest = raw_dir / name
        s3_download(key, dest, overwrite=False)
        if dest.exists():
            with open(dest) as f:
                content = f.read()
            info[name] = content
            print(f"\n--- {name} ---")
            print(content[:800])
    return info


def inspect_subject(subject: str, raw_dir: Path) -> list[dict]:
    """List all files for a given subject and return their metadata."""
    prefix = f"{DATASET_ID}/sub-{subject}/"
    print(f"\n=== Files for sub-{subject} ===")
    try:
        files = s3_list_prefix(prefix)
    except Exception as e:
        print(f"  ERROR listing files: {e}")
        return []
    for f in files:
        size_mb = f["size"] / (1 << 20)
        print(f"  {size_mb:8.1f} MB  {f['key']}")
    return files


def download_metadata_files(subject: str, raw_dir: Path) -> None:
    """Download all small (<5 MB) metadata files for a subject."""
    prefix = f"{DATASET_ID}/sub-{subject}/"
    files = s3_list_prefix(prefix)
    small_files = [f for f in files if f["size"] < 5 * (1 << 20)]
    print(f"\n=== Downloading metadata for sub-{subject} ===")
    for f in small_files:
        # Reconstruct local path from S3 key
        # key: ds008861/sub-G002/ses-vowels/meg/sub-G002_ses-vowels_...
        rel_path = "/".join(f["key"].split("/")[1:])  # strip dataset id
        dest = raw_dir / f"sub-{subject}" / rel_path.replace(f"sub-{subject}/", "")
        s3_download(f["key"], dest, overwrite=False)


def download_fif_files(subject: str, raw_dir: Path, tasks: list[str] | None = None) -> None:
    """Download FIF recordings for a subject. These are large files (~0.6–1.5 GB each)."""
    if tasks is None:
        tasks = TASKS
    for task in tasks:
        key = (
            f"{DATASET_ID}/sub-{subject}/{SESSION}/meg/"
            f"sub-{subject}_{SESSION}_task-{task}_run-01_meg.fif"
        )
        fname = f"sub-{subject}_{SESSION}_task-{task}_run-01_meg.fif"
        dest = raw_dir / f"sub-{subject}" / SESSION / "meg" / fname
        print(f"\n=== Downloading FIF: {fname} ===")
        s3_download(key, dest, overwrite=False)


def print_event_summary(subject: str, raw_dir: Path) -> None:
    """Print a summary of event types found in the events.tsv files."""
    from collections import Counter

    for task in TASKS:
        tsv_path = (
            raw_dir
            / f"sub-{subject}"
            / SESSION
            / "meg"
            / f"sub-{subject}_{SESSION}_task-{task}_run-01_events.tsv"
        )
        if not tsv_path.exists():
            continue
        import csv

        with open(tsv_path) as f:
            reader = csv.DictReader(f, delimiter="\t")
            rows = list(reader)

        trial_types = Counter(r["trial_type"] for r in rows)
        onset_events = {
            k: v for k, v in trial_types.items() if k.startswith("o") and "wg" not in k
        }
        print(f"\n  sub-{subject}  task-{task}:")
        print(f"    Total events: {len(rows)}")
        print(f"    Onset stimulus events: {onset_events}")
        # Map to category
        cats = {}
        for k, v in onset_events.items():
            if k in ("opv", "oapv"):
                cats["pv"] = cats.get("pv", 0) + v
            elif k in ("onv", "oenv", "oinv"):
                cats["nv"] = cats.get("nv", 0) + v
            elif k in ("opn",):
                cats["pn"] = cats.get("pn", 0) + v
            elif k in ("onn",):
                cats["nn"] = cats.get("nn", 0) + v
            else:
                cats[k] = cats.get(k, 0) + v
        print(f"    Category counts: {cats}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect and download ds008861 pilot data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="Subject codes to download, e.g. G002 G003")
    parser.add_argument("--list-only", action="store_true",
                        help="Only list files, do not download FIFs")
    parser.add_argument("--download-fif", action="store_true",
                        help="Download FIF files (large: ~0.6–1.5 GB each)")
    parser.add_argument("--tasks", nargs="+", default=["attended", "ignored"])
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Determine subjects to process
    subjects = args.subjects or cfg["dataset"]["pilot_subjects"]
    print(f"Dataset:   {DATASET_ID} v{cfg['dataset']['version']}")
    print(f"Subjects:  {subjects}")
    print(f"Raw dir:   {raw_dir.resolve()}")

    # Fetch top-level info
    inspect_top_level(raw_dir)

    # Per-subject inspection and download
    for sub in subjects:
        sub_code = sub.lstrip("G") if sub.startswith("sub-") else sub
        sub_code = f"G{sub_code}" if not sub_code.startswith("G") else sub_code

        files = inspect_subject(sub_code, raw_dir)
        if not files:
            print(f"  No files found for sub-{sub_code}, skipping.")
            continue

        # Always download small metadata files
        download_metadata_files(sub_code, raw_dir)

        # Optionally download FIF
        if args.download_fif and not args.list_only:
            download_fif_files(sub_code, raw_dir, tasks=args.tasks)

        # Print event summary if metadata already downloaded
        print_event_summary(sub_code, raw_dir)

    print("\n=== Inspection complete ===")
    print(f"Files saved to: {raw_dir.resolve()}")
    print("\nNext step:")
    print("  python src/data/preprocess.py --config configs/default.yaml --subjects " +
          " ".join(subjects))


if __name__ == "__main__":
    main()
