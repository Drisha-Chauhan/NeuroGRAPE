"""
dataset.py
----------
PyTorch Dataset for the Neuro-GRAPE project.

Loads preprocessed NPZ epoch files and provides:
  - Per-sample data: (modality_tensor, label, group_id, subject_id)
  - Group definitions: modality × condition → group_id ∈ {0,1,2,3}
  - Participant-stratified train/val/test splits
  - Weighted sampler for Group-DRO

Group layout
~~~~~~~~~~~~
  group_id = modality_idx * n_conditions + condition_idx
  modality: 0=EEG, 1=MEG
  condition: 0=attended, 1=ignored
  → 0=EEG/attended, 1=EEG/ignored, 2=MEG/attended, 3=MEG/ignored
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ---------------------------------------------------------------------------
# Group definitions
# ---------------------------------------------------------------------------

MODALITIES = ["eeg", "meg"]
CONDITIONS = ["attended", "ignored"]

# (modality, condition) → group_id
GROUP_MAP: dict[tuple[str, str], int] = {
    ("eeg", "attended"): 0,
    ("eeg", "ignored"):  1,
    ("meg", "attended"): 2,
    ("meg", "ignored"):  3,
}

N_GROUPS = len(GROUP_MAP)
GROUP_NAMES = [f"{m}/{c}" for m in MODALITIES for c in CONDITIONS]


def get_group_id(modality: str, condition: str) -> int:
    """Return group id for a (modality, condition) pair."""
    key = (modality.lower(), condition.lower())
    if key not in GROUP_MAP:
        raise ValueError(f"Unknown (modality, condition): {key}")
    return GROUP_MAP[key]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NeuroEpochDataset(Dataset):
    """
    A flat dataset of neural epochs from multiple subjects/conditions/modalities.

    Each sample is a dict:
    {
        "data":     FloatTensor (n_channels, n_times),
        "label":    LongTensor  (scalar),
        "group_id": LongTensor  (scalar, 0–3),
        "subject":  str,
        "modality": str,
        "condition": str,
    }

    Parameters
    ----------
    processed_dir : Path
        Directory containing sub-XXX_task-YYY.npz files.
    subjects : list[str]
        Subject codes to include.
    modalities : list[str]
        Which modalities to include ("eeg", "meg").
    conditions : list[str]
        Which conditions to include ("attended", "ignored").
    max_epochs_per_group : int, optional
        Cap epochs per (subject, task, modality) to limit memory.
    """

    def __init__(
        self,
        processed_dir: str | Path,
        subjects: list[str],
        modalities: list[str] | None = None,
        conditions: list[str] | None = None,
        max_epochs_per_group: int | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.subjects = subjects
        self.modalities = modalities or MODALITIES
        self.conditions = conditions or CONDITIONS
        self.max_epochs_per_group = max_epochs_per_group

        self.samples: list[dict] = []
        self._load_all()

    def _load_all(self) -> None:
        """Load all NPZ files and build flat sample list."""
        for subject in self.subjects:
            for condition in self.conditions:
                npz_path = self.processed_dir / f"sub-{subject}_task-{condition}.npz"
                if not npz_path.exists():
                    print(f"  [dataset] Missing: {npz_path}, skipping.")
                    continue
                d = np.load(npz_path, allow_pickle=True)
                labels = d["labels"].astype(np.int64)
                n_epochs = len(labels)

                # Check metadata to see if EEG is real (not zero-padded)
                meta_path = self.processed_dir / f"sub-{subject}_task-{condition}_meta.json"
                eeg_is_real = True
                if meta_path.exists():
                    import json
                    with open(meta_path) as mf:
                        meta = json.load(mf)
                    eeg_is_real = meta.get("eeg_is_real", True)

                for modality in self.modalities:
                    if modality not in d:
                        continue
                    data = d[modality].astype(np.float32)  # (n, ch, t)
                    if data.shape[0] == 0:
                        continue

                    # Skip zero-padded EEG from MEG-only subjects
                    if modality == "eeg" and not eeg_is_real:
                        continue

                    group_id = get_group_id(modality, condition)
                    n = min(n_epochs, self.max_epochs_per_group or n_epochs)

                    for i in range(n):
                        self.samples.append({
                            "data": data[i],
                            "label": int(labels[i]),
                            "group_id": group_id,
                            "subject": subject,
                            "modality": modality,
                            "condition": condition,
                        })

        print(f"[dataset] Loaded {len(self.samples)} samples "
              f"from {len(self.subjects)} subjects × "
              f"{len(self.modalities)} modalities × "
              f"{len(self.conditions)} conditions")
        if len(self.samples) > 0:
            self._print_group_stats()

    def _print_group_stats(self) -> None:
        from collections import Counter
        counts = Counter(s["group_id"] for s in self.samples)
        label_counts = Counter(s["label"] for s in self.samples)
        print(f"  Group distribution: { {GROUP_NAMES[k]: v for k, v in sorted(counts.items())} }")
        print(f"  Label distribution: { {k: v for k, v in sorted(label_counts.items())} }")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "data":      torch.tensor(s["data"],    dtype=torch.float32),
            "label":     torch.tensor(s["label"],   dtype=torch.long),
            "group_id":  torch.tensor(s["group_id"],dtype=torch.long),
            "subject":   s["subject"],
            "modality":  s["modality"],
            "condition": s["condition"],
        }

    def get_group_ids(self) -> list[int]:
        """Return group_id for every sample (needed for weighted sampling)."""
        return [s["group_id"] for s in self.samples]

    def get_labels(self) -> list[int]:
        return [s["label"] for s in self.samples]

    def get_group_sizes(self) -> dict[int, int]:
        """Return sample count per group."""
        from collections import Counter
        return dict(Counter(self.get_group_ids()))


# ---------------------------------------------------------------------------
# Dataset splits
# ---------------------------------------------------------------------------

def make_splits(
    processed_dir: str | Path,
    cfg: dict,
    modalities: list[str] | None = None,
    conditions: list[str] | None = None,
    max_epochs_per_group: int | None = None,
) -> tuple[NeuroEpochDataset, NeuroEpochDataset, NeuroEpochDataset]:
    """
    Build train / val / test datasets using the subject splits from config.
    No subject appears in more than one split.
    """
    ds_cfg = cfg["dataset"]
    train_subs = ds_cfg["train_subjects"]
    val_subs   = ds_cfg["val_subjects"]
    test_subs  = ds_cfg["test_subjects"]

    # For pilot runs, filter to subjects that actually have data
    processed_dir = Path(processed_dir)
    available = set()
    for p in processed_dir.glob("sub-*_task-attended.npz"):
        sub = p.stem.split("_")[0].replace("sub-", "")
        available.add(sub)
    print(f"[dataset] Available processed subjects: {sorted(available)}")

    train_subs = [s for s in train_subs if s in available]
    val_subs   = [s for s in val_subs   if s in available]
    test_subs  = [s for s in test_subs  if s in available]

    print(f"[dataset] Train subjects ({len(train_subs)}): {train_subs}")
    print(f"[dataset] Val   subjects ({len(val_subs)}):   {val_subs}")
    print(f"[dataset] Test  subjects ({len(test_subs)}):  {test_subs}")

    kwargs = dict(
        modalities=modalities,
        conditions=conditions,
        max_epochs_per_group=max_epochs_per_group,
    )
    train_ds = NeuroEpochDataset(processed_dir, train_subs, **kwargs)
    val_ds   = NeuroEpochDataset(processed_dir, val_subs,   **kwargs)
    test_ds  = NeuroEpochDataset(processed_dir, test_subs,  **kwargs)

    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------

def make_uniform_sampler(dataset: NeuroEpochDataset) -> WeightedRandomSampler:
    """Uniform sampler: each sample equally likely."""
    n = len(dataset)
    weights = torch.ones(n)
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)


def make_fixed_sampler(dataset: NeuroEpochDataset, group_weights: list[float]) -> WeightedRandomSampler:
    """
    Fixed nonuniform sampler: weight each sample by its group's fixed weight.

    group_weights : list of length N_GROUPS
    """
    group_ids = dataset.get_group_ids()
    gw = torch.tensor(group_weights, dtype=torch.float32)
    gw = gw / gw.sum()  # normalize
    weights = torch.tensor([gw[g].item() for g in group_ids])
    # Scale by group size so group weight ~ probability, not per-sample prob
    group_sizes = dataset.get_group_sizes()
    for i, g in enumerate(group_ids):
        weights[i] = gw[g] / max(group_sizes.get(g, 1), 1)
    weights = weights / weights.sum() * len(dataset)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


def make_adaptive_sampler(
    dataset: NeuroEpochDataset,
    group_weights: torch.Tensor,
) -> WeightedRandomSampler:
    """
    Adaptive sampler: weight each sample by its group's current DRO weight.
    Called once per epoch with the updated group_weights tensor.

    group_weights : Tensor of shape (N_GROUPS,), sums to 1 (on simplex).
    """
    group_ids = dataset.get_group_ids()
    group_sizes = dataset.get_group_sizes()
    # Weight per sample = group_weight / group_size (so total probability = group_weight)
    weights = torch.zeros(len(dataset))
    for i, g in enumerate(group_ids):
        weights[i] = group_weights[g].item() / max(group_sizes.get(g, 1), 1)
    weights = weights / weights.sum() * len(dataset)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)


# ---------------------------------------------------------------------------
# Custom collate that pads channel dimension to max in batch
# ---------------------------------------------------------------------------

def _pad_collate(batch: list[dict]) -> dict:
    """
    Custom collate function that handles variable channel counts.

    EEG samples have shape (eeg_ch, T) and MEG samples have (meg_ch, T).
    When a batch mixes modalities, we zero-pad the smaller channel dim
    so torch.stack works. The model's AdaptiveEncoder then handles this.
    """
    max_ch = max(s["data"].shape[0] for s in batch)
    n_times = batch[0]["data"].shape[1]

    padded = []
    for s in batch:
        ch = s["data"].shape[0]
        if ch < max_ch:
            pad = torch.zeros(max_ch - ch, n_times, dtype=s["data"].dtype)
            padded.append(torch.cat([s["data"], pad], dim=0))
        else:
            padded.append(s["data"])

    return {
        "data":      torch.stack(padded, dim=0),
        "label":     torch.stack([s["label"]    for s in batch]),
        "group_id":  torch.stack([s["group_id"] for s in batch]),
        "subject":   [s["subject"]   for s in batch],
        "modality":  [s["modality"]  for s in batch],
        "condition": [s["condition"] for s in batch],
    }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def make_dataloader(
    dataset: NeuroEpochDataset,
    batch_size: int,
    sampler=None,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    if sampler is not None:
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
        collate_fn=_pad_collate,
    )
