"""
fusion.py
---------
Multimodal fusion model combining EEG and MEG encoders with a shared
representation space and a downstream classification head.

The model handles single-modality inputs at inference time — if only
EEG or only MEG data is available for a sample, the missing branch is
zeroed out and the present branch's representation is used alone.
This is important for Group-DRO where different groups supply different
modalities.

Architecture
~~~~~~~~~~~~
  EEG Input (B, eeg_ch, T) → EEGEncoder → eeg_repr (B, D)
  MEG Input (B, meg_ch, T) → MEGEncoder → meg_repr (B, D)
  Both present:  fused = LayerNorm(eeg_repr + meg_repr)  [late fusion]
  One present:   fused = the available repr
  fused (B, D) → ClassifierHead → logits (B, n_classes)

For Group-DRO training, each sample supplies ONE modality tensor only
(since EEG and MEG are treated as separate group streams). The model
is therefore always called with exactly one of eeg_data or meg_data
per sample.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.encoders import AdaptiveEncoder, EEGEncoder, MEGEncoder


# ---------------------------------------------------------------------------
# Classifier head
# ---------------------------------------------------------------------------

class ClassifierHead(nn.Module):
    """
    Simple MLP classification head.

    Parameters
    ----------
    in_dim : int
    n_classes : int
    dropout : float
    """

    def __init__(self, in_dim: int, n_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.LayerNorm(in_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(in_dim // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Multimodal model
# ---------------------------------------------------------------------------

class MultimodalModel(nn.Module):
    """
    Multimodal EEG + MEG model for stimulus category classification.

    Each sample is fed through its corresponding modality encoder.
    For cross-modal training (future work), both encoders can be
    activated simultaneously.

    Parameters
    ----------
    cfg : dict
        Configuration dict (see configs/default.yaml).
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        m = cfg["model"]

        # Modality encoders
        self.eeg_encoder = AdaptiveEncoder(EEGEncoder(cfg))
        self.meg_encoder = AdaptiveEncoder(MEGEncoder(cfg))

        # Shared representation dimension
        self.shared_dim = m["shared_dim"]

        # Optional fusion projection when both modalities present
        self.fusion_norm = nn.LayerNorm(self.shared_dim)

        # Classifier
        self.classifier = ClassifierHead(
            in_dim=self.shared_dim,
            n_classes=m["n_classes"],
            dropout=m["classifier_dropout"],
        )

        # Store config
        self.n_classes = m["n_classes"]

    def forward(
        self,
        data: torch.Tensor,
        modality: list[str] | str,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        data : Tensor, shape (batch, n_channels, n_times)
            Neural data for this batch.
        modality : str or list[str]
            "eeg" or "meg". If a list, must match batch size (one per sample).
            For single-modality batches (typical in Group-DRO training),
            pass a single string.

        Returns
        -------
        logits : Tensor, shape (batch, n_classes)
        """
        if isinstance(modality, str):
            return self._forward_single_modality(data, modality)
        else:
            return self._forward_mixed_batch(data, modality)

    def _forward_single_modality(
        self, data: torch.Tensor, modality: str
    ) -> torch.Tensor:
        """All samples in batch have the same modality."""
        if modality == "eeg":
            repr_ = self.eeg_encoder(data)
        elif modality == "meg":
            repr_ = self.meg_encoder(data)
        else:
            raise ValueError(f"Unknown modality: {modality}")
        repr_ = self.fusion_norm(repr_)
        return self.classifier(repr_)

    def _forward_mixed_batch(
        self, data: torch.Tensor, modalities: list[str]
    ) -> torch.Tensor:
        """
        Handle a batch where different samples may have different modalities.
        Used during evaluation when mixing modalities.
        """
        logits = torch.zeros(len(data), self.n_classes, device=data.device)
        eeg_idx = [i for i, m in enumerate(modalities) if m == "eeg"]
        meg_idx = [i for i, m in enumerate(modalities) if m == "meg"]

        if eeg_idx:
            eeg_out = self.fusion_norm(self.eeg_encoder(data[eeg_idx]))
            logits[eeg_idx] = self.classifier(eeg_out)
        if meg_idx:
            meg_out = self.fusion_norm(self.meg_encoder(data[meg_idx]))
            logits[meg_idx] = self.classifier(meg_out)

        return logits

    def get_repr(
        self, data: torch.Tensor, modality: str
    ) -> torch.Tensor:
        """Return the normalized representation (pre-classifier) for a batch."""
        if modality == "eeg":
            return self.fusion_norm(self.eeg_encoder(data))
        elif modality == "meg":
            return self.fusion_norm(self.meg_encoder(data))
        else:
            raise ValueError(f"Unknown modality: {modality}")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(cfg: dict) -> MultimodalModel:
    """Build and return a MultimodalModel from config."""
    model = MultimodalModel(cfg)
    n_params = model.count_parameters()
    print(f"[model] MultimodalModel: {n_params:,} trainable parameters")
    return model
