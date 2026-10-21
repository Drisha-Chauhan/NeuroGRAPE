"""
encoders.py
-----------
Separate temporal 1-D CNN encoders for EEG and MEG channels.

Architecture (per modality)
~~~~~~~~~~~~~~~~~~~~~~~~~~~
  Input: (batch, n_channels, n_times)
  → Block 1: Conv1d(n_ch, hidden, kernel) + BN + ELU + Dropout
  → Block 2: Conv1d(hidden, hidden*2, kernel) + BN + ELU + Dropout + MaxPool
  → Block 3: Conv1d(hidden*2, hidden*2, kernel) + BN + ELU
  → Adaptive average pool → (batch, hidden*2)
  → Linear(hidden*2, repr_dim)

This is a compact variant of EEGNet-style temporal convolutions
(Lawhern et al. 2018) adapted for classification.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """1-D temporal convolution block with BN, ELU, Dropout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dropout: float = 0.2,
        pool: bool = False,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2  # same padding
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout)
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.drop(self.act(self.bn(self.conv(x)))))


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class TemporalCNNEncoder(nn.Module):
    """
    Temporal CNN encoder for neural time-series.

    Parameters
    ----------
    in_channels : int
        Number of input channels (EEG electrodes or MEG sensors).
    repr_dim : int
        Output representation dimensionality.
    hidden : int
        Base number of conv filters.
    n_layers : int
        Number of conv blocks (must be >= 2).
    kernel_size : int
        Temporal kernel size.
    dropout : float
    """

    def __init__(
        self,
        in_channels: int,
        repr_dim: int = 128,
        hidden: int = 64,
        n_layers: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.repr_dim = repr_dim

        layers: list[nn.Module] = []
        ch_in = in_channels
        ch_out = hidden

        for i in range(n_layers):
            pool = (i == 1)  # pool after second block
            layers.append(ConvBlock(ch_in, ch_out, kernel_size, dropout, pool))
            ch_in = ch_out
            if i == 0:
                ch_out = hidden * 2

        self.conv_blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # → (batch, ch_in, 1)
        self.proj = nn.Linear(ch_in, repr_dim)
        self.proj_norm = nn.LayerNorm(repr_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor, shape (batch, n_channels, n_times)

        Returns
        -------
        repr : Tensor, shape (batch, repr_dim)
        """
        feat = self.conv_blocks(x)          # (B, ch, T')
        feat = self.global_pool(feat)        # (B, ch, 1)
        feat = feat.squeeze(-1)              # (B, ch)
        repr_ = self.proj_norm(self.proj(feat))  # (B, repr_dim)
        return repr_


# ---------------------------------------------------------------------------
# Modality-specific wrappers
# ---------------------------------------------------------------------------

class EEGEncoder(TemporalCNNEncoder):
    """EEG encoder. Wraps TemporalCNNEncoder with EEG-appropriate channel count."""

    def __init__(self, cfg: dict) -> None:
        m = cfg["model"]
        super().__init__(
            in_channels=m.get("eeg_use_channels", 57),
            repr_dim=m["shared_dim"],
            hidden=m["encoder_hidden"],
            n_layers=m["encoder_layers"],
            kernel_size=m["encoder_kernel_size"],
            dropout=m["encoder_dropout"],
        )


class MEGEncoder(TemporalCNNEncoder):
    """MEG encoder. Uses gradiometer channel count by default."""

    def __init__(self, cfg: dict) -> None:
        m = cfg["model"]
        super().__init__(
            in_channels=m.get("meg_use_channels", 204),
            repr_dim=m["shared_dim"],
            hidden=m["encoder_hidden"],
            n_layers=m["encoder_layers"],
            kernel_size=m["encoder_kernel_size"],
            dropout=m["encoder_dropout"],
        )


# ---------------------------------------------------------------------------
# Dynamic encoder that handles variable channel counts at runtime
# ---------------------------------------------------------------------------

class AdaptiveEncoder(nn.Module):
    """
    Encoder that pads/truncates the channel dimension at runtime
    so it can handle inputs with fewer channels than expected.

    Useful when some subjects have bad channels dropped.
    """

    def __init__(self, base_encoder: TemporalCNNEncoder) -> None:
        super().__init__()
        self.encoder = base_encoder
        self.expected_ch = base_encoder.in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, actual_ch, n_times)"""
        actual_ch = x.shape[1]
        if actual_ch < self.expected_ch:
            # Zero-pad missing channels
            pad = torch.zeros(
                x.shape[0], self.expected_ch - actual_ch, x.shape[2],
                device=x.device, dtype=x.dtype
            )
            x = torch.cat([x, pad], dim=1)
        elif actual_ch > self.expected_ch:
            # Truncate extra channels
            x = x[:, :self.expected_ch, :]
        return self.encoder(x)
