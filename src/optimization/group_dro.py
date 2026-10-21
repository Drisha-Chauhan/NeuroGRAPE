"""
group_dro.py
------------
Group-DRO–inspired adaptive data mixture optimization.

This implements a simplified version of the GRAPE/Group-DRO training loop:

  After each mini-batch:
    1. Compute per-group loss: L_k = mean(loss over samples with group_id == k)
    2. Update log-weights:     log_q_k += eta * L_k
    3. Re-normalize:           q = softmax(log_q_k)

The updated weights q are then used to build the sampling distribution
for the next epoch via WeightedRandomSampler.

Notes
~~~~~
- This is a documented approximation, NOT a full GRAPE reproduction.
  Full GRAPE includes entropy regularization, annealing, curriculum
  scheduling, and pretrained initialization. Those are beyond the scope
  of this pilot.
- Numerical instability: log-weights are clipped to [-50, 50] before
  softmax to avoid inf/nan.
- Missing groups: groups with no samples in a mini-batch are assigned
  their previous loss (exponential smoothing with alpha=0.0 for now, i.e.,
  last-value hold). Set alpha > 0 for exponential smoothing.
- The group_adj parameter adds a generalization adjustment term: each
  group loss is increased by sqrt(adj / n_k) where n_k is group size.
  This helps small groups (common in neuroscience datasets).

References
~~~~~~~~~~
Sagawa, S., Koh, P.W., Hashimoto, T., Liang, P. (2020).
  Distributionally Robust Neural Networks. ICLR 2020.
  https://arxiv.org/abs/1911.08731
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Core Group-DRO state
# ---------------------------------------------------------------------------

class GroupDROWeights:
    """
    Maintains and updates group sampling weights for Group-DRO.

    Parameters
    ----------
    n_groups : int
        Number of groups K.
    eta : float
        Step size for weight update (learning rate on the weights).
    adj : float
        Generalization adjustment coefficient (>= 0).
        Adds sqrt(adj / n_k) to group-k loss. Set 0 to disable.
    smoothing : float
        Exponential smoothing for missing-group losses (0 = last-value hold,
        1 = reset to 0 when group absent).
    clip : float
        Max absolute value of log-weights before softmax.
    """

    def __init__(
        self,
        n_groups: int,
        eta: float = 0.01,
        adj: float = 0.0,
        smoothing: float = 0.0,
        clip: float = 50.0,
    ) -> None:
        self.n_groups = n_groups
        self.eta = eta
        self.adj = adj
        self.smoothing = smoothing
        self.clip = clip

        # Initialize uniform weights on the simplex
        self._log_q = torch.zeros(n_groups)  # log-space weights
        self._q = torch.ones(n_groups) / n_groups  # normalized weights

        # Running group loss estimates (for missing-group handling)
        self._group_loss_ema = torch.zeros(n_groups)

        # History for logging
        self.weight_history: list[list[float]] = []
        self.loss_history:   list[list[float]] = []

    @property
    def weights(self) -> torch.Tensor:
        """Current group weights on the probability simplex."""
        return self._q.clone()

    def step(
        self,
        per_group_losses: torch.Tensor,
        group_sizes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Update group weights given per-group losses.

        Parameters
        ----------
        per_group_losses : Tensor, shape (n_groups,)
            Mean loss for each group in the current batch.
            Use NaN for groups absent in this batch.
        group_sizes : Tensor, shape (n_groups,), optional
            Total training-set group sizes (for generalization adjustment).

        Returns
        -------
        updated_weights : Tensor, shape (n_groups,)
        """
        losses = per_group_losses.clone().detach().float()
        present_mask = ~torch.isnan(losses)

        # Handle missing groups: use EMA of past losses
        for k in range(self.n_groups):
            if not present_mask[k]:
                losses[k] = self._group_loss_ema[k]
            else:
                # Update EMA
                alpha = self.smoothing
                self._group_loss_ema[k] = (
                    alpha * self._group_loss_ema[k] + (1 - alpha) * losses[k]
                )

        # Generalization adjustment
        if self.adj > 0 and group_sizes is not None:
            adj_vec = torch.zeros(self.n_groups)
            for k in range(self.n_groups):
                n_k = max(int(group_sizes[k].item()), 1)
                adj_vec[k] = math.sqrt(self.adj / n_k)
            losses = losses + adj_vec

        # Guard against NaN/Inf in losses
        losses = torch.nan_to_num(losses, nan=0.0, posinf=10.0, neginf=0.0)

        # Update log-weights
        self._log_q = self._log_q + self.eta * losses

        # Clip to prevent numerical overflow in softmax
        self._log_q = torch.clamp(self._log_q, -self.clip, self.clip)

        # Normalize via softmax
        self._q = F.softmax(self._log_q, dim=0)

        return self._q.clone()

    def log_epoch(self) -> None:
        """Record current weights and losses for plotting."""
        self.weight_history.append(self._q.tolist())
        self.loss_history.append(self._group_loss_ema.tolist())

    def state_dict(self) -> dict:
        return {
            "log_q": self._log_q.tolist(),
            "q": self._q.tolist(),
            "group_loss_ema": self._group_loss_ema.tolist(),
            "weight_history": self.weight_history,
            "loss_history": self.loss_history,
            "eta": self.eta,
            "adj": self.adj,
            "n_groups": self.n_groups,
        }

    def load_state_dict(self, state: dict) -> None:
        self._log_q = torch.tensor(state["log_q"])
        self._q = torch.tensor(state["q"])
        self._group_loss_ema = torch.tensor(state["group_loss_ema"])
        self.weight_history = state["weight_history"]
        self.loss_history = state["loss_history"]
        self.eta = state["eta"]
        self.adj = state["adj"]

    def reset(self) -> None:
        """Reset weights to uniform."""
        self._log_q = torch.zeros(self.n_groups)
        self._q = torch.ones(self.n_groups) / self.n_groups
        self._group_loss_ema = torch.zeros(self.n_groups)

    def __repr__(self) -> str:
        weights_str = ", ".join(f"{w:.3f}" for w in self._q.tolist())
        return f"GroupDROWeights(n={self.n_groups}, eta={self.eta}, q=[{weights_str}])"


# ---------------------------------------------------------------------------
# Per-batch group loss computation
# ---------------------------------------------------------------------------

def compute_per_group_losses(
    losses: torch.Tensor,
    group_ids: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    """
    Compute mean per-group losses from per-sample losses.

    Parameters
    ----------
    losses : Tensor, shape (batch,)
        Per-sample loss values.
    group_ids : Tensor, shape (batch,)
        Group id for each sample.
    n_groups : int

    Returns
    -------
    per_group : Tensor, shape (n_groups,)
        Mean loss per group. NaN for groups not present in this batch.
    """
    per_group = torch.full((n_groups,), float("nan"))
    for k in range(n_groups):
        mask = group_ids == k
        if mask.any():
            per_group[k] = losses[mask].mean()
    return per_group


# ---------------------------------------------------------------------------
# DRO training step helper
# ---------------------------------------------------------------------------

def dro_loss(
    per_sample_losses: torch.Tensor,
    group_ids: torch.Tensor,
    group_weights: torch.Tensor,
    n_groups: int,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute the DRO objective: weighted sum of per-group losses.

    This is the training loss used to update model parameters.
    The group weights are treated as constants (detached from graph).

    Parameters
    ----------
    per_sample_losses : Tensor, shape (batch,)
    group_ids : Tensor, shape (batch,)
    group_weights : Tensor, shape (n_groups,)  — from GroupDROWeights
    n_groups : int
    reduction : "mean" or "sum"

    Returns
    -------
    loss : scalar Tensor
    """
    per_group = compute_per_group_losses(per_sample_losses, group_ids, n_groups)
    w = group_weights.detach().to(per_sample_losses.device)

    # Replace NaN with 0 for groups absent in batch
    valid = ~torch.isnan(per_group)
    per_group = torch.nan_to_num(per_group, nan=0.0)

    if reduction == "mean":
        # Weighted average over present groups
        total_w = w[valid].sum()
        if total_w < 1e-9:
            return per_sample_losses.mean()
        return (w * per_group)[valid].sum() / total_w
    else:
        return (w * per_group).sum()
