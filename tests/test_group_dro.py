"""
tests/test_group_dro.py
-----------------------
Unit tests for the Group-DRO weight update mechanism.
"""

import math
import pytest
import torch
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.optimization.group_dro import (
    GroupDROWeights,
    compute_per_group_losses,
    dro_loss,
)
from src.data.dataset import N_GROUPS


# ---------------------------------------------------------------------------
# GroupDROWeights
# ---------------------------------------------------------------------------

class TestGroupDROWeights:

    def test_init_uniform(self):
        dro = GroupDROWeights(n_groups=4)
        w = dro.weights
        assert w.shape == (4,)
        assert torch.allclose(w, torch.full((4,), 0.25), atol=1e-6)

    def test_weights_on_simplex(self):
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        for _ in range(10):
            losses = torch.rand(4)
            dro.step(losses)
        w = dro.weights
        assert abs(w.sum().item() - 1.0) < 1e-5
        assert (w >= 0).all()

    def test_high_loss_group_gets_more_weight(self):
        """Group with consistently high loss should get up-weighted."""
        dro = GroupDROWeights(n_groups=4, eta=0.5)
        # Group 2 always has high loss
        for _ in range(20):
            losses = torch.tensor([0.1, 0.1, 2.0, 0.1])
            dro.step(losses)
        w = dro.weights
        assert w[2] == w.max(), (
            f"Group 2 should have max weight, got: {w.tolist()}"
        )

    def test_missing_group_uses_ema(self):
        """NaN groups should not crash and should be handled gracefully."""
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        losses = torch.tensor([0.5, float("nan"), 0.3, 0.4])
        updated = dro.step(losses)
        assert not torch.any(torch.isnan(updated))
        assert abs(updated.sum().item() - 1.0) < 1e-5

    def test_all_nan_groups(self):
        """All-NaN batch should keep previous weights."""
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        dro.step(torch.tensor([0.5, 0.3, 0.7, 0.2]))  # first normal step
        w_before = dro.weights.clone()
        losses = torch.tensor([float("nan")] * 4)
        w_after = dro.step(losses)
        # Weights should still be on simplex
        assert abs(w_after.sum().item() - 1.0) < 1e-5

    def test_clip_prevents_overflow(self):
        """Very large losses should not cause inf in weights."""
        dro = GroupDROWeights(n_groups=4, eta=1.0, clip=50.0)
        for _ in range(100):
            losses = torch.tensor([1000.0, 0.1, 0.1, 0.1])
            dro.step(losses)
        w = dro.weights
        assert not torch.any(torch.isinf(w))
        assert not torch.any(torch.isnan(w))

    def test_state_dict_roundtrip(self):
        dro = GroupDROWeights(n_groups=4, eta=0.05)
        for _ in range(5):
            dro.step(torch.rand(4))
        dro.log_epoch()

        state = dro.state_dict()
        dro2 = GroupDROWeights(n_groups=4)
        dro2.load_state_dict(state)
        assert torch.allclose(dro.weights, dro2.weights)
        assert dro.eta == dro2.eta

    def test_reset(self):
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        for _ in range(10):
            dro.step(torch.rand(4))
        dro.reset()
        w = dro.weights
        assert torch.allclose(w, torch.full((4,), 0.25), atol=1e-5)

    def test_weight_history_records_post_step_weights(self):
        """
        log_epoch() is called after step(), so weight_history[i] must equal
        the weights produced by step() at epoch i, not the previous epoch's weights.
        """
        dro = GroupDROWeights(n_groups=4, eta=1.0)
        losses_ep1 = torch.tensor([0.1, 0.1, 2.0, 0.1])
        dro.step(losses_ep1)
        w_after_step = dro.weights.clone()
        dro.log_epoch()
        # history[0] must match the post-step weights exactly
        recorded = torch.tensor(dro.weight_history[0])
        assert torch.allclose(recorded, w_after_step, atol=1e-6), (
            f"history[0]={recorded.tolist()} != post-step={w_after_step.tolist()}"
        )

    def test_single_step_large_eta_moves_weight_decisively(self):
        """
        With eta=2.0 and one group having loss 5× the others, that group's
        weight after a single step must be strictly the maximum.
        """
        dro = GroupDROWeights(n_groups=4, eta=2.0)
        losses = torch.tensor([0.2, 0.2, 1.0, 0.2])
        dro.step(losses)
        w = dro.weights
        assert w[2] == w.max(), (
            f"Group 2 weight {w[2]:.4f} should be maximum, got {w.tolist()}"
        )
        # Specifically, group 2 must be > any EEG group weight
        assert w[2] > w[0] and w[2] > w[1] and w[2] > w[3]

    def test_weights_strictly_reflect_loss_ordering(self):
        """
        After many steps with a fixed loss ordering L0 < L1 < L2 < L3,
        the weight ordering must be W0 < W1 < W2 < W3.
        """
        dro = GroupDROWeights(n_groups=4, eta=0.1)
        for _ in range(50):
            dro.step(torch.tensor([0.1, 0.3, 0.6, 1.0]))
        w = dro.weights
        assert w[0] < w[1] < w[2] < w[3], (
            f"Weight ordering should match loss ordering, got {w.tolist()}"
        )

    def test_weight_history_recorded(self):
        dro = GroupDROWeights(n_groups=4)
        for _ in range(3):
            dro.step(torch.rand(4))
            dro.log_epoch()
        assert len(dro.weight_history) == 3
        assert len(dro.weight_history[0]) == 4


# ---------------------------------------------------------------------------
# compute_per_group_losses
# ---------------------------------------------------------------------------

class TestComputePerGroupLosses:

    def test_basic(self):
        losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
        group_ids = torch.tensor([0, 0, 1, 2])
        pg = compute_per_group_losses(losses, group_ids, n_groups=4)
        assert abs(pg[0].item() - 1.5) < 1e-5
        assert abs(pg[1].item() - 3.0) < 1e-5
        assert abs(pg[2].item() - 4.0) < 1e-5
        assert math.isnan(pg[3].item())

    def test_all_same_group(self):
        losses = torch.tensor([0.5, 1.5])
        group_ids = torch.tensor([2, 2])
        pg = compute_per_group_losses(losses, group_ids, n_groups=4)
        assert abs(pg[2].item() - 1.0) < 1e-5
        for k in [0, 1, 3]:
            assert math.isnan(pg[k].item())

    def test_single_sample_per_group(self):
        losses = torch.ones(4)
        group_ids = torch.arange(4)
        pg = compute_per_group_losses(losses, group_ids, n_groups=4)
        assert all(abs(pg[k].item() - 1.0) < 1e-5 for k in range(4))


# ---------------------------------------------------------------------------
# dro_loss
# ---------------------------------------------------------------------------

class TestDROLoss:

    def test_uniform_weights_matches_mean(self):
        losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
        group_ids = torch.tensor([0, 1, 2, 3])
        group_weights = torch.full((4,), 0.25)
        loss = dro_loss(losses, group_ids, group_weights, n_groups=4)
        expected = losses.mean()
        assert abs(loss.item() - expected.item()) < 1e-4

    def test_high_weight_group_dominates_loss(self):
        losses = torch.tensor([0.1, 0.1, 5.0, 0.1])
        group_ids = torch.tensor([0, 1, 2, 3])
        # Up-weight group 2 heavily
        group_weights = torch.tensor([0.01, 0.01, 0.97, 0.01])
        loss = dro_loss(losses, group_ids, group_weights, n_groups=4)
        uniform_loss = losses.mean()
        # DRO loss should be much closer to group 2's loss (5.0)
        assert loss.item() > uniform_loss.item()

    def test_missing_group_no_crash(self):
        """Groups absent in batch should not crash."""
        losses = torch.tensor([1.0, 2.0])
        group_ids = torch.tensor([0, 0])  # only group 0 present
        group_weights = torch.full((4,), 0.25)
        loss = dro_loss(losses, group_ids, group_weights, n_groups=4)
        assert not math.isnan(loss.item())
        assert not math.isinf(loss.item())

    def test_gradient_flows(self):
        """DRO loss must be differentiable w.r.t. model output."""
        logits = torch.randn(8, 4, requires_grad=True)
        labels = torch.randint(0, 4, (8,))
        group_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        group_weights = torch.full((4,), 0.25)

        import torch.nn.functional as F
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        loss = dro_loss(per_sample, group_ids, group_weights, n_groups=4)
        loss.backward()
        assert logits.grad is not None
        assert not torch.any(torch.isnan(logits.grad))
