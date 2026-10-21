"""
tests/test_model.py
-------------------
Unit tests for the multimodal model architecture.

Tests run on random tensors (no real data needed).
"""

import pytest
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.encoders import TemporalCNNEncoder, EEGEncoder, MEGEncoder, AdaptiveEncoder
from src.models.fusion import MultimodalModel, ClassifierHead, build_model


# ---------------------------------------------------------------------------
# Minimal config for testing
# ---------------------------------------------------------------------------

def make_cfg(
    eeg_use_ch=57,
    meg_use_ch=204,
    seq_len=200,
    hidden=16,
    layers=2,
    kernel=3,
    dropout=0.0,
    shared_dim=32,
    n_classes=4,
):
    return {
        "model": {
            "eeg_use_channels":  eeg_use_ch,
            "meg_use_channels":  meg_use_ch,
            "seq_len":           seq_len,
            "encoder_hidden":    hidden,
            "encoder_layers":    layers,
            "encoder_kernel_size": kernel,
            "encoder_dropout":   dropout,
            "shared_dim":        shared_dim,
            "n_classes":         n_classes,
            "classifier_dropout": 0.0,
        }
    }


# ---------------------------------------------------------------------------
# TemporalCNNEncoder
# ---------------------------------------------------------------------------

class TestTemporalCNNEncoder:

    def test_output_shape(self):
        enc = TemporalCNNEncoder(in_channels=57, repr_dim=32, hidden=16, n_layers=2)
        x = torch.randn(4, 57, 200)
        out = enc(x)
        assert out.shape == (4, 32)

    def test_single_sample(self):
        enc = TemporalCNNEncoder(in_channels=10, repr_dim=16, hidden=8, n_layers=2)
        x = torch.randn(1, 10, 100)
        out = enc(x)
        assert out.shape == (1, 16)

    def test_meg_channels(self):
        enc = TemporalCNNEncoder(in_channels=204, repr_dim=64, hidden=32, n_layers=3)
        x = torch.randn(8, 204, 200)
        out = enc(x)
        assert out.shape == (8, 64)

    def test_no_nan_output(self):
        enc = TemporalCNNEncoder(in_channels=57, repr_dim=32, hidden=16, n_layers=2)
        x = torch.randn(4, 57, 200)
        out = enc(x)
        assert not torch.any(torch.isnan(out))

    def test_gradient_flows(self):
        enc = TemporalCNNEncoder(in_channels=10, repr_dim=8, hidden=8, n_layers=2)
        x = torch.randn(2, 10, 50, requires_grad=True)
        out = enc(x)
        out.sum().backward()
        assert x.grad is not None


# ---------------------------------------------------------------------------
# AdaptiveEncoder (padding/truncation)
# ---------------------------------------------------------------------------

class TestAdaptiveEncoder:

    def test_pad_missing_channels(self):
        base = TemporalCNNEncoder(in_channels=57, repr_dim=16, hidden=8, n_layers=2)
        enc = AdaptiveEncoder(base)
        x = torch.randn(2, 40, 100)  # fewer channels than expected
        out = enc(x)
        assert out.shape == (2, 16)

    def test_truncate_extra_channels(self):
        base = TemporalCNNEncoder(in_channels=57, repr_dim=16, hidden=8, n_layers=2)
        enc = AdaptiveEncoder(base)
        x = torch.randn(2, 70, 100)  # more channels than expected
        out = enc(x)
        assert out.shape == (2, 16)

    def test_exact_channels(self):
        base = TemporalCNNEncoder(in_channels=57, repr_dim=16, hidden=8, n_layers=2)
        enc = AdaptiveEncoder(base)
        x = torch.randn(2, 57, 100)
        out = enc(x)
        assert out.shape == (2, 16)


# ---------------------------------------------------------------------------
# MultimodalModel
# ---------------------------------------------------------------------------

class TestMultimodalModel:

    def test_eeg_forward(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        x = torch.randn(4, 57, 200)
        logits = model(x, "eeg")
        assert logits.shape == (4, 4)

    def test_meg_forward(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        x = torch.randn(4, 204, 200)
        logits = model(x, "meg")
        assert logits.shape == (4, 4)

    def test_mixed_batch(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        # 2 EEG samples + 2 MEG (use 57 ch for both since AdaptiveEncoder pads/truncates)
        x = torch.randn(4, 57, 200)
        modalities = ["eeg", "eeg", "meg", "meg"]
        logits = model(x, modalities)
        assert logits.shape == (4, 4)

    def test_no_nan_logits(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        x = torch.randn(8, 57, 200)
        logits = model(x, "eeg")
        assert not torch.any(torch.isnan(logits))

    def test_parameter_count_positive(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        assert model.count_parameters() > 0

    def test_build_model_factory(self):
        cfg = make_cfg()
        model = build_model(cfg)
        assert isinstance(model, MultimodalModel)

    def test_get_repr_shape(self):
        cfg = make_cfg(shared_dim=32)
        model = MultimodalModel(cfg)
        x = torch.randn(3, 57, 200)
        repr_ = model.get_repr(x, "eeg")
        assert repr_.shape == (3, 32)

    def test_gradient_flows_through_model(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        x = torch.randn(4, 57, 200)
        labels = torch.randint(0, 4, (4,))
        import torch.nn.functional as F
        logits = model(x, "eeg")
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        # Check at least one parameter has a gradient
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_train_eval_modes(self):
        cfg = make_cfg()
        model = MultimodalModel(cfg)
        model.train()
        x = torch.randn(4, 57, 200)
        logits_train = model(x, "eeg")
        model.eval()
        with torch.no_grad():
            logits_eval = model(x, "eeg")
        # Both should produce valid tensors
        assert logits_train.shape == logits_eval.shape


# ---------------------------------------------------------------------------
# ClassifierHead
# ---------------------------------------------------------------------------

class TestClassifierHead:

    def test_output_shape(self):
        head = ClassifierHead(in_dim=128, n_classes=4, dropout=0.0)
        x = torch.randn(8, 128)
        out = head(x)
        assert out.shape == (8, 4)

    def test_no_nan(self):
        head = ClassifierHead(in_dim=64, n_classes=4, dropout=0.0)
        x = torch.randn(4, 64)
        out = head(x)
        assert not torch.any(torch.isnan(out))
