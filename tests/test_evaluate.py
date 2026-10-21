"""
tests/test_evaluate.py
-----------------------
Unit tests for evaluation metrics.
"""

import numpy as np
import pytest
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate import (
    accuracy,
    per_class_metrics,
    macro_f1,
    confusion_matrix,
    per_group_metrics,
    worst_group_accuracy,
    per_subject_metrics,
)
from src.data.dataset import GROUP_NAMES, N_GROUPS


# ---------------------------------------------------------------------------
# accuracy
# ---------------------------------------------------------------------------

class TestAccuracy:

    def test_perfect(self):
        preds = np.array([0, 1, 2, 3])
        labels = np.array([0, 1, 2, 3])
        assert accuracy(preds, labels) == 1.0

    def test_all_wrong(self):
        preds = np.array([1, 2, 3, 0])
        labels = np.array([0, 1, 2, 3])
        assert accuracy(preds, labels) == 0.0

    def test_partial(self):
        preds = np.array([0, 1, 3, 3])
        labels = np.array([0, 1, 2, 3])
        assert accuracy(preds, labels) == pytest.approx(0.75)

    def test_empty(self):
        assert math.isnan(accuracy(np.array([]), np.array([])))


# ---------------------------------------------------------------------------
# per_class_metrics
# ---------------------------------------------------------------------------

class TestPerClassMetrics:

    def test_perfect_4class(self):
        preds  = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        labels = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        m = per_class_metrics(preds, labels, n_classes=4)
        for c in ["pv", "nv", "pn", "nn"]:
            assert m[c]["f1"] == pytest.approx(1.0)

    def test_all_predict_class0(self):
        preds  = np.zeros(8, dtype=int)
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        m = per_class_metrics(preds, labels, n_classes=4)
        # Class 0: TP=2, FP=6, FN=0
        assert m["pv"]["recall"] == pytest.approx(1.0)
        # Classes 1,2,3 have 0 TP
        assert m["nv"]["recall"] == pytest.approx(0.0)

    def test_support_counts(self):
        labels = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3])
        preds  = labels.copy()
        m = per_class_metrics(preds, labels, n_classes=4)
        assert m["pv"]["support"] == 3
        assert m["nv"]["support"] == 1
        assert m["pn"]["support"] == 2
        assert m["nn"]["support"] == 4


# ---------------------------------------------------------------------------
# macro_f1
# ---------------------------------------------------------------------------

class TestMacroF1:

    def test_perfect(self):
        preds = labels = np.array([0, 1, 2, 3])
        assert macro_f1(preds, labels) == pytest.approx(1.0)

    def test_random_chance_roughly_0_25(self):
        rng = np.random.default_rng(42)
        preds  = rng.integers(0, 4, 10000)
        labels = rng.integers(0, 4, 10000)
        f1 = macro_f1(preds, labels)
        assert 0.2 < f1 < 0.3  # rough expected range


# ---------------------------------------------------------------------------
# confusion_matrix
# ---------------------------------------------------------------------------

class TestConfusionMatrix:

    def test_perfect_diagonal(self):
        preds = labels = np.array([0, 1, 2, 3] * 5)
        cm = confusion_matrix(preds, labels)
        assert cm.shape == (4, 4)
        assert np.all(np.diag(cm) > 0)
        off_diag = cm - np.diag(np.diag(cm))
        assert off_diag.sum() == 0

    def test_shape(self):
        preds  = np.zeros(10, dtype=int)
        labels = np.zeros(10, dtype=int)
        cm = confusion_matrix(preds, labels)
        assert cm.shape == (4, 4)


# ---------------------------------------------------------------------------
# per_group_metrics
# ---------------------------------------------------------------------------

class TestPerGroupMetrics:

    def test_all_groups_present(self):
        n = 40
        preds  = np.random.randint(0, 4, n)
        labels = np.random.randint(0, 4, n)
        groups = np.repeat(np.arange(N_GROUPS), n // N_GROUPS)
        m = per_group_metrics(preds, labels, groups)
        assert len(m) == N_GROUPS
        for gname in GROUP_NAMES:
            assert gname in m

    def test_missing_group_nan(self):
        preds  = np.array([0, 1])
        labels = np.array([0, 1])
        groups = np.array([0, 0])  # only group 0
        m = per_group_metrics(preds, labels, groups)
        assert m[GROUP_NAMES[0]]["n"] == 2
        for k in [1, 2, 3]:
            assert math.isnan(m[GROUP_NAMES[k]]["accuracy"])
            assert m[GROUP_NAMES[k]]["n"] == 0

    def test_perfect_accuracy_per_group(self):
        n = 8
        preds  = np.arange(n) % 4
        labels = np.arange(n) % 4
        groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        m = per_group_metrics(preds, labels, groups)
        for gname in GROUP_NAMES:
            assert m[gname]["accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# worst_group_accuracy
# ---------------------------------------------------------------------------

class TestWorstGroupAccuracy:

    def test_returns_min(self):
        pg = {
            GROUP_NAMES[0]: {"accuracy": 0.8, "n": 10},
            GROUP_NAMES[1]: {"accuracy": 0.5, "n": 10},
            GROUP_NAMES[2]: {"accuracy": 0.9, "n": 10},
            GROUP_NAMES[3]: {"accuracy": 0.6, "n": 10},
        }
        assert worst_group_accuracy(pg) == pytest.approx(0.5)

    def test_ignores_empty_groups(self):
        pg = {
            GROUP_NAMES[0]: {"accuracy": 0.8, "n": 10},
            GROUP_NAMES[1]: {"accuracy": float("nan"), "n": 0},
            GROUP_NAMES[2]: {"accuracy": 0.7, "n": 10},
            GROUP_NAMES[3]: {"accuracy": float("nan"), "n": 0},
        }
        assert worst_group_accuracy(pg) == pytest.approx(0.7)

    def test_all_empty(self):
        pg = {gn: {"accuracy": float("nan"), "n": 0} for gn in GROUP_NAMES}
        assert math.isnan(worst_group_accuracy(pg))


# ---------------------------------------------------------------------------
# per_subject_metrics
# ---------------------------------------------------------------------------

class TestPerSubjectMetrics:

    def test_basic(self):
        preds   = np.array([0, 1, 2, 3, 0, 1])
        labels  = np.array([0, 1, 2, 3, 1, 0])
        subjects = ["G002", "G002", "G003", "G003", "G003", "G003"]
        m = per_subject_metrics(preds, labels, subjects)
        assert "G002" in m
        assert "G003" in m
        assert m["G002"]["accuracy"] == pytest.approx(1.0)
        assert m["G003"]["accuracy"] == pytest.approx(0.5)
        assert m["G003"]["n"] == 4

    def test_single_subject(self):
        preds   = np.array([0, 1])
        labels  = np.array([0, 0])
        subjects = ["G002", "G002"]
        m = per_subject_metrics(preds, labels, subjects)
        assert m["G002"]["n"] == 2
        assert m["G002"]["accuracy"] == pytest.approx(0.5)
