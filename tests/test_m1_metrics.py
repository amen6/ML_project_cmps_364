"""foodkg.m1.metrics (no torch needed)."""

import numpy as np

from foodkg.m1 import metrics


def test_level_metrics_macro_f1_over_present_classes():
    y_true = np.array([[0, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, -1], [1, 2, 0, 2]])
    y_pred = np.array([[0, 0, 0, 1], [1, 1, 0, 1], [1, 1, 0, 0], [1, 1, 1, 2]])
    m = metrics.level_metrics(y_true, y_pred, single_class=["sugars"])
    assert m["accuracy"]["fat"] == 0.75
    assert m["n_labels"]["salt"] == 3  # -1 skipped
    assert m["class_counts"]["fat"] == {"low": 2, "medium": 2, "high": 0}
    assert m["macro_f1"]["sugars"] is None  # single-class on this set: accuracy only
    assert m["accuracy"]["sugars"] == 0.75
    # fat: classes 0 and 1 present; F1(0) = 2/3, F1(1) = 0.8
    assert abs(m["macro_f1"]["fat"] - (2 / 3 + 0.8) / 2) < 1e-9


def test_majority_classes_skip_missing():
    y = np.array([[0, -1, 2, 1], [0, -1, 2, 1], [1, -1, 0, 1]])
    assert metrics.majority_classes(y) == [0, 0, 2, 1]


def test_filtered_ranks():
    candidates = [10, 11, 12, 13]
    scores = {0: np.array([0.9, 0.8, 0.1, 0.5])}
    # true held-out ingredient 11; 10 is another true ingredient of dish 0 -> filtered out
    r = metrics.filtered_ranks(lambda d: scores[d], [(0, 11)], {0: {10, 11}}, candidates)
    assert r["mrr"] == 1.0 and r["hits@10"] == 1.0
    r = metrics.filtered_ranks(lambda d: scores[d], [(0, 12)], {0: {12}}, candidates)
    assert r["mrr"] == 0.25


def test_auc():
    assert metrics.auc([0.1, 0.9, 0.8, 0.2], [0, 1, 1, 0]) == 1.0
    assert metrics.auc([0.1, 0.2], [1, 1]) is None
