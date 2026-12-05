"""M1 metrics: levels (accuracy, macro-F1), filtered link ranks (MRR, Hits@10), AUC.

Owner: Member 2.

Levels: one value per nutrient. Macro-F1 averages over the classes present in the TRUE labels
of that set (a class nobody has cannot be found or missed). A nutrient that is single-class on a
set (sugars on arab_test, configs/eval.yaml) reports accuracy only: macro_f1 is None.
Labels are 0/1/2 = low/medium/high; -1 = missing and is skipped.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from foodkg.levels import LEVELS, NUTRIENTS


def level_metrics(
    y_true, y_pred, single_class: Iterable[str] = ()
) -> dict[str, dict[str, object]]:
    """{"accuracy", "macro_f1", "n_labels", "class_counts"}, each keyed by nutrient.

    y_true, y_pred: [n, 4] arrays (nutrients in levels.NUTRIENTS order); y_true -1 = missing.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    single = set(single_class)
    out: dict[str, dict[str, object]] = {"accuracy": {}, "macro_f1": {}, "n_labels": {},
                                         "class_counts": {}}
    for j, nutrient in enumerate(NUTRIENTS):
        keep = y_true[:, j] >= 0
        t, p = y_true[keep, j], y_pred[keep, j]
        out["n_labels"][nutrient] = int(keep.sum())
        out["class_counts"][nutrient] = {lv: int((t == i).sum()) for i, lv in enumerate(LEVELS)}
        if len(t) == 0:
            out["accuracy"][nutrient] = None
            out["macro_f1"][nutrient] = None
            continue
        out["accuracy"][nutrient] = float((t == p).mean())
        present = sorted(set(t.tolist()))
        if nutrient in single:
            out["macro_f1"][nutrient] = None
        else:
            out["macro_f1"][nutrient] = float(
                f1_score(t, p, labels=present, average="macro", zero_division=0))
    return out


def mean_macro_f1(y_true, y_pred) -> float:
    """Mean over nutrients (with at least one label) of the macro-F1: the early-stopping score."""
    m = level_metrics(y_true, y_pred)["macro_f1"]
    values = [v for v in m.values() if v is not None]
    return float(np.mean(values)) if values else 0.0


def majority_classes(y_train) -> list[int]:
    """Per nutrient, the most frequent training class (ties -> the lower level); 0 if none."""
    y = np.asarray(y_train)
    out = []
    for j in range(y.shape[1]):
        col = y[:, j][y[:, j] >= 0]
        out.append(int(np.bincount(col, minlength=len(LEVELS)).argmax()) if len(col) else 0)
    return out


def filtered_ranks(
    scores_fn: Callable[[int], np.ndarray],
    held_out: Sequence[tuple[int, int]],
    known: Mapping[int, set[int]],
    candidates: Sequence[int],
) -> dict[str, float]:
    """Filtered MRR and Hits@10 for held-out (dish, ingredient) pairs.

    scores_fn(dish) -> score of every candidate ingredient (same order as ``candidates``);
    known[dish] = the dish's other true ingredients, removed from the ranking (filtered).
    """
    pos = {c: i for i, c in enumerate(candidates)}
    rr, hits = [], []
    for dish, ing in held_out:
        scores = np.asarray(scores_fn(dish), dtype=float).copy()
        for other in known.get(dish, set()):
            if other != ing and other in pos:
                scores[pos[other]] = -np.inf
        rank = 1 + int((scores > scores[pos[ing]]).sum())
        rr.append(1.0 / rank)
        hits.append(rank <= 10)
    return {"mrr": float(np.mean(rr)) if rr else 0.0,
            "hits@10": float(np.mean(hits)) if hits else 0.0, "n": len(rr)}


def auc(scores, labels) -> float | None:
    """ROC AUC (label 1 = positive); None when only one class is present."""
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores, dtype=float)))
