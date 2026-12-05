"""foodkg.m1.figures on tiny made-up entries (G17; no real data, matplotlib optional)."""

import pandas as pd
import pytest

from foodkg.m1 import figures

NUTS = ("fat", "saturated_fat", "sugars", "salt")


def entry(model, with_fndds, seed, ev, f1, mf=0.2):
    return {"model": model, "with_fndds": with_fndds, "seed": seed, "eval": ev,
            "macro_f1": {n: f1 for n in NUTS} | ({"sugars": None} if ev == "arab_test" else {}),
            "most_frequent": {"macro_f1": {n: mf for n in NUTS}}}


ENTRIES = [entry("rgcn", True, 0, "fndds_test", 0.6), entry("rgcn", True, 1, "fndds_test", 0.8),
           entry("mlp", True, 0, "fndds_test", 0.5), entry("rgcn", True, 0, "arab_test", 0.4),
           entry("rgcn", False, 0, "arab_test", 0.3), entry("calculator", True, 0, "calculator", 1)]


def test_macro_f1_table_mean_std_and_most_frequent():
    t = figures.macro_f1_table(ENTRIES).set_index(["eval", "nutrient", "label"])
    r = t.loc[("fndds_test", "fat", "M1 (R-GCN)")]
    assert r["mean"] == pytest.approx(0.7) and r["std"] == pytest.approx(0.1414, abs=1e-3)
    assert r["n_seeds"] == 2
    assert t.loc[("fndds_test", "fat", "MLP"), "std"] == 0.0
    assert t.loc[("arab_test", "fat", "M1, Arab only"), "mean"] == pytest.approx(0.3)
    assert t.loc[("fndds_test", "salt", figures.MOST_FREQUENT), "mean"] == pytest.approx(0.2)


def test_single_class_and_unknown_evals_are_left_out():
    t = figures.macro_f1_table(ENTRIES)
    assert not ((t["eval"] == "arab_test") & (t["nutrient"] == "sugars")
                & (t["label"] != figures.MOST_FREQUENT)).any()
    assert set(t["eval"]) == {"fndds_test", "arab_test"}  # no arab_cv yet, no calculator


def test_most_frequent_line_ignores_arab_only_runs():
    # an Arab-only run has its own majority class; listed first, it must not set the line
    first = [entry("rgcn", False, 0, "arab_test", 0.3, mf=0.9)] + ENTRIES
    t = figures.macro_f1_table(first).set_index(["eval", "nutrient", "label"])
    assert t.loc[("arab_test", "fat", figures.MOST_FREQUENT), "mean"] == pytest.approx(0.2)


def test_truth_levels_without_lu_edges_is_empty():
    edges = pd.DataFrame({"head": ["dish:arab:hummus"], "relation": ["has_level"],
                          "tail": ["level:fat:low"], "source": ["aub"], "status": ["verified"]})
    t = figures.truth_levels(edges, {"train": [], "test": ["hummus"]})
    assert t.empty and list(t.columns) == ["dish", "nutrient", "level"]


def test_truth_levels_uses_lu_test_edges_only():
    edges = pd.DataFrame({
        "head": ["dish:arab:hummus", "dish:arab:hummus", "dish:arab:tabbouleh",
                 "dish:arab:hummus"],
        "relation": ["has_level"] * 4,
        "tail": ["level:fat:medium", "level:salt:high", "level:fat:low", "level:fat:high"],
        "source": ["lu", "lu", "aub", "lu"],
        "status": ["verified", "verified", "verified", "removed"]})
    t = figures.truth_levels(edges, {"train": ["tabbouleh"], "test": ["hummus"]})
    assert sorted(zip(t["nutrient"], t["level"], strict=True)) == [
        ("fat", "medium"), ("salt", "high")]


def test_confusion_counts_rows_true_columns_predicted():
    truth = pd.DataFrame({"dish": ["d1", "d2", "d3"], "nutrient": ["fat"] * 3,
                          "level": ["medium", "medium", "low"]})
    preds = pd.DataFrame({"dish": ["d1", "d2", "d3", "d1"], "nutrient": ["fat"] * 4,
                          "predicted_level": ["medium", "low", "low", "high"],
                          "model": ["main_seed0"] * 3 + ["cv_fold0"]})
    m = figures.confusion(preds, truth, ("fat",))["fat"]
    assert m.tolist() == [[1, 0, 0], [1, 1, 0], [0, 0, 0]]


def test_plots_write_small_pngs(tmp_path):
    pytest.importorskip("matplotlib")
    f1 = figures.plot_macro_f1(figures.macro_f1_table(ENTRIES), tmp_path / "a.png")
    assert f1.read_bytes()[:4] == b"\x89PNG" and f1.stat().st_size < figures.MAX_BYTES
    truth = pd.DataFrame({"dish": ["d1"], "nutrient": ["salt"], "level": ["medium"]})
    preds = pd.DataFrame({"dish": ["d1"], "nutrient": ["salt"], "predicted_level": ["high"],
                          "model": ["main_seed0"]})
    f2 = figures.plot_confusion(figures.confusion(preds, truth, ("fat", "salt")),
                                tmp_path / "b.png")
    assert f2.stat().st_size < figures.MAX_BYTES
