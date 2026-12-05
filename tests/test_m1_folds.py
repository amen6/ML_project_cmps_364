"""foodkg.m1.folds on the toy graph and small fixtures (the scoring test needs torch)."""

import json

import numpy as np
import pandas as pd
import pytest

from foodkg.m1 import folds
from m1_toy import toy_graph

SPLIT = {"train": ["tabbouleh"], "test": ["hummus"]}


def test_triple_folds_only_extracted_arab_contains_and_spread_within_dish():
    g = toy_graph()
    tf = folds.triple_folds(g.edges, 5, seed=42)
    expected = set(folds.extracted_triples(g.edges)["edge_id"])
    assert set(tf) == expected and len(expected) == 6  # 4 tabbouleh + 2 hummus; no may_contain
    tab = g.edges[(g.edges["head"] == "dish:arab:tabbouleh") & g.edges["edge_id"].isin(tf)]
    assert len({tf[e] for e in tab["edge_id"]}) == 4  # 4 triples -> 4 different folds
    assert tf == folds.triple_folds(g.edges, 5, seed=42)


def test_level_folds_never_hold_a_test_dish():
    train = [f"d{i}" for i in range(71)]
    lf = folds.level_folds(train, 5, seed=42)
    assert len(lf) == 71 and set(lf.values()) == {0, 1, 2, 3, 4}
    assert sorted(np.bincount(list(lf.values()))) == [14, 14, 14, 14, 15]
    assert "dish:arab:hummus" not in folds.level_folds(SPLIT["train"], 5, seed=42)


def test_corruptions_never_reuse_the_dishes_ingredients():
    triples = pd.DataFrame({"edge_id": ["e1", "e2", "e3", "e4"], "head": ["dish:arab:a"] * 4,
                            "tail": ["ing:1", "ing:2", "ing:3", "ing:4"]})
    ings = ["ing:1", "ing:2", "ing:3", "ing:4", "ing:5", "ing:6"]
    emb = np.eye(6, dtype=np.float32)
    emb[4] = emb[0] * 0.9 + 0.1  # ing:5 is the closest name to ing:1
    cor = folds.corruptions(triples, {"dish:arab:a": set(ings[:4])}, ings, emb, 1.0, seed=0)
    assert len(cor) == 4 and sorted(cor["kind"]) == ["random", "random", "similar", "similar"]
    assert set(cor["tail"]) <= {"ing:5", "ing:6"}
    first = cor[(cor["kind"] == "similar") & (cor["original_edge_id"] == "e1")]
    assert first.empty or first["tail"].iloc[0] == "ing:5"


def _write_run(root, fold, model, seed, levels, majority, scores=None, cor=None):
    d = folds.run_dir(lambda f: root / f"fold{f}", fold, model, seed)
    d.mkdir(parents=True)
    levels.to_csv(d / "levels.csv", index=False)
    (d / "majority.json").write_text(json.dumps(majority))
    if scores is not None:
        scores.to_csv(d / "triple_scores.csv", index=False)
        cor.to_csv(d / "corruptions.csv", index=False)


def test_collect_waits_for_all_folds_then_joins(tmp_path):
    def lv(dish, fold):
        return pd.DataFrame({"dish": [dish] * 4, "nutrient": ["fat", "saturated_fat", "sugars",
                             "salt"], "predicted_level": ["low", "low", "low", "high"],
                             "p_low": 1.0, "p_medium": 0.0, "p_high": 0.0,
                             "model": f"cv_fold{fold}"})
    cv_dir = lambda f: tmp_path / f"fold{f}"  # noqa: E731
    _write_run(tmp_path, 0, "mlp", 0, lv("dish:arab:a", 0), [0, 0, 0, 0])
    assert folds.collect(cv_dir, "mlp", 0, 2) is None
    _write_run(tmp_path, 1, "mlp", 0, lv("dish:arab:b", 1), [1, 1, 1, 1])
    col = folds.collect(cv_dir, "mlp", 0, 2)
    labels = {"dish:arab:a": [0, 0, 0, 2], "dish:arab:b": [1, -1, 0, 2]}
    y_true, y_pred, y_mf = folds.cv_level_arrays(col, labels)
    assert y_true.tolist() == [[0, 0, 0, 2], [1, -1, 0, 2]]
    assert y_pred.tolist() == [[0, 0, 0, 2], [0, 0, 0, 2]]
    assert y_mf.tolist() == [[0, 0, 0, 0], [1, 1, 1, 1]]  # each dish: its own fold's majority


def test_error_entries_auc_wrong_is_positive():
    col = {"triple_scores": pd.DataFrame({"edge_id": ["e1", "e2", "e3"], "fold": 0,
                                          "score": [0.9, 0.8, 0.2]}),
           "corruptions": pd.DataFrame({"dish": ["d", "d"], "original_edge_id": ["e1", "e2"],
                                        "tail": ["ing:9", "ing:8"], "kind": ["random", "similar"],
                                        "fold": 0, "score": [0.1, 0.3]})}
    labeled = pd.DataFrame({"edge_id": ["e1", "e3", "e9"], "label": ["correct", "wrong",
                                                                    "correct"]})
    cor, lab = folds.error_entries(col, 0, labeled)
    assert cor["eval"] == "corruptions" and cor["n_wrong"] == 2 and cor["n_correct"] == 3
    assert cor["auc"] == pytest.approx(5 / 6)  # 0.2 (a kept triple) beats 0.3 (a corruption)
    assert lab["auc"] == 1.0 and lab["n_unscored"] == 1


def test_link_scores_on_toy_graph():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from foodkg.graph import to_pyg
    from foodkg.m1 import features, train

    g = toy_graph()
    cfg = {"split_seed": 42, "val_arab_dishes": 0, "feature_encoder": "fake",
           "feature_prefix": "passage: ", "usda_features": ["fat", "saturated_fat", "sugars",
                                                            "salt"],
           "hidden": 8, "layers": 1, "dropout": 0.0, "lr": 0.01, "epochs": 3,
           "checkpoint_every": 10, "early_stopping_patience": 20, "arab_loss_weight": 0.2,
           "link_loss_weight": 1.0, "negatives_per_edge": 2, "class_weights": True}
    feats = features.build_features(
        g.nodes, pd.DataFrame(columns=["ndb", "fat", "saturated_fat", "sugars", "salt"]), cfg,
        encode=lambda t: np.random.default_rng(0).normal(size=(len(t), 384)).astype("float32"))
    tf = folds.triple_folds(g.edges, 5, 42)
    hide = {e for e, f in tf.items() if f == 0}
    m1 = to_pyg.build(g, feats, SPLIT, None, cfg, hide_edges=hide)
    res = train.run(cfg, m1, model="rgcn", seed=0, out_dir=None, hide_edges=hide)
    trip = folds.extracted_triples(g.edges)
    s = folds.link_scores(res["net"], m1.data, m1.index, list(trip["head"]), list(trip["tail"]))
    assert s.shape == (len(trip),) and ((s >= 0) & (s <= 1)).all()
    assert isinstance(s, np.ndarray) and not torch.is_tensor(s)


def test_link_holdout_takes_a_fraction_of_arab_contains():
    g = toy_graph()
    held = folds.link_holdout(g.edges, 0.5, seed=42)
    arab = g.edges[(g.edges["relation"] == "contains")]
    assert len(held) == 3 and held <= set(arab["edge_id"])
    assert held == folds.link_holdout(g.edges, 0.5, seed=42)


def test_held_out_ranks_on_toy_graph():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from foodkg.graph import to_pyg
    from foodkg.m1 import features, train

    g = toy_graph()
    cfg = {"split_seed": 42, "val_arab_dishes": 0, "feature_encoder": "fake",
           "feature_prefix": "passage: ", "usda_features": ["fat", "saturated_fat", "sugars",
                                                            "salt"],
           "hidden": 8, "layers": 1, "dropout": 0.0, "lr": 0.01, "epochs": 3,
           "checkpoint_every": 10, "early_stopping_patience": 20, "arab_loss_weight": 0.2,
           "link_loss_weight": 1.0, "negatives_per_edge": 2, "class_weights": True}
    feats = features.build_features(
        g.nodes, pd.DataFrame(columns=["ndb", "fat", "saturated_fat", "sugars", "salt"]), cfg,
        encode=lambda t: np.random.default_rng(0).normal(size=(len(t), 384)).astype("float32"))
    held = folds.link_holdout(g.edges, 0.5, seed=42)
    m1 = to_pyg.build(g, feats, SPLIT, None, cfg, hide_edges=held)
    for model in ("rgcn", "distmult"):
        res = train.run(cfg, m1, model=model, seed=0, out_dir=None, hide_edges=held)
        r = folds.held_out_ranks(res["net"], m1, g.edges, held)
        assert r["n"] == 3 and 0 < r["mrr"] <= 1 and 0 <= r["hits@10"] <= 1
        # 6 ingredients, each dish's other true ingredients filtered: every rank is <= 6
        assert r["hits@10"] == 1.0
