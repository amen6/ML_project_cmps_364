"""foodkg.m1.repair on the toy graph with fake scorers (no torch needed)."""

import numpy as np
import pandas as pd
import pytest

from foodkg import schema
from foodkg.m1 import repair
from m1_toy import toy_graph

SPLIT = {"train": ["tabbouleh"], "test": ["hummus"]}


def test_best_threshold_maximises_f1_on_corruptions():
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.3]
    wrong = [0, 0, 0, 1, 1, 1]
    tau, f1 = repair.best_threshold(scores, wrong)
    assert f1 == 1.0 and 0.3 < tau < 0.7
    with pytest.raises(ValueError):
        repair.best_threshold([0.5, 0.6], [0, 0])


def test_repair_removes_never_deletes_and_replaces():
    g = toy_graph()
    ts = pd.DataFrame({"edge_id": ["e_0992c9e25c62", "e_a1145380b82a"], "fold": [0, 1],
                       "score": [0.1, 0.9]})  # tabbouleh-bulgur low, tabbouleh-parsley high
    cands = {("dish:arab:tabbouleh", "ing:900001"): ["ing:900002", "ing:900004"]}
    calls = []

    def fold_score(fold, dish, ings):
        calls.append((fold, dish, tuple(ings)))
        return np.array([0.95] * len(ings))

    out, removed, repl = repair.repair(g.edges, ts, 0.5, cands, fold_score, set(g.nodes.index))
    assert len(out) == len(g.edges)  # no row deleted
    assert out.set_index("edge_id").loc["e_0992c9e25c62", "status"] == "removed"
    assert list(removed["edge_id"]) == ["e_0992c9e25c62"]
    # parsley (900002) is already in tabbouleh, so only chickpeas (900004) is a candidate
    assert calls == [(0, "dish:arab:tabbouleh", ("ing:900004",))]
    row = repl.iloc[0]
    assert (row["tail"], row["source"], row["status"]) == ("ing:900004", "m1", "predicted")
    assert row["evidence"] == "1/2 cup fine bulgur" and row["split"] == "train"
    assert schema.validate_edge(row.to_dict()) == []


def test_replacement_below_tau_is_not_added():
    g = toy_graph()
    ts = pd.DataFrame({"edge_id": ["e_0992c9e25c62"], "fold": [0], "score": [0.1]})
    cands = {("dish:arab:tabbouleh", "ing:900001"): ["ing:900004"]}
    _, removed, repl = repair.repair(g.edges, ts, 0.5, cands, lambda f, d, i: np.array([0.4]),
                                     set(g.nodes.index))
    assert len(removed) == 1 and repl.empty


def test_may_contain_top_k_and_min_prob():
    g = toy_graph()
    # allergen-bearing ingredients: 900001 (gluten), 900005 (sesame)
    def score(dish, ings):
        return np.array([0.95 if i == "ing:900005" else 0.99 for i in ings])
    mc = repair.may_contain(g.edges, ["dish:arab:tabbouleh", "dish:arab:hummus"], SPLIT, score,
                            top_k=1, min_prob=0.9)
    pairs = set(zip(mc["head"], mc["tail"], strict=True))
    # tabbouleh contains 900001 already -> only sesame; hummus contains 900005 -> only gluten
    assert pairs == {("dish:arab:tabbouleh", "ing:900005"), ("dish:arab:hummus", "ing:900001")}
    assert set(mc["relation"]) == {"may_contain"} and set(mc["status"]) == {"predicted"}
    assert dict(zip(mc["head"], mc["split"], strict=True))["dish:arab:hummus"] == "test"
    assert all(schema.validate_edge(r) == [] for r in mc.to_dict("records"))
    assert repair.may_contain(g.edges, ["dish:arab:tabbouleh"], SPLIT, score, 1, 0.999).empty


def test_link_candidates_follow_rule_17():
    links = pd.DataFrame({
        "recipe_id": ["book:7", "lu:hummus", "book:3"],
        "dish_slug": ["tabbouleh", "hummus", "hummus"],
        "ndb": ["900001", "900004", "900004"],
        "candidates": ["[900001, 900002, 900009]", "[900004, 900006]", "[900003]"],
    })
    c = repair.link_candidates(links, SPLIT)
    assert c[("dish:arab:tabbouleh", "ing:900001")] == ["ing:900002", "ing:900009"]
    assert c[("dish:arab:hummus", "ing:900004")] == ["ing:900006"]  # book:3 ignored (test dish)


def test_set_yaml_value_keeps_comment(tmp_path):
    f = tmp_path / "m1.yaml"
    f.write_text("a: 1\nrepair_threshold: null     # [plan] chosen by F1\nb: 2\n")
    repair.set_yaml_value(f, "repair_threshold", "0.420000")
    assert f.read_text() == "a: 1\nrepair_threshold: 0.420000     # [plan] chosen by F1\nb: 2\n"


def test_may_contain_never_re_adds_a_removed_triple():
    g = toy_graph()
    e = g.edges.copy()
    e.loc[e["edge_id"] == "e_0992c9e25c62", "status"] = "removed"  # tabbouleh-bulgur removed
    mc = repair.may_contain(e, ["dish:arab:tabbouleh"], SPLIT,
                            lambda d, ings: np.ones(len(ings)), top_k=5, min_prob=0.0)
    assert set(mc["tail"]) == {"ing:900005"}  # sesame only, never bulgur again


def test_real_error_counts():
    g = toy_graph()
    removed = g.edges[g.edges["edge_id"].isin(["e_0992c9e25c62", "e_a1145380b82a"])]
    replaced = pd.DataFrame([repair.new_edge("dish:arab:tabbouleh", "contains", "ing:900004",
                                             0.9, "1/2 cup fine bulgur", "train",
                                             "m1 seed0 fold0 replaces e_0992c9e25c62")])
    labeled = pd.DataFrame({"edge_id": ["e_0992c9e25c62", "e_a1145380b82a", "e_48006d6d8792"],
                            "label": ["wrong", "correct", "wrong"]})
    c = repair.real_error_counts(labeled, removed, replaced)
    assert (c["n_wrong"], c["n_correct"], c["caught"], c["false_alarms"]) == (2, 1, 1, 1)
    assert c["fixed"] is None
    assert c["removed_wrong"][0]["replacement"] == "ing:900004"


def test_replacement_never_re_adds_a_removed_ingredient():
    g = toy_graph()
    # both tabbouleh triples low: bulgur (900001) and parsley (900002) are removed
    ts = pd.DataFrame({"edge_id": ["e_0992c9e25c62", "e_a1145380b82a"], "fold": [0, 1],
                       "score": [0.1, 0.1]})
    cands = {("dish:arab:tabbouleh", "ing:900001"): ["ing:900002", "ing:900004"]}
    _, removed, repl = repair.repair(g.edges, ts, 0.5, cands,
                                     lambda f, d, i: np.array([0.99] * len(i)),
                                     set(g.nodes.index))
    assert len(removed) == 2
    assert list(repl["tail"]) == ["ing:900004"]  # never parsley, which M1 just removed
