"""Tests for foodkg.graph.paths (Member 3, S6) on the toy graph.

Until foodkg.graph.io.load_graph lands (Member 1), ``ToyGraph`` reads the toy CSVs with
pandas and offers the part of the Graph interface paths.py uses (edges, name). Swap it for
``load_graph("toy")`` when io.py is merged.
"""

from pathlib import Path

import pandas as pd
import pytest

from foodkg import schema
from foodkg.graph.paths import SHAPES, candidate_paths, gold_paths, path_id, reference

TOY = Path(__file__).parent / "fixtures" / "toy_graph"


class ToyGraph:
    """Stand-in for foodkg.graph.io.Graph (nodes, edges, name)."""

    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
        self.nodes = nodes.set_index("node_id")
        self.edges = edges

    def name(self, node: str, lang: str = "en") -> str:
        row = self.nodes.loc[node]
        return row["name_ar"] if lang == "ar" and row["name_ar"] else row["name"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(TOY / name, dtype=str, keep_default_na=False)


def _edge(head, relation, tail, source, status="verified", split=""):
    return {
        "edge_id": schema.edge_id(head, relation, tail, source),
        "head": head,
        "relation": relation,
        "tail": tail,
        "source": source,
        "source_ref": "test",
        "confidence": "1.0",
        "status": status,
        "evidence": "",
        "split": split,
    }


def _node(node_id, name):
    return {"node_id": node_id, "type": schema.node_type(node_id), "name": name, "name_ar": ""}


@pytest.fixture(scope="module")
def toy():
    return ToyGraph(_read("nodes.csv"), _read("edges.csv"))


@pytest.fixture(scope="module")
def big():
    """The toy graph plus a kibbeh dish (the second README example), a heart-disease rule
    and a removed edge. Invented values, test only."""
    nodes = pd.concat(
        [
            _read("nodes.csv"),
            pd.DataFrame(
                [
                    _node("dish:arab:kibbeh", "kibbeh"),
                    _node("level:saturated_fat:high", "saturated fat high"),
                    _node("cond:heart_disease", "heart disease"),
                    _node("ing:900007", "lamb"),
                ]
            ),
        ]
    )
    extra = [
        _edge("dish:arab:kibbeh", "has_level", "level:saturated_fat:high", "aub"),
        _edge("dish:arab:kibbeh", "has_level", "level:sugars:high", "calc"),
        _edge("dish:arab:kibbeh", "contains", "ing:900001", "llm", "extracted"),
        _edge("dish:arab:kibbeh", "contains", "ing:900007", "llm", "removed"),
        _edge("level:saturated_fat:high", "limit_for", "cond:heart_disease", "manual"),
        _edge("level:sugars:high", "avoid_for", "cond:heart_disease", "manual"),
        _edge("dish:arab:hummus", "may_contain", "ing:900001", "m1", "predicted"),
    ]
    edges = pd.concat([_read("edges.csv"), pd.DataFrame(extra)], ignore_index=True)
    return ToyGraph(nodes, edges)


def _texts(paths):
    return [p["text"] for p in paths]


# ---------------------------------------------------------------- path objects


def test_path_object_matches_the_contract(toy):
    paths = candidate_paths(toy, {"dish": "dish:arab:hummus"})
    assert paths
    edge_ids = set(toy.edges["edge_id"])
    for p in paths:
        assert set(p) == {"path_id", "edge_ids", "text", "predicted"}
        assert p["path_id"] == path_id(p["edge_ids"])
        assert p["path_id"].startswith("p_") and len(p["path_id"]) == 14
        assert set(p["edge_ids"]) <= edge_ids
        assert 1 <= len(p["edge_ids"]) <= 3


def test_readme_example_allergen_path(toy):
    texts = _texts(candidate_paths(toy, {"dish": "dish:arab:hummus"}))
    assert "Hummus contains tahini. Tahini is in the sesame group." in texts


def test_readme_example_rule_path(big):
    texts = _texts(candidate_paths(big, {"dish": "dish:arab:kibbeh"}))
    example = "Kibbeh has saturated fat: high. Saturated fat: high is a limit for heart disease."
    assert example in texts
    assert "Kibbeh has sugars: high. Sugars: high should be avoided with heart disease." in texts


def test_paths_start_at_the_dish_and_follow_the_shapes(big):
    rel = big.edges.set_index("edge_id")
    for dish in ["dish:arab:kibbeh", "dish:arab:tabbouleh", "dish:arab:hummus"]:
        for p in candidate_paths(big, {"dish": dish}):
            rows = [rel.loc[e] for e in p["edge_ids"]]
            assert rows[0]["head"] == dish
            for a, b in zip(rows, rows[1:], strict=False):
                assert a["tail"] == b["head"]
            shape = tuple(
                "rule" if r["relation"] in ("limit_for", "avoid_for") else r["relation"]
                for r in rows
            )
            assert shape in SHAPES


def test_three_hop_path(toy):
    # tabbouleh contains olive oil, olive oil has fat: high (no rule on fat:high in the toy)
    texts = _texts(candidate_paths(toy, {"dish": "dish:arab:tabbouleh"}))
    assert "Tabbouleh contains olive oil. Olive oil has fat: high." in texts


def test_predicted_paths_are_marked(big):
    paths = candidate_paths(big, {"dish": "dish:arab:hummus"})
    pred = [p for p in paths if p["predicted"]]
    assert _texts(pred) == [
        "Hummus may contain bulgur (predicted). Bulgur is in the gluten group."
    ]
    assert all("(predicted)" not in p["text"] for p in paths if not p["predicted"])


def test_may_contain_alone_is_not_a_path(toy):
    # hummus may_contain lemon, and lemon is in no allergen group: no path
    assert not any("lemon" in t for t in _texts(candidate_paths(toy, {"dish": "dish:arab:hummus"})))


def test_gold_allergen_may_contain(big):
    q = _q("allergen", "dish:arab:hummus", allergen="allergen:gluten")
    v, gold = reference(big, q)
    assert v == "may contain"
    assert [p["predicted"] for p in gold] == [True]


def test_removed_edges_are_never_used(big):
    removed = set(big.edges.loc[big.edges["status"] == "removed", "edge_id"])
    for p in candidate_paths(big, {"dish": "dish:arab:kibbeh"}):
        assert not removed & set(p["edge_ids"])


def test_no_dish_no_paths(toy):
    assert candidate_paths(toy, {"dish": None, "condition": "cond:diabetes"}) == []


def test_max_hops(big):
    one = candidate_paths(big, {"dish": "dish:arab:kibbeh"}, max_hops=1)
    assert one and all(len(p["edge_ids"]) == 1 for p in one)
    assert len(candidate_paths(big, {"dish": "dish:arab:kibbeh"}, max_hops=3)) > len(one)


def test_cap_and_order(big):
    entities = {"dish": "dish:arab:kibbeh", "condition": "cond:heart_disease"}
    full = candidate_paths(big, entities)
    capped = candidate_paths(big, entities, cap=3)
    assert len(capped) == 3 and capped == full[:3]
    # paths that end at the linked condition come first
    rel = big.edges.set_index("edge_id")
    ends = [rel.loc[p["edge_ids"][-1], "tail"] == "cond:heart_disease" for p in full]
    assert ends == sorted(ends, reverse=True) and ends[0]


def test_deterministic(big):
    e = {"dish": "dish:arab:kibbeh", "nutrient": "sugars"}
    assert candidate_paths(big, e) == candidate_paths(big, e)


# ---------------------------------------------------------------- gold paths


def _q(qtype, dish, nutrient=None, condition=None, allergen=None):
    return {
        "type": qtype,
        "dish": dish,
        "nutrient": nutrient,
        "condition": condition,
        "allergen": allergen,
    }


def test_gold_level(toy):
    gold = gold_paths(toy, _q("level", "dish:arab:tabbouleh", nutrient="fat"))
    assert _texts(gold) == ["Tabbouleh has fat: medium."]
    v, _ = reference(toy, _q("level", "dish:arab:tabbouleh", nutrient="fat"))
    assert v == "medium"


def test_gold_level_missing(toy):
    q = _q("level", "dish:arab:tabbouleh", nutrient="salt")
    assert reference(toy, q) == ("I don't know", [])


def test_gold_suitability_rules_that_fire(big):
    q = _q("suitability", "dish:arab:kibbeh", condition="cond:heart_disease")
    v, gold = reference(big, q)
    assert v == "avoid"  # worst rule wins
    assert sorted(_texts(gold)) == [
        "Kibbeh has saturated fat: high. Saturated fat: high is a limit for heart disease.",
        "Kibbeh has sugars: high. Sugars: high should be avoided with heart disease.",
    ]


def test_gold_suitability_fine(toy):
    # tabbouleh has sugars: low; the only diabetes rule is sugars: high -> fine
    q = _q("suitability", "dish:arab:tabbouleh", condition="cond:diabetes")
    v, gold = reference(toy, q)
    assert v == "fine"
    assert _texts(gold) == ["Tabbouleh has sugars: low."]


def test_gold_suitability_unknown(toy):
    # hummus has no sugars level: never "fine" for diabetes, and no gold path
    q = _q("suitability", "dish:arab:hummus", condition="cond:diabetes")
    assert reference(toy, q) == ("I don't know", [])


def test_gold_allergen_contains(toy):
    q = _q("allergen", "dish:arab:tabbouleh", allergen="allergen:gluten")
    v, gold = reference(toy, q)
    assert v == "contains"
    assert _texts(gold) == ["Tabbouleh contains bulgur. Bulgur is in the gluten group."]
    assert not any(p["predicted"] for p in gold)


def test_gold_allergen_does_not_contain(toy):
    q = _q("allergen", "dish:arab:tabbouleh", allergen="allergen:sesame")
    assert reference(toy, q) == ("does not contain", [])


def test_gold_two_constraint_is_the_union(big):
    q = _q(
        "two_constraint",
        "dish:arab:kibbeh",
        condition="cond:heart_disease",
        allergen="allergen:gluten",
    )
    v, gold = reference(big, q)
    assert v == "avoid | contains"
    suit = gold_paths(big, {**q, "type": "suitability"})
    alg = gold_paths(big, {**q, "type": "allergen"})
    assert gold == suit + alg


def test_gold_paths_are_candidates(big):
    """Every gold path is also among the candidates (same id and text)."""
    cases = [
        _q("level", "dish:arab:kibbeh", nutrient="sugars"),
        _q("suitability", "dish:arab:kibbeh", condition="cond:heart_disease"),
        _q("allergen", "dish:arab:kibbeh", allergen="allergen:gluten"),
        _q("suitability", "dish:arab:tabbouleh", condition="cond:diabetes"),
    ]
    for q in cases:
        cands = candidate_paths(big, q)
        for g in gold_paths(big, q):
            assert g in cands
