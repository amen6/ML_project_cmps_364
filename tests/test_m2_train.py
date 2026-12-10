"""M2 stage 1 (S12): Recall@5, training examples, the stage-1 ranker.

A small fixture graph and fake encoders: no GPU, no Drive, no sentence-transformers.
The fine-tuning itself (train.train_stage1) runs on Colab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foodkg.graph.io import Graph
from foodkg.graph.paths import reference
from foodkg.m2 import rankers, train
from foodkg.m2.metrics import evaluate, recall_at_k

DISH = "dish:arab:bbb_train"
PLAIN = "dish:arab:ccc_train"


def _edge(eid, h, r, t):
    return {"edge_id": eid, "head": h, "relation": r, "tail": t, "status": "extracted"}


@pytest.fixture
def graph() -> Graph:
    nodes = pd.DataFrame(
        [
            (DISH, "dish", "Bbb dip", "متبل ببب"),
            (PLAIN, "dish", "Ccc soup", "شوربة ججج"),
            ("ing:1", "ing", "tahini", "طحينة"),
            ("ing:2", "ing", "garlic", "ثوم"),
            ("ing:3", "ing", "lemon", "حامض"),
            ("allergen:sesame", "allergen", "sesame", "سمسم"),
            ("level:fat:high", "level", "fat: high", ""),
            ("level:salt:low", "level", "salt: low", ""),
        ],
        columns=["node_id", "type", "name", "name_ar"],
    ).set_index("node_id")
    edges = pd.DataFrame([
        _edge("e_c1", DISH, "contains", "ing:1"),
        _edge("e_c2", DISH, "contains", "ing:2"),
        _edge("e_c3", DISH, "contains", "ing:3"),
        _edge("e_l1", DISH, "has_level", "level:fat:high"),
        _edge("e_l2", DISH, "has_level", "level:salt:low"),
        _edge("e_g1", "ing:1", "in_group", "allergen:sesame"),
        _edge("e_p1", PLAIN, "has_level", "level:fat:high"),
    ])
    return Graph(nodes=nodes, edges=edges)


@pytest.fixture
def aliases() -> pd.DataFrame:
    return pd.DataFrame(
        [(DISH, "Bbb dip", "en"), (DISH, "متبل ببب", "ar"), (PLAIN, "Ccc soup", "en"),
         ("allergen:sesame", "sesame", "en"), ("allergen:sesame", "السمسم", "ar")],
        columns=["node_id", "alias", "lang"],
    )


def _q(graph, qid, question, qtype, dish=DISH, **ents):
    q = {"qid": qid, "question": question, "lang": "en", "type": qtype, "dish": dish,
         "nutrient": None, "condition": None, "allergen": None, **ents}
    v, gold = reference(graph, q)
    return {**q, "verdict": v, "gold_paths": [g["edge_ids"] for g in gold],
            "candidate_paths": None}


@pytest.fixture
def questions(graph) -> list[dict]:
    return [
        _q(graph, "g0", "Does Bbb dip contain sesame?", "allergen", allergen="allergen:sesame"),
        _q(graph, "g1", "How much fat is in Bbb dip?", "level", nutrient="fat"),
        _q(graph, "g2", "Is there sugar in Bbb dip?", "level", nutrient="sugars"),  # no gold
    ]


class WordRanker:
    """Stand-in ranker: more words shared with the question = higher."""

    name = "words"

    def rank(self, question, paths):
        words = set(question.lower().replace("?", "").split())
        scores = [len(words & set(p["text"].lower().replace(".", "").split())) for p in paths]
        return rankers._ordered(paths, scores)


class ReverseRanker:
    """Stand-in ranker: the input order, reversed."""

    def rank(self, question, paths):
        return rankers._ordered(paths, list(range(len(paths))))


# ------------------------------------------------------------------ recall_at_k


def test_recall_is_a_hit_only_when_every_gold_path_is_in_the_top_k():
    ranked = [[["a"], ["b"], ["c"]], [["a"], ["b"], ["c"]], [["x"]]]
    gold = [[["a"], ["c"]], [["a"], ["z"]], []]
    r = recall_at_k(ranked, gold, k=5)
    assert r == {"recall": 0.5, "hits": 1, "n": 2, "n_no_gold": 1}
    assert recall_at_k(ranked, gold, k=2)["hits"] == 0  # "c" is third


def test_recall_with_multi_edge_paths_and_no_questions():
    assert recall_at_k([[["e1", "e2"]]], [[["e1", "e2"]]])["recall"] == 1.0
    assert recall_at_k([[["e2", "e1"]]], [[["e1", "e2"]]])["recall"] == 0.0  # order matters
    assert recall_at_k([], [])["recall"] is None
    with pytest.raises(ValueError):
        recall_at_k([[]], [])


def test_evaluate_runs_the_systems_retrieval_and_splits_by_type(graph, aliases, questions):
    out = evaluate(questions, graph, WordRanker(), aliases=aliases)
    assert set(out) == {"all", "allergen", "level"}
    assert out["all"]["n"] == 2 and out["all"]["n_no_gold"] == 1
    assert out["allergen"]["recall"] == 1.0   # "tahini ... sesame group" shares "sesame"
    bad = evaluate(questions, graph, ReverseRanker(), aliases=aliases)
    assert bad["all"]["hits"] <= out["all"]["hits"]


# ------------------------------------------------------------------ stage 1 examples


def test_examples_one_per_gold_path_with_prefixes_and_hard_negatives(graph, questions):
    examples, counts = train.stage1_examples(questions, graph, WordRanker(), n_neg=3)
    assert counts == {"questions": 3, "no_gold": 1, "no_negative": 0, "examples": 2}
    query, pos, *negs = examples[0]
    assert query == "query: Does Bbb dip contain sesame?"
    assert pos == "passage: Bbb dip contains tahini. Tahini is in the sesame group."
    assert len(negs) == 3 and all(n.startswith("passage: ") for n in negs)
    assert pos not in negs
    assert examples[1][1] == "passage: Bbb dip has fat: high."


def test_hard_negatives_are_the_rankers_top_non_gold_paths(graph, questions):
    from foodkg.graph.paths import candidate_paths

    q = questions[0]
    examples, _ = train.stage1_examples([q], graph, ReverseRanker(), n_neg=2)
    gold = {tuple(g) for g in q["gold_paths"]}
    others = [c for c in candidate_paths(graph, {"dish": DISH, "allergen": q["allergen"]})
              if tuple(c["edge_ids"]) not in gold]
    top2 = [p["text"] for p, _ in ReverseRanker().rank(q["question"], others)[:2]]
    assert list(examples[0][2:]) == ["passage: " + t for t in top2]


def test_few_candidates_repeat_the_last_negative_and_none_is_skipped(graph):
    q = _q(graph, "g9", "How much fat is in Ccc soup?", "level", dish=PLAIN, nutrient="fat")
    _, counts = train.stage1_examples([q], graph, WordRanker(), n_neg=3)
    assert counts["no_negative"] == 1  # Ccc soup has only its gold path
    examples, _ = train.stage1_examples(
        [_q(graph, "g1", "How much fat is in Bbb dip?", "level", nutrient="fat")],
        graph, ReverseRanker(), n_neg=8)
    assert len(examples[0]) == 10 and examples[0][-1] == examples[0][-2]


def test_examples_fail_if_the_graph_changed(graph, questions):
    stale = [{**questions[0], "gold_paths": [["e_old"]]}]
    with pytest.raises(ValueError, match="Run 08 again"):
        train.stage1_examples(stale, graph, WordRanker(), n_neg=3)


# ------------------------------------------------------------------ stage-1 ranker


class FakeEncoder:
    """Unit vectors from letter counts: same words -> close vectors."""

    def encode(self, texts, **_):
        out = []
        for t in texts:
            v = np.zeros(26)
            for ch in t.lower():
                if "a" <= ch <= "z":
                    v[ord(ch) - 97] += 1
            out.append(v / (np.linalg.norm(v) or 1.0))
        return np.array(out)


def test_stage1_ranker_reads_the_seed_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--stage 1 --seed 2"):
        rankers.M2Stage1Ranker(2)
    folder = tmp_path / "artifacts" / "m2" / "seed2" / "encoder"
    folder.mkdir(parents=True)
    r = rankers.M2Stage1Ranker(2, encoder=FakeEncoder())
    assert r.name == "stage1" and r.model_name == str(folder)


def test_stage1_ranker_reorders_only(monkeypatch, tmp_path, graph):
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    r = rankers.M2Stage1Ranker(0, encoder=FakeEncoder())
    from foodkg.graph.paths import candidate_paths

    paths = candidate_paths(graph, {"dish": DISH})
    ranked = r.rank("Does Bbb dip contain sesame?", paths)
    assert sorted(p["path_id"] for p, _ in ranked) == sorted(p["path_id"] for p in paths)
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
