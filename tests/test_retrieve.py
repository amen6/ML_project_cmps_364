"""Tests for foodkg.qa.retrieve (Member 3, S11) on the toy graph (load_graph("toy")).

No model and no GPU: the rankers here are tiny stand-ins with the same ``rank`` interface.
The toy dish ids differ from aliases.csv for hummus (dish:arab:hummus vs hummus_bi_tahini),
so most tests link with an alias table built from the toy node names.
"""

import pandas as pd
import pytest

from foodkg.graph.io import load_graph
from foodkg.graph.paths import candidate_paths
from foodkg.qa.link import link
from foodkg.qa.normalize import normalize
from foodkg.qa.retrieve import default_aliases, retrieve


class WordOverlapRanker:
    """Score = number of question words in the path text. Counts its calls."""

    name = "overlap"

    def __init__(self):
        self.calls = 0

    def rank(self, question, paths):
        self.calls += 1
        q = set(normalize(question).split())
        scores = [len(q & set(normalize(p["text"]).split())) for p in paths]
        order = sorted(range(len(paths)), key=lambda i: (-scores[i], i))
        return [(paths[i], float(scores[i])) for i in order]


class ReverseRanker:
    """Puts the last candidate first: shows retrieve keeps the ranker's order."""

    name = "reverse"

    def rank(self, question, paths):
        n = len(paths)
        return [(p, float(n - i)) for i, p in reversed(list(enumerate(paths)))]


@pytest.fixture(scope="module")
def graph():
    return load_graph("toy")


@pytest.fixture(scope="module")
def toy_aliases(graph):
    rows = []
    for node_id, row in graph.nodes.iterrows():
        if row["type"] in ("dish", "cond", "allergen"):
            rows.append({"node_id": node_id, "alias": row["name"], "lang": "en"})
            if row["name_ar"]:
                rows.append({"node_id": node_id, "alias": row["name_ar"], "lang": "ar"})
    return pd.DataFrame(rows)


SESAME = "Hummus contains tahini. Tahini is in the sesame group."


def test_output_shape(graph, toy_aliases):
    r = retrieve("Does hummus contain sesame?", graph, WordOverlapRanker(), aliases=toy_aliases)
    assert set(r) == {"entities", "n_candidates", "paths"}
    assert r["entities"]["dish"] == "dish:arab:hummus"
    assert r["entities"]["allergen"] == "allergen:sesame"
    assert r["n_candidates"] == len(candidate_paths(graph, r["entities"]))
    assert 1 <= len(r["paths"]) <= 5
    for p in r["paths"]:
        assert set(p) == {"path_id", "edge_ids", "text", "predicted", "score"}
        assert isinstance(p["score"], float)
    scores = [p["score"] for p in r["paths"]]
    assert scores == sorted(scores, reverse=True)


def test_entities_are_link_output(graph, toy_aliases):
    q = "هل الحمص فيه سمسم؟"
    r = retrieve(q, graph, WordOverlapRanker(), aliases=toy_aliases)
    assert r["entities"] == link(q, toy_aliases)
    assert r["entities"]["dish"] == "dish:arab:hummus"


def test_best_path_first(graph, toy_aliases):
    r = retrieve(
        "Does hummus contain tahini from the sesame group?",
        graph,
        WordOverlapRanker(),
        aliases=toy_aliases,
    )
    assert r["paths"][0]["text"] == SESAME


def test_top_k_follows_the_ranker_order(graph, toy_aliases):
    q = "Is tabbouleh high in fat?"
    cands = candidate_paths(graph, link(q, toy_aliases))
    assert len(cands) > 2
    r = retrieve(q, graph, ReverseRanker(), k=2, aliases=toy_aliases)
    assert [p["path_id"] for p in r["paths"]] == [cands[-1]["path_id"], cands[-2]["path_id"]]
    assert r["n_candidates"] == len(cands)


def test_k_larger_than_candidates_returns_all(graph, toy_aliases):
    q = "Is tabbouleh high in fat?"
    r = retrieve(q, graph, WordOverlapRanker(), k=1000, aliases=toy_aliases)
    assert len(r["paths"]) == r["n_candidates"]


def test_default_k_is_five(graph, toy_aliases):
    r = retrieve("Is tabbouleh high in fat?", graph, WordOverlapRanker(), aliases=toy_aliases)
    assert r["n_candidates"] > 5 and len(r["paths"]) == 5


def test_no_dish_no_paths_and_no_ranking(graph, toy_aliases):
    ranker = WordOverlapRanker()
    r = retrieve("Is it OK for diabetes?", graph, ranker, aliases=toy_aliases)
    assert r["entities"]["dish"] is None
    assert r["entities"]["condition"] == "cond:diabetes"
    assert r["n_candidates"] == 0 and r["paths"] == []
    assert ranker.calls == 0


def test_dish_not_in_graph_gives_no_paths(graph):
    aliases = pd.DataFrame([{"node_id": "dish:arab:kibbeh", "alias": "kibbeh", "lang": "en"}])
    r = retrieve("Is kibbeh salty?", graph, WordOverlapRanker(), aliases=aliases)
    assert r["entities"]["dish"] == "dish:arab:kibbeh"
    assert r["n_candidates"] == 0 and r["paths"] == []


def test_candidates_are_not_changed(graph, toy_aliases):
    class Spy(WordOverlapRanker):
        def rank(self, question, paths):
            self.seen = paths
            return super().rank(question, paths)

    spy = Spy()
    retrieve("Does hummus contain sesame?", graph, spy, aliases=toy_aliases)
    assert spy.seen and all("score" not in p for p in spy.seen)


def test_k_must_be_positive(graph, toy_aliases):
    with pytest.raises(ValueError):
        retrieve("Is tabbouleh high in fat?", graph, WordOverlapRanker(), k=0, aliases=toy_aliases)


def test_default_aliases_file(graph):
    """aliases.csv (no aliases argument) links the toy tabbouleh, in English and Arabic."""
    assert default_aliases() is default_aliases()  # read once
    for q in ["Is tabbouleh high in fat?", "هل التبولة فيها دهون كثيرة؟"]:
        r = retrieve(q, graph, WordOverlapRanker())
        assert r["entities"]["dish"] == "dish:arab:tabbouleh", q
        assert r["paths"], q


def test_with_the_bm25_ranker(graph, toy_aliases):
    pytest.importorskip("rank_bm25")
    from foodkg.m2.rankers import BM25Ranker

    r = retrieve("هل الحمص فيه سمسم؟", graph, BM25Ranker(toy_aliases), aliases=toy_aliases)
    assert r["paths"][0]["text"] == SESAME
