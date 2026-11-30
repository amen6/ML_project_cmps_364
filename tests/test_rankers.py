"""Tests for foodkg.m2.rankers (Member 3, S10): every ranker returns the same paths, only
reordered. No model download: EncoderRanker gets a fake bag-of-words encoder. BM25 tests
skip where rank_bm25 is not installed (CI installs only the dev extra)."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from foodkg.config import path
from foodkg.graph.paths import candidate_paths
from foodkg.m2.rankers import EncoderRanker
from foodkg.qa.normalize import normalize
from m3_toy import toy_graph


class FakeEncoder:
    """Hashed bag of words, unit length: cosine = word overlap. Counts its calls."""

    dim = 256

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            for w in normalize(t).split():
                if w in ("query", "passage"):
                    continue
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            out[i] = out[i] / n if n else out[i]
        return out


@pytest.fixture(scope="module")
def aliases():
    return pd.read_csv(path("aliases"))


@pytest.fixture(scope="module")
def hummus_paths():
    return candidate_paths(toy_graph(), {"dish": "dish:arab:hummus"})


def _rankers(aliases):
    from foodkg.m2.rankers import BM25Ranker

    rankers = [EncoderRanker(encoder=FakeEncoder())]
    try:
        rankers.append(BM25Ranker(aliases))
    except ImportError:  # rank_bm25 not installed (CI)
        pass
    return rankers


QUESTIONS = [
    "Does hummus contain sesame?",
    "هل الحمص فيه سمسم؟",
    "Is hummus high in fat?",
    "what is the weather",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_all_rankers_return_the_same_paths_only_reordered(aliases, hummus_paths, question):
    for ranker in _rankers(aliases):
        ranked = ranker.rank(question, hummus_paths)
        assert sorted(p["path_id"] for p, _ in ranked) == sorted(
            p["path_id"] for p in hummus_paths
        ), ranker.name
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True), ranker.name
        assert all(isinstance(s, float) for s in scores)
        # the path dicts themselves, unchanged
        ids = {id(p) for p in hummus_paths}
        assert all(id(p) in ids for p, _ in ranked)


def test_empty_candidates(aliases):
    for ranker in _rankers(aliases):
        assert ranker.rank("Does hummus contain sesame?", []) == []


# ---------------------------------------------------------------- BM25


@pytest.fixture(scope="module")
def bm25(aliases):
    pytest.importorskip("rank_bm25")
    from foodkg.m2.rankers import BM25Ranker

    return BM25Ranker(aliases)


def test_bm25_puts_the_matching_path_first(bm25, hummus_paths):
    top = bm25.rank("Does hummus contain sesame?", hummus_paths)[0][0]
    assert top["text"] == "Hummus contains tahini. Tahini is in the sesame group."


def test_bm25_alias_expansion_lets_arabic_meet_english_paths(bm25, hummus_paths):
    q = "هل الحمص فيه سمسم؟"
    tokens = bm25.query_tokens(q)
    assert "sesame" in tokens and "hummus" in tokens  # names added from aliases.csv
    top = bm25.rank(q, hummus_paths)[0][0]
    assert "sesame group" in top["text"]


def test_bm25_nutrient_name_is_added(bm25):
    assert "fat" in bm25.query_tokens("هل الحمص فيه دهون؟")


def test_bm25_ties_keep_input_order(bm25, hummus_paths):
    ranked = bm25.rank("zzz qqq", hummus_paths)  # no word in common: all scores equal
    assert [p for p, _ in ranked] == hummus_paths


# ---------------------------------------------------------------- encoder (fake)


def test_encoder_uses_the_e5_prefixes_and_ranks_by_cosine(hummus_paths):
    enc = FakeEncoder()
    ranker = EncoderRanker(encoder=enc)
    top = ranker.rank("does hummus contain tahini sesame group", hummus_paths)[0][0]
    assert top["text"] == "Hummus contains tahini. Tahini is in the sesame group."
    passages, query = enc.calls
    assert all(t.startswith("passage: ") for t in passages)
    assert query == ["query: does hummus contain tahini sesame group"]


def test_encoder_caches_passages(hummus_paths):
    enc = FakeEncoder()
    ranker = EncoderRanker(encoder=enc)
    ranker.rank("q one", hummus_paths)
    ranker.rank("q two", hummus_paths)
    assert len(enc.calls) == 3  # passages once, then one query per question


def test_encoder_default_model_is_the_config_encoder():
    assert EncoderRanker(encoder=FakeEncoder()).model_name == "intfloat/multilingual-e5-small"
