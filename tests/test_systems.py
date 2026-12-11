"""The systems on the toy graph with a fake LLM (no model, no GPU, no test question)."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from foodkg import llm, schema
from foodkg.config import REPO_ROOT, path
from foodkg.eval import gold
from foodkg.graph.io import load_graph
from foodkg.systems import graph_rag, llm_only, runs, text_rag
from foodkg.text_rag import index

TABBOULEH, HUMMUS = "dish:arab:tabbouleh", "dish:arab:hummus"
ALIASES = pd.DataFrame(
    [(TABBOULEH, "tabbouleh", "en"), (HUMMUS, "hummus", "en"),
     ("allergen:sesame", "sesame", "en"), ("cond:diabetes", "diabetes", "en")],
    columns=["node_id", "alias", "lang"],
)


def q(qid, text, qtype, dish=None, **fields):
    return {"qid": qid, "question": text, "lang": "en", "type": qtype, "dish": dish,
            "nutrient": None, "condition": None, "allergen": None, "gold_edge_ids": [],
            "missing": False, **fields}


QUESTIONS = [
    q("d01", "Is tabbouleh high in fat?", "level", TABBOULEH, nutrient="fat",
      reference_verdict="medium"),
    q("d02", "Does hummus contain sesame?", "allergen", HUMMUS, allergen="allergen:sesame",
      reference_verdict="contains"),
    q("d03", "Does mystery stew contain sesame?", "allergen", reference_verdict="I don't know"),
]


class InOrder:
    """Keeps the candidate order."""

    def rank(self, question, paths):
        return [(p, -float(i)) for i, p in enumerate(paths)]


@pytest.fixture
def prompts():
    """Fake LLM: remembers the prompts, always gives the same parseable answer."""
    seen = []

    def fake(prompt):
        seen.append(prompt)
        return json.dumps({"verdict": "Medium", "reason": "Because [1].", "cited": [1, 9]})

    llm.set_fake(fake)
    yield seen
    llm.set_fake(None)


def test_llm_only_gets_no_facts(prompts):
    lines = llm_only.run(QUESTIONS[:1], system="llm_only_dev")
    assert "Answer from what you know" in prompts[0] and "[1]" not in prompts[0]
    assert lines[0] == {
        "qid": "d01", "system": "llm_only_dev", "seed": 0, "verdict": "medium",
        "reason": "Because [1].", "cited": [], "facts": [], "raw_output": lines[0]["raw_output"],
        "parse_ok": True,
    }


def test_graph_rag_gives_the_top_k_paths_and_never_the_annotations(prompts):
    lines = graph_rag.run(QUESTIONS, "toy", InOrder(), k=3, system="ours", seed=1,
                          aliases=ALIASES)
    assert [x["qid"] for x in lines] == ["d01", "d02", "d03"]
    assert [len(x["facts"]) for x in lines] == [3, 3, 0]          # d03: no dish linked
    first = lines[1]["facts"][0]
    assert first["n"] == 1 and "sesame group" in first["text"] and len(first["edge_ids"]) == 2
    assert lines[0]["cited"] == [1] and lines[0]["seed"] == 1
    assert "(no facts)" in prompts[2]
    assert not any("reference" in p for p in prompts)


def test_predicted_levels_leave_no_measured_level_of_a_test_dish():
    pred = pd.DataFrame([
        {"dish": HUMMUS, "nutrient": n, "predicted_level": "high", "p_low": 0.1,
         "p_medium": 0.2, "p_high": 0.7, "model": model}
        for n in ("fat", "saturated_fat", "sugars", "salt") for model in ("main_seed0", "cv_fold1")
    ])
    g = graph_rag.with_predicted_levels(load_graph("toy"), pred, ["hummus"])
    levels = g.out(HUMMUS, "has_level")
    assert len(levels) == 4
    assert set(levels["source"]) == {"m1"} and set(levels["status"]) == {"predicted"}
    assert set(levels["confidence"]) == {0.7}
    assert not any(e for row in levels.to_dict("records") for e in schema.validate_edge(row))
    before = load_graph("toy").out(TABBOULEH, "has_level")
    assert list(g.out(TABBOULEH, "has_level")["edge_id"]) == list(before["edge_id"])
    with pytest.raises(ValueError, match="no main_seed0 row"):
        graph_rag.with_predicted_levels(load_graph("toy"), pred[:2], ["hummus"])


def test_gold_paths_then_the_oracle(prompts):
    graph = load_graph("toy")
    rows = gold.propose(QUESTIONS[:2], graph)
    assert [r["missing"] for r in rows] == ["no", "no"]
    with pytest.raises(ValueError, match="checked_by is empty"):
        gold.apply(rows, QUESTIONS[:2])
    checked = gold.apply([{**r, "checked_by": "M1"} for r in rows], QUESTIONS[:2])
    assert checked[1]["gold_edge_ids"] == [["e_3a4470798900", "e_46a05f53e590"]]
    lines = graph_rag.run_oracle(checked, "toy")
    assert [f["edge_ids"] for f in lines[1]["facts"]] == checked[1]["gold_edge_ids"]
    lost = {**checked[1], "gold_edge_ids": [["e_000000000000"]]}
    with pytest.raises(ValueError, match="not in this graph"):
        graph_rag.oracle_facts(graph, lost)
    with pytest.raises(SystemExit, match="no question has gold_edge_ids"):
        graph_rag.run_oracle(QUESTIONS, "toy")


def test_gold_marks_a_fact_the_graph_lacks():
    wrong = {**QUESTIONS[0], "reference_verdict": "high"}
    assert gold.propose([wrong], load_graph("toy"))[0]["missing"] == "yes"


class WordEncoder:
    """Unit vectors over a tiny vocabulary: cosine = shared words."""

    VOCAB = ("falafel", "salt", "sesame", "fat")

    def encode(self, texts, **_):
        m = np.array([[float(w in t.lower()) for w in self.VOCAB] for t in texts]) + 1e-6
        return m / np.linalg.norm(m, axis=1, keepdims=True)


PASSAGES = [
    {"passage_id": "p1", "text": "Falafel has 1 g fat."},
    {"passage_id": "p2", "text": "Falafel has 1 g salt."},
    {"passage_id": "p3", "text": "Tahini is sesame."},
]


def test_text_rag_passages_become_facts(prompts):
    idx = index.build(PASSAGES, encoder=WordEncoder())
    assert [p["passage_id"] for p in idx.search("Is falafel high in salt?", 2)] == ["p2", "p1"]
    lines = text_rag.run([QUESTIONS[0] | {"question": "Falafel salt?"}], idx, k=2)
    assert lines[0]["facts"][0] == {"n": 1, "edge_ids": [], "text": "Falafel has 1 g salt.",
                                    "predicted": False, "passage_id": "p2"}
    with pytest.raises(ValueError, match="same passage_id"):
        index.build([PASSAGES[0], PASSAGES[0]], encoder=WordEncoder())


def test_index_is_saved_and_refuses_other_passages(tmp_path, monkeypatch):
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Member 1 writes it"):
        index.load()
    pytest.importorskip("torch")
    runs.write_run(PASSAGES, path("passages"))
    index.save(index.build(PASSAGES, encoder=WordEncoder()))
    assert index.load(encoder=WordEncoder()).search("sesame?", 1)[0]["passage_id"] == "p3"
    runs.write_run(PASSAGES[:2], path("passages"))
    with pytest.raises(ValueError, match="made from other passages"):
        index.load()


def test_a_stand_in_replaces_stage_2_in_every_system_that_has_it():
    stage2 = ["ours", "ours_before_repair", "ours_predicted_levels"]
    for s in stage2:
        assert graph_rag.ranker_of(s) == "stage2"
        assert graph_rag.ranker_of(s, "untrained") == "untrained"
        assert graph_rag.ranker_of(s, "stage1") == "stage1"
    for s in set(graph_rag.SPECS) - set(stage2):              # these never change
        assert graph_rag.ranker_of(s, "untrained") == graph_rag.SPECS[s].ranker
    with pytest.raises(ValueError):
        graph_rag.ranker_of("ours", "bm25")


def test_run_file_round_trip_and_names(tmp_path):
    runs.write_run([{"qid": "d01", "reason": "تبولة"}], tmp_path / "r" / "x.jsonl")
    assert runs.read_jsonl(tmp_path / "r" / "x.jsonl") == [{"qid": "d01", "reason": "تبولة"}]
    assert [f.name for f in (tmp_path / "r").iterdir()] == ["x.jsonl"]
    assert runs.run_name("ours", "test") == "ours"
    assert runs.run_name("ours", "consistency") == "ours_consistency"


def test_script_refuses_to_change_a_system_on_a_test_set():
    r = subprocess.run(
        [sys.executable, "scripts/11_run_systems.py", "--system", "ours", "--graph", "toy"],
        cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "--test-set dev only" in r.stderr
