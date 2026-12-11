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


# ------------------------------------------------------------------ stage 2 (S13)


def _m1(vectors: dict) -> train.M1Embeddings:
    ids = list(vectors)
    return train.M1Embeddings(ids, np.array([vectors[i] for i in ids], dtype=np.float32))


def test_path_nodes_in_order_once_and_unknown_edges_skipped(graph):
    ends = train.edge_ends(graph)
    assert train.path_nodes(["e_c1", "e_g1"], ends) == [DISH, "ing:1", "allergen:sesame"]
    assert train.path_nodes(["e_c1", "e_c2"], ends) == [DISH, "ing:1", "ing:2"]
    assert train.path_nodes(["e_unknown", "e_c1"], ends) == [DISH, "ing:1"]


def test_m1_mean_uses_only_known_nodes():
    m1 = _m1({"a": [1.0, 0.0], "b": [3.0, 2.0]})
    assert m1.mean(["a", "b", "zzz"]).tolist() == [2.0, 1.0]
    assert m1.mean(["zzz"]).tolist() == [0.0, 0.0]


def test_mlp_forward_is_linear_relu_linear():
    layers = [(np.array([[1.0, -1.0], [0.0, 2.0]]), np.array([0.0, -1.0])),
              (np.array([[2.0, 3.0]]), np.array([0.5]))]
    x = np.array([[1.0, 2.0], [3.0, 0.0]])
    # row 1: h = relu([-1, 3]) = [0, 3] -> 9.5; row 2: h = relu([3, -1]) = [3, 0] -> 6.5
    assert train.mlp_forward(layers, x).tolist() == [9.5, 6.5]


def test_stage2_data_stores_each_path_once_with_gold_masks(graph, questions):
    m1 = _m1({DISH: [1.0, 0.0], "ing:1": [0.0, 1.0]})
    data = train.stage2_data(questions, graph, FakeEncoder().encode, m1, train.edge_ends(graph))
    assert data["counts"] == {"questions": 3, "no_gold": 1, "gold_not_candidate": 0, "used": 2}
    assert data["q"].shape == (2, 26) and data["m"].shape == (len(data["p"]), 2)
    for rows, gold in data["items"]:
        assert len(rows) == len(gold) and gold.sum() >= 1
    assert len(data["p"]) == len(set().union(*(set(r) for r, _ in data["items"])))


def _favor_ing1(q_dim: int) -> list[tuple]:
    """An MLP that adds 100 x the first M1 coordinate (1 for paths through ing:1)."""
    w1 = np.zeros((1, q_dim + 2))
    w1[0, q_dim] = 1.0
    return [(w1, np.zeros(1)), (np.array([[100.0]]), np.zeros(1))]


def test_stage2_ranker_adds_the_mlp_to_the_cosine(monkeypatch, tmp_path, graph):
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    from foodkg.graph.paths import candidate_paths

    paths = candidate_paths(graph, {"dish": DISH})
    m1 = _m1({"ing:1": [1.0, 0.0]})
    ends = train.edge_ends(graph)
    zero = [(np.zeros((4, 28)), np.zeros(4)), (np.zeros((1, 4)), np.zeros(1))]
    plain = rankers.M2Stage2Ranker(0, encoder=FakeEncoder(), fusion=zero, m1=m1, ends=ends)
    stage1 = rankers.M2Stage1Ranker(0, encoder=FakeEncoder())
    question = "How much salt is in Bbb dip?"
    assert [p["path_id"] for p, _ in plain.rank(question, paths)] == [
        p["path_id"] for p, _ in stage1.rank(question, paths)]  # zero MLP = stage 1
    fused = rankers.M2Stage2Ranker(0, encoder=FakeEncoder(), fusion=_favor_ing1(26), m1=m1,
                                   ends=ends)
    ranked = fused.rank(question, paths)
    assert fused.name == "stage2"
    assert {"e_c1"} <= set(ranked[0][0]["edge_ids"])  # through tahini (ing:1) first
    assert sorted(p["path_id"] for p, _ in ranked) == sorted(p["path_id"] for p in paths)


def test_stage2_ranker_without_a_model_says_what_to_run(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--stage 2 --seed 1"):
        rankers.M2Stage2Ranker(1, encoder=FakeEncoder())


def test_train_stage2_learns_to_put_the_gold_path_first(graph, questions, tmp_path):
    pytest.importorskip("torch")
    # distinct M1 vectors for the gold paths' nodes, so the MLP can tell them apart
    m1 = _m1({DISH: [1.0, 0.0, 0.0], "ing:1": [0.0, 1.0, 0.0],
              "allergen:sesame": [0.0, 0.0, 1.0], "level:fat:high": [1.0, 1.0, 0.0]})
    data = train.stage2_data(questions, graph, FakeEncoder().encode, m1, train.edge_ends(graph))
    layers = train.train_stage2(data, seed=0, out_file=tmp_path / "fusion.pt", epochs=300)
    assert (tmp_path / "fusion.pt").exists()
    for i, (rows, gold) in enumerate(data["items"]):
        x = np.concatenate([np.repeat(data["q"][i][None], len(rows), 0), data["m"][rows]], 1)
        scale = train.load_config("m2")["stage2"]["cos_scale"]
        s = scale * (data["p"][rows] @ data["q"][i]) + train.mlp_forward(layers, x)
        assert gold[int(np.argmax(s))]


def test_train_stage2_starts_from_stage1(graph, questions):
    pytest.importorskip("torch")
    m1 = _m1({DISH: [1.0, 0.0, 0.0]})
    data = train.stage2_data(questions, graph, FakeEncoder().encode, m1, train.edge_ends(graph))
    layers = train.train_stage2(data, seed=0, epochs=0)  # no training: the MLP adds nothing
    x = np.zeros((3, data["q"].shape[1] + 3))
    assert train.mlp_forward(layers, x).tolist() == [0.0, 0.0, 0.0]


# ------------------------------------------------------------------ script 10 (S14)


def test_gold_of_reads_training_and_test_formats():
    from foodkg.m2.metrics import gold_of

    assert gold_of({"gold_paths": [["e1"]]}) == [["e1"]]
    assert gold_of({"gold_edge_ids": [["e2", "e3"]], "missing": False}) == [["e2", "e3"]]
    assert gold_of({"gold_edge_ids": [], "missing": True}) == []


def test_retrieval_rows_follow_the_contract(graph, aliases, questions):
    from foodkg.m2.metrics import recall_by_type, retrieval_rows

    rows = retrieval_rows(questions, graph, WordRanker(), "stage1", 2, keep=3, aliases=aliases)
    assert [r["qid"] for r in rows] == ["g0", "g1", "g2"]
    for r, q in zip(rows, questions, strict=True):
        assert set(r) == {"qid", "variant", "seed", "ranked", "gold_paths"}
        assert (r["variant"], r["seed"], r["gold_paths"]) == ("stage1", 2, q["gold_paths"])
        assert len(r["ranked"]) <= 3 and all(set(p) == {"edge_ids", "score"} for p in r["ranked"])
    out = recall_by_type(rows, questions)
    assert out["all"]["n"] == 2 and set(out) == {"all", "allergen", "level"}


def test_final_checkpoints_are_in_m2_yaml():
    from foodkg.config import load_config

    ckpt = load_config("m2")["checkpoints"]
    assert ckpt["final"] is True and ckpt["seeds"] == [0, 1, 2]
    from foodkg.qa.prompt import PROMPT_VERSION

    assert ckpt["prompt_version"] == PROMPT_VERSION


def test_test_questions_need_final_checkpoints_and_a_final_seed(monkeypatch):
    from foodkg import config
    from foodkg.m2 import metrics

    real = config.load_config
    monkeypatch.setattr(config, "load_config",
                        lambda name: {**real(name), "checkpoints": {}} if name == "m2"
                        else real(name))
    with pytest.raises(SystemExit, match="LEAKAGE rule 20"):
        metrics.check_final("bm25", 0)
    monkeypatch.setattr(config, "load_config", real)
    metrics.check_final("bm25", 7)            # no seed for bm25 / untrained
    with pytest.raises(SystemExit, match="final M2 seeds"):
        metrics.check_final("stage2", 7)


# ------------------------------------------------------------------ S16: the misses


def _run_row(qid, ranked, gold, seed=0):
    return {"qid": qid, "variant": "stage1", "seed": seed,
            "ranked": [{"edge_ids": p, "score": 1.0} for p in ranked], "gold_paths": gold}


def test_a_miss_has_gold_outside_the_top_5_and_gold_rank_is_the_last_gold_path():
    from foodkg.m2.metrics import gold_rank, is_miss

    ranked = [[f"e{i}"] for i in range(20)]
    assert not is_miss(_run_row("a", ranked, [["e0"], ["e4"]]))
    assert is_miss(_run_row("b", ranked, [["e0"], ["e5"]]))
    assert not is_miss(_run_row("c", ranked, []))                      # no gold: not counted
    assert gold_rank(_run_row("b", ranked, [["e0"], ["e5"]])) == 6
    assert gold_rank(_run_row("d", ranked, [["e0"], ["x"]])) is None


def test_miss_reason_the_first_that_applies(graph, aliases, questions):
    from foodkg.m2.metrics import miss_reason
    from foodkg.qa.retrieve import link_and_candidates

    q = questions[0]                                                   # sesame in Bbb dip
    entities, cands = link_and_candidates(q["question"], graph, aliases)
    gold = q["gold_paths"]
    far = [[f"x{i}"] for i in range(5)]
    assert miss_reason(_run_row("g0", far + gold, gold), q, entities, cands) == "ranked 6-20"
    assert miss_reason(_run_row("g0", far, gold), q, entities, cands) == "ranked below 20"
    assert miss_reason(_run_row("g0", far, [["nope"]]), q, entities, cands) \
        == "gold not among the candidates"
    assert miss_reason(_run_row("g0", far, gold), q, {**entities, "dish": None}, cands) \
        == "linking failed"


def test_pick_misses_shares_evenly_and_fills_from_the_other_variant():
    from foodkg.m2.metrics import pick_misses

    ranked = [[f"e{i}"] for i in range(20)]
    s1 = [_run_row(f"q{i}", ranked, [["e9"]]) for i in range(15)]      # 15 misses
    s2 = [_run_row(f"q{i}", ranked, [["e9"]]) for i in range(3)] \
        + [_run_row("hit", ranked, [["e0"]])]                           # 3 misses
    picked = pick_misses({"stage1": s1, "stage2": s2}, 10, seed=0)
    counts = {v: sum(1 for w, _ in picked if w == v) for v in ("stage1", "stage2")}
    assert counts == {"stage1": 7, "stage2": 3}
    assert picked == pick_misses({"stage1": s1, "stage2": s2}, 10, seed=0)
    assert len(pick_misses({"stage1": s1[:2], "stage2": []}, 10, seed=0)) == 2


def test_miss_rows_leave_the_confirmed_reason_to_a_person(graph, aliases, questions):
    from foodkg.m2.metrics import MISS_COLUMNS, miss_rows

    q = questions[0]
    rows = miss_rows([("stage2", _run_row("g0", [["x"]], q["gold_paths"], seed=1))],
                     questions, graph, aliases)
    assert list(rows[0]) == list(MISS_COLUMNS)
    assert rows[0]["reason"] == "ranked below 20" and rows[0]["confirmed_reason"] == ""
    assert (rows[0]["variant"], rows[0]["seed"], rows[0]["gold_rank"]) == ("stage2", 1, "")
