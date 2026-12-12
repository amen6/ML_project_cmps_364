"""Scoring, statistics, traceability, error causes and run tables on invented answers about the
toy graph (no model, no real question)."""

import copy
import json

import pytest

from foodkg import verdict
from foodkg.config import load_config
from foodkg.eval import errors, run_tables, score, tables, traceability
from foodkg.eval.bootstrap import ci
from foodkg.graph.io import load_graph
from foodkg.graph.paths import candidate_paths, gold_paths, reference

CFG = load_config("eval")
RULES = [
    {"condition": "diabetes", "nutrient": "sugars", "level": "high", "relation": "limit_for"},
    {"condition": "heart_disease", "nutrient": "fat", "level": "medium", "relation": "avoid_for"},
    {"condition": "heart_disease", "nutrient": "salt", "level": "high", "relation": "limit_for"},
]
HUMMUS, TABBOULEH = "dish:arab:hummus", "dish:arab:tabbouleh"


def q(qid, qtype, ref, lang="en", dish=HUMMUS, gold=(), missing=False, **fields):
    return {"qid": qid, "question": f"question {qid}", "lang": lang, "type": qtype, "dish": dish,
            "nutrient": None, "condition": None, "allergen": None, "reference_verdict": ref,
            "gold_edge_ids": [list(g) for g in gold], "missing": missing, **fields}


def a(qid, v, cited=(), facts=(), raw_cited=None, system="ours"):
    ok = v is not None
    raw = {"verdict": v, "reason": "r", "cited": list(cited if raw_cited is None else raw_cited)}
    return {"qid": qid, "system": system, "seed": 0, "verdict": v or "", "reason": "r",
            "cited": list(cited), "facts": [dict(f) for f in facts],
            "raw_output": json.dumps(raw) if ok else None, "parse_ok": ok}


QS = [
    q("q1", "level", "medium", nutrient="fat"),
    q("q2", "allergen", "contains", allergen="allergen:sesame"),
    q("q3", "allergen", "does not contain", lang="ar", allergen="allergen:gluten"),
    q("q4", "two_constraint", "fine | contains", condition="cond:diabetes",
      allergen="allergen:sesame"),
    q("q5", "two_constraint", "limit | contains", lang="ar", condition="cond:diabetes",
      allergen="allergen:sesame"),
]


# ---------------------------------------------------------------- score


def test_accuracy_needs_both_parts_and_keeps_unparsed_answers():
    run = [a("q1", "medium"), a("q2", None), a("q3", "does not contain"),
           a("q4", "fine | contains"), a("q5", "fine | contains")]
    rows = score.scored(run[::-1], QS)
    assert [r["correct"] for r in rows] == [True, False, True, True, False]
    assert score.accuracy(rows) == 0.6 and score.parse_rate(rows) == 0.8
    assert [r["qid"] for r in score.subset(rows, "arabic")] == ["q3", "q5"]
    assert len(score.subset(rows, "two_constraint")) == 2


def test_a_run_with_missing_or_repeated_questions_is_refused():
    with pytest.raises(ValueError, match="differ in 4 qids"):
        score.scored([a("q1", "medium")], QS)
    with pytest.raises(ValueError, match="twice"):
        score.scored([a("q1", "medium")] * 2, QS[:1])


def test_safety_counts_the_allergen_part():
    run = [a("q1", "low"), a("q2", "does not contain"), a("q3", "contains"),
           a("q4", "avoid | may contain"), a("q5", "I don't know")]
    s = score.safety(score.scored(run, QS))
    assert s["unsafe_flags"] == [1, 0, 0] and s["n"] == 4      # q2, q4, q5 reference "contains"
    assert s["split"] == {"correct": 0, "cautious": 1, "unsafe": 1, "other wrong": 2}


def test_consistency_and_unanswerable():
    rewordings = [{"qid": f"c{b}_v{v}", "base_qid": f"q{b}"} for b in (1, 2, 3) for v in (1, 2, 3)]
    run = [a("c1_v1", "low"), a("c1_v2", "Low"), a("c1_v3", "low"),
           a("c2_v1", "low"), a("c2_v2", "low"), a("c2_v3", "high"),
           a("c3_v1", None), a("c3_v2", None), a("c3_v3", None)]
    assert score.consistency(run, rewordings) == [1, 0, 0]
    un = [{"qid": "u1"}, {"qid": "u2"}]
    assert score.unanswerable([a("u1", "I do not know"), a("u2", "low")], un) == [1, 0]


# ---------------------------------------------------------------- statistics


def test_bootstrap_is_repeatable_and_contains_the_mean():
    x = [1] * 30 + [0] * 20
    low, high = ci(x)
    assert (low, high) == ci(x) and low < 0.6 < high
    assert ci([1, 1, 1]) == (1.0, 1.0)


def test_mcnemar_exact():
    pytest.importorskip("statsmodels")
    from foodkg.eval.stats import mcnemar

    r = mcnemar([1] * 6 + [1, 0], [0] * 6 + [1, 0])
    assert (r["only_ours"], r["only_other"]) == (6, 0)
    assert r["p"] == pytest.approx(2 * 0.5**6)
    assert mcnemar([1, 0], [1, 0])["p"] == 1.0


# ---------------------------------------------------------------- traceability


def numbered(paths):
    return [{"n": i, "edge_ids": p["edge_ids"], "text": p["text"], "predicted": p["predicted"]}
            for i, p in enumerate(paths, start=1)]


@pytest.mark.parametrize("question", [
    q("x", "level", "", nutrient="fat"),
    q("x", "allergen", "", allergen="allergen:sesame"),
    q("x", "allergen", "", dish=TABBOULEH, allergen="allergen:gluten"),
    q("x", "suitability", "", dish=TABBOULEH, condition="cond:diabetes"),
])
def test_citing_the_gold_paths_gives_the_graph_verdict(question):
    """Reads the real sentences of graph.paths, so a wording change there fails here."""
    graph = load_graph("toy")
    facts = numbered(gold_paths(graph, question))
    rules = RULES[:1]                                            # the toy graph's only rule
    assert facts
    assert traceability.derive(question, facts, rules) == reference(graph, question)[0]


def test_every_toy_path_can_be_read():
    graph = load_graph("toy")
    for dish in (HUMMUS, TABBOULEH):
        for p in candidate_paths(graph, {"dish": dish}):
            f = traceability.read_fact(p)
            assert ("level" in f) != ("contains" in f)


def fact(n, text, predicted=False):
    return {"n": n, "edge_ids": [f"e{n}"], "text": text, "predicted": predicted}


FAT = fact(1, "Hummus has fat: medium.")
FAT_RULE = fact(2, "Hummus has fat: medium. Fat: medium should be avoided with heart disease.")
TAHINI = fact(3, "Hummus contains tahini. Tahini is in the sesame group.")
LEMON = fact(4, "Hummus contains lemon, raw.")
MAYBE = fact(5, "Hummus may contain bulgur (predicted). Bulgur is in the gluten group.", True)
OIL = fact(6, "Hummus contains olive oil. Olive oil has fat: high.")
SALT = fact(7, "Hummus has salt: low.")


def derive(qtype, cited, **fields):
    return traceability.derive(q("x", qtype, "", **fields), cited, RULES)


def test_derive_uses_only_what_is_cited():
    heart = {"condition": "cond:heart_disease"}
    assert derive("suitability", [FAT_RULE], **heart) == "avoid"
    assert derive("suitability", [FAT], **heart) == verdict.UNKNOWN          # rule not cited
    assert derive("suitability", [SALT], **heart) == verdict.UNKNOWN         # fat not cited
    assert derive("suitability", [OIL], **heart) == verdict.UNKNOWN   # an ingredient's level
    assert derive("suitability", [fact(1, "Hummus has fat: low."), SALT], **heart) == "fine"
    assert derive("level", [OIL], nutrient="fat") == verdict.UNKNOWN
    assert derive("allergen", [LEMON], allergen="allergen:sesame") == "does not contain"
    assert derive("allergen", [TAHINI, LEMON], allergen="allergen:sesame") == "contains"
    assert derive("allergen", [MAYBE], allergen="allergen:gluten") == "may contain"
    assert derive("allergen", [MAYBE], allergen="allergen:sesame") == verdict.UNKNOWN
    assert derive("two_constraint", [FAT_RULE, TAHINI], allergen="allergen:sesame",
                  **heart) == "avoid | contains"


def test_check_an_answer():
    level = q("x", "level", "", nutrient="fat")
    facts = [FAT, TAHINI]
    ok = {"numbers_ok": True, "supported": True}
    assert traceability.check(a("x", "medium", [1], facts), level, RULES) == ok
    assert traceability.check(a("x", "I don't know", [], facts), level, RULES) == ok
    assert not traceability.check(a("x", "high", [1], facts), level, RULES)["supported"]
    assert not traceability.check(a("x", "medium", [3], facts), level, RULES)["supported"]
    invented = traceability.check(a("x", "medium", [1], facts, raw_cited=[1, 8]), level, RULES)
    assert invented == {"numbers_ok": False, "supported": False}
    as_text = a("x", "medium", [1], facts, raw_cited=["[1]", 1.0])
    assert traceability.check(as_text, level, RULES) == ok
    both = q("x", "two_constraint", "", condition="cond:diabetes", allergen="allergen:sesame")
    assert traceability.check(a("x", "I don't know", [], facts), both, RULES) == ok
    passage = {**FAT, "edge_ids": [], "passage_id": "p1"}
    assert traceability.check(a("x", "low", [1], [passage]), level, RULES)["supported"] is None


def test_export_is_blind_balanced_and_summarized():
    qs = [q(f"q{i:03d}", "level", "low") for i in range(60)]
    runs = {s: [a(x["qid"], "low", [1], [FAT], system=s) for x in qs] for s in CFG["systems"]}
    sheet, key = traceability.export(runs, qs, per_system=50, ratings_per_member=55)
    assert (len(key), len(sheet)) == (200, 220)
    assert list(sheet[0]) == list(traceability.SHEET_COLUMNS)          # no system name, no qid
    by_rater = {m: [r["item_id"] for r in sheet if r["rater"] == m] for m in ("M2", "M3", "M4")}
    assert {m: len(v) for m, v in by_rater.items()} == {"M2": 60, "M3": 60, "M4": 100}
    assert sum(map(len, by_rater.values())) == len(sheet)              # M1 rates nothing (D47)
    assert all(len(v) == len(set(v)) for v in by_rater.values())       # nobody rates one twice
    assert {f"t{i:03d}" for i in range(1, 51)} <= set(by_rater["M4"])  # M1's block
    assert traceability.export(runs, qs, per_system=50, ratings_per_member=55) == (sheet, key)

    ratings = [{**r, "supported": "no" if r["rater"] == "M2" else "yes"} for r in sheet]
    s = traceability.summarize(ratings[::-1], key)
    assert sum(x["n"] for x in s["by_system"].values()) == 200
    assert sum(x["no"] for x in s["by_system"].values()) == 50       # M2's own 50, not the 10 extra
    assert s["double"]["n"] == 20 and s["double"]["agree"] == 0.25
    with pytest.raises(ValueError, match="bad rating"):
        traceability.summarize([{**ratings[0], "supported": "maybe"}], key)


# ---------------------------------------------------------------- errors


def test_error_causes_in_order():
    gold = [("e1",), ("e3",)]
    question = q("q1", "level", "high", gold=gold)
    both, one = [FAT, TAHINI], [FAT]
    assert errors.cause(a("q1", "low", [], both), question, TABBOULEH) == "linking"
    assert errors.cause(a("q1", "low", [], both), question, None) == "linking"
    assert errors.cause(a("q1", "low", [], one), {**question, "missing": True}, HUMMUS) == \
        "missing fact"
    assert errors.cause(a("q1", "low", [], one), question, HUMMUS) == "retrieval miss"
    assert errors.cause(a("q1", "low", [], both), question, HUMMUS) == "LLM reasoning"
    with pytest.raises(ValueError, match="gold_edge_ids"):
        errors.breakdown([], [], [q("q1", "level", "low")], lambda _: None)


# ---------------------------------------------------------------- tables


def fake_runs():
    right = [a("q1", "medium", [1], [FAT]), a("q2", "contains", [3], [TAHINI]),
             a("q3", "does not contain"), a("q4", "fine | contains"), a("q5", "limit | contains")]
    worse = [a("q1", "low", [1], [FAT]), a("q2", "does not contain"), *right[2:]]
    return {"ours": {0: right, 1: worse, 2: right}, "graph_rag_untrained": {0: worse},
            "oracle_gold_paths": {0: right}}


def test_run_tables_show_missing_systems_as_pending(tmp_path):
    pytest.importorskip("statsmodels")
    runs = fake_runs()
    t = run_tables.systems_table(runs, QS, CFG)
    by_name = {(r[0], r[1]): r for r in t.rows}
    assert by_name[("LLM only", "0")][2:] == [tables.PENDING] * 5
    assert by_name[("Ours (M1 + M2)", "0")][2] == "1.000 [1.000, 1.000]"
    assert by_name[("Graph RAG, untrained retriever", "0")][4:] == ["2", "0", "0.500"]
    assert by_name[("Ours, mean ± SD over seeds", "0, 1, 2")][2] == "0.867 ± 0.231"
    del runs["ours"][2]
    assert run_tables.systems_table(runs, QS, CFG).rows[-1][2] == tables.PENDING
    files = [tables.write(run_tables.systems_table(copy.deepcopy(fake_runs()), QS, CFG),
                          tmp_path / d) for d in "ab"]
    assert [f.read_bytes() for f in files[0]] == [f.read_bytes() for f in files[1]]


def test_a_stand_in_is_marked_in_every_table():
    pytest.importorskip("statsmodels")
    runs = fake_runs()
    runs["ours"] = {0: runs["graph_rag_untrained"][0]}
    cfg = {**CFG, "m2_stand_in": "untrained"}
    t = run_tables.systems_table(runs, QS, cfg)
    assert [r[0] for r in t.rows][-1] == "Ours (M1 + M2) †"          # no seeds 1-2, no mean
    made = [t, run_tables.splits_table(runs, QS, cfg), run_tables.ablations_table(runs, QS, cfg),
            run_tables.safety_table(runs, QS, cfg),
            run_tables.traceability_table(runs, QS, RULES, None, cfg)]
    for t in made:
        assert any(r[0] == "Ours (M1 + M2) †" for r in t.rows), t.name
        assert any(n.startswith("† Stand-in") for n in t.notes), t.name
    names = {r[0] for r in made[2].rows}
    assert "Ours, graph before repair †" in names and "Ours, M2 stage 1 only" in names
    qs = [{**QS[0], "gold_edge_ids": [["e1"]]}, *QS[1:]]
    causes = run_tables.errors_breakdown_table(runs, qs, lambda _: HUMMUS, cfg)
    assert "stand-in" in causes.notes[-1]
    assert not any("†" in n for n in run_tables.systems_table(runs, QS, CFG).notes)


def test_the_stand_in_setting_must_fit_the_run_files():
    late = {**CFG, "m2_stand_in": "untrained"}
    same = {"ours": {0: [a("q1", "low", [1], [FAT])]},
            "graph_rag_untrained": {0: [a("q1", "low", [1], [FAT])]}}
    other = {**same, "ours": {0: [a("q1", "low", [1], [TAHINI])]}}
    run_tables.check_stand_in(same, late)
    run_tables.check_stand_in(other, CFG)
    run_tables.check_stand_in({"ours": same["ours"]}, CFG)           # nothing to compare yet
    for runs, cfg in ((same, CFG), (other, late)):
        with pytest.raises(ValueError, match="m2_stand_in"):
            run_tables.check_stand_in(runs, cfg)


def test_the_other_run_tables():
    pytest.importorskip("statsmodels")
    runs = fake_runs()
    qs = [{**QS[0], "gold_edge_ids": [["e1"]]}, *QS[1:]]
    ablation = run_tables.ablations_table(runs, qs, CFG)
    assert "n = 1" in ablation.columns[3] and ablation.rows[-1][3] == "1.000 [1.000, 1.000]"
    assert run_tables.splits_table(runs, qs, CFG).columns[1] == "Level (n = 1)"
    safety = run_tables.safety_table(runs, qs, CFG)
    assert safety.rows[2][2:] == ["3", "0", "1", "0"]
    trace = run_tables.traceability_table(runs, qs, RULES, None, CFG)
    assert trace.rows[0][1] == tables.NONE and trace.rows[3][3] == tables.PENDING
    runs["ours"][0] = runs["ours"][1]
    causes = run_tables.errors_breakdown_table(runs, qs, lambda _: HUMMUS, CFG)
    assert {r[0]: r[1] for r in causes.rows}["LLM reasoning"] == "2"
    assert causes.rows[-1][-1] == "2"                                # the oracle had both right


def test_retrieval_table_needs_every_gold_path_in_the_top_5():
    ranked = [{"edge_ids": [f"e{i}"], "score": -i} for i in range(8)]
    lines = [{"qid": "q1", "ranked": ranked, "gold_paths": [["e0"], ["e4"]]},
             {"qid": "q2", "ranked": ranked, "gold_paths": [["e0"], ["e5"]]},
             {"qid": "q3", "ranked": ranked, "gold_paths": []}]
    t = run_tables.retrieval_table({"bm25": {0: lines}}, 5)
    assert t.rows[0][2] == "0.500" and t.rows[1][2] == tables.PENDING
    assert t.notes[0].startswith("2 of 3 questions")


def test_retrieval_splits_by_type_and_language():
    ranked = [{"edge_ids": [f"e{i}"], "score": -i} for i in range(8)]
    qs = [{"qid": "q1", "type": "level", "lang": "en"},
          {"qid": "q2", "type": "level", "lang": "ar"},
          {"qid": "q3", "type": "allergen", "lang": "en"}]
    lines = [{"qid": "q1", "ranked": ranked, "gold_paths": [["e0"]]},
             {"qid": "q2", "ranked": ranked, "gold_paths": [["e7"]]},
             {"qid": "q3", "ranked": ranked, "gold_paths": []}]
    t = run_tables.retrieval_splits_table({"stage1": {0: lines, 1: lines}}, qs, 5)
    row = {r[0]: r for r in t.rows}["M2 stage 1"]
    cells = dict(zip(t.columns, row, strict=True))
    assert cells["Level"].startswith("0.500") and cells["English"].startswith("1.000")
    assert cells["Arabic"].startswith("0.000") and cells["Allergen"] == tables.NONE
    assert {r[0]: r for r in t.rows}["Keywords (BM25)"][2] == tables.PENDING
    assert "Level 2" in t.notes[0]


def test_retrieval_misses_count_the_confirmed_reason():
    m = [{"qid": "q1", "variant": "stage1", "seed": "0", "confirmed_reason": "ranked 6-20"},
         {"qid": "q2", "variant": "stage2", "seed": "0", "confirmed_reason": "ranked 6-20"},
         {"qid": "q3", "variant": "stage2", "seed": "0", "confirmed_reason": "linking failed"}]
    t = run_tables.retrieval_misses_table(m)
    rows = {r[0]: r[1:] for r in t.rows}
    assert rows["ranked 6-20"] == ["1", "1", "2"] and rows["linking failed"] == ["0", "1", "1"]
    assert t.columns[1:] == ["M2 stage 1", "M2 stage 1 + 2", "All"]
    with pytest.raises(ValueError, match="q4"):
        run_tables.retrieval_misses_table([{**m[0], "qid": "q4", "confirmed_reason": ""}])


def test_graph_and_extraction_tables():
    t = run_tables.graph_table({
        "nodes": {"dish": 2, "ing": 3}, "unlinked_mentions": 1,
        "edges": {"contains": {"llm": {"extracted": 4}, "fndds": {"verified": 6}}},
        "arab_dishes_without_contains": []})
    assert t.rows[2][-1] == "5" and t.rows[-1][-1] == "10"
    t = run_tables.extraction_table({
        "n": 4, "precision": 0.75, "by_error_type": {"wrong_usda_match": 1},
        "by_split": {"train": {"n": 4, "precision": 0.75}, "test": {"n": 0, "precision": None}}})
    assert t.rows[-1] == ["Wrong: wrong usda match", "1"] and t.rows[3][1] == tables.NONE
    assert len(t.notes) == 1                                           # no second labels yet
    t = run_tables.extraction_table({
        "n": 4, "precision": 0.75, "by_error_type": {},
        "double": {"n": 2, "agree": 0.5, "kappa": None},
        "by_split": {"train": {"n": 4, "precision": 0.75}, "test": {"n": 0, "precision": None}}})
    assert "2 triples were labeled by a second member" in t.notes[-1] and "0.500" in t.notes[-1]
