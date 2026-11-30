"""Tests for foodkg.qa.prompt and foodkg.qa.answer (Member 3, S7). No GPU, no real LLM.

The end-to-end tests use ``llm.set_fake`` and are skipped until foodkg.llm (Member 4) is on
main; the parsing and checking logic (``answer.result``) is tested without it.
"""

import json

import pytest

from foodkg import verdict
from foodkg.qa import answer as answer_mod
from foodkg.qa.prompt import PROMPT_VERSION, allowed_verdicts, build

FACTS = [
    {"path_id": "p_1", "edge_ids": ["e_1"], "text": "Falafel has salt: high.", "predicted": False},
    {
        "path_id": "p_2",
        "edge_ids": ["e_1", "e_2"],
        "text": "Falafel has salt: high. Salt: high is a limit for high blood pressure.",
        "predicted": False,
    },
    {
        "path_id": "p_3",
        "edge_ids": ["e_3", "e_4"],
        "text": "Falafel may contain sesame seeds (predicted). "
        "Sesame seeds are in the sesame group.",
        "predicted": True,
    },
]
Q = "Is falafel OK for high blood pressure?"


# ---------------------------------------------------------------- prompt


def test_prompt_with_facts():
    p = build(Q, "suitability", FACTS, "en")
    assert p.startswith("You answer questions about Arab dishes")
    assert "Use ONLY the numbered facts below. Do not use outside knowledge." in p
    assert "Facts:\n[1] Falafel has salt: high.\n[2] Falafel has salt: high. Salt" in p
    assert "[3] Falafel may contain sesame seeds (predicted)." in p
    assert f"Question: {Q}" in p
    assert '"fine", "limit", "avoid", "I don\'t know"' in p
    assert "Answer from what you know." not in p


def test_llm_only_prompt_differs_only_in_the_facts_lines():
    with_facts = build(Q, "suitability", FACTS, "en").splitlines()
    without = build(Q, "suitability", None, "en").splitlines()
    assert "Answer from what you know." in without
    assert not any(line.startswith("[") or line == "Facts:" for line in without)
    assert "Use ONLY" not in "\n".join(without)
    # everything after the facts is identical
    q_with = with_facts.index(f"Question: {Q}")
    q_without = without.index(f"Question: {Q}")
    assert with_facts[q_with:] == without[q_without:]
    assert with_facts[0] == without[0]


def test_empty_fact_list_says_no_facts():
    p = build(Q, "suitability", [], "en")
    assert "Facts:\n(no facts)" in p


def test_predicted_fact_is_always_marked():
    p = build(Q, "allergen", [{"text": "Hummus contains lemon.", "predicted": True}], "en")
    assert "[1] Hummus contains lemon (predicted)." in p


@pytest.mark.parametrize("qtype", verdict.QUESTION_TYPES)
def test_allowed_verdicts_come_from_foodkg_verdict(qtype):
    line = allowed_verdicts(qtype)
    assert verdict.UNKNOWN in line
    vocab = {
        "level": verdict.LEVEL_VERDICTS,
        "allergen": verdict.ALLERGEN_VERDICTS,
        "suitability": verdict.CONDITION_VERDICTS,
        "two_constraint": verdict.CONDITION_VERDICTS + verdict.ALLERGEN_VERDICTS,
    }[qtype]
    assert all(v in line for v in vocab)


def test_prompt_same_wording_for_arabic():
    ar = "هل الفلافل مناسب لمرضى الضغط؟"
    p_ar = build(ar, "suitability", FACTS, "ar")
    p_en = build(ar, "suitability", FACTS, "en")
    assert p_ar == p_en


def test_prompt_rejects_unknown_type_and_language():
    with pytest.raises(ValueError):
        build(Q, "recipe", FACTS, "en")
    with pytest.raises(ValueError):
        build(Q, "level", FACTS, "fr")


def test_prompt_version():
    assert PROMPT_VERSION == "v1"


# ---------------------------------------------------------------- result (no LLM)


def test_good_json():
    raw = {"verdict": "Limit", "reason": "High salt.", "cited": [1, 2]}
    r = answer_mod.result(raw, "suitability", 5)
    assert r["parse_ok"] is True
    assert r["verdict"] == "limit"
    assert r["reason"] == "High salt."
    assert r["cited"] == [1, 2]
    assert json.loads(r["raw_output"])["verdict"] == "Limit"


def test_unparseable_is_wrong():
    r = answer_mod.result(None, "level", 5)
    assert r == {"verdict": "", "reason": "", "cited": [], "raw_output": None, "parse_ok": False}


def test_missing_key_is_unparseable():
    r = answer_mod.result({"verdict": "high", "reason": "x"}, "level", 5)
    assert r["parse_ok"] is False and r["verdict"] == ""


def test_out_of_range_citations_dropped():
    raw = {"verdict": "high", "reason": "x", "cited": [0, 1, 3, 6, 3, -1, "2", 2.0, True, "x"]}
    assert answer_mod.result(raw, "level", 3)["cited"] == [1, 3, 2]


def test_no_facts_no_citations():
    raw = {"verdict": "high", "reason": "x", "cited": [1]}
    assert answer_mod.result(raw, "level", 0)["cited"] == []


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("limit | contains", "limit | contains"),
        ("Limit|Contains", "limit | contains"),
        ("AVOID |  does not contain", "avoid | does not contain"),
        ("I don't know", "I don't know"),
    ],
)
def test_two_constraint_verdict_kept_as_a_bar_b(raw, expected):
    r = answer_mod.result({"verdict": raw, "reason": "x", "cited": []}, "two_constraint", 5)
    assert r["verdict"] == expected


def test_verdict_normalised():
    r = answer_mod.result({"verdict": "i do not know", "reason": "x", "cited": []}, "level", 5)
    assert r["verdict"] == verdict.UNKNOWN


# ---------------------------------------------------------------- with a fake LLM


@pytest.fixture
def fake():
    llm = pytest.importorskip("foodkg.llm", reason="foodkg.llm (Member 4) not merged yet")

    def use(fn):
        llm.set_fake(fn)

    yield use
    llm.set_fake(None)


def test_fake_llm_good_json(fake):
    fake(lambda prompt: '{"verdict": "limit", "reason": "Salt is high.", "cited": [1, 2]}')
    r = answer_mod.answer(Q, "suitability", FACTS, "en")
    assert r["parse_ok"] and r["verdict"] == "limit" and r["cited"] == [1, 2]


def test_fake_llm_json_inside_text(fake):
    fake(lambda p: 'Sure! {"verdict": "high", "reason": "x", "cited": [1]} Hope it helps.')
    r = answer_mod.answer("Is falafel salty?", "level", FACTS, "en")
    assert r["parse_ok"] and r["verdict"] == "high"


def test_fake_llm_bad_json_twice(fake):
    calls = []

    def bad(prompt):
        calls.append(prompt)
        return "I think it is fine."

    fake(bad)
    r = answer_mod.answer(Q, "suitability", FACTS, "en")
    assert r["parse_ok"] is False and r["verdict"] == ""
    assert len(calls) == 2  # one retry, built into foodkg.llm.generate_json


def test_fake_llm_out_of_range_citations(fake):
    fake(lambda p: '{"verdict": "limit", "reason": "x", "cited": [2, 9]}')
    assert answer_mod.answer(Q, "suitability", FACTS, "en")["cited"] == [2]


def test_fake_llm_two_constraint(fake):
    fake(lambda p: '{"verdict": "Limit|Contains", "reason": "x", "cited": [1]}')
    r = answer_mod.answer(Q, "two_constraint", FACTS, "en")
    assert r["verdict"] == "limit | contains"


def test_answer_many_keeps_order(fake):
    def by_type(p):
        v = "high" if '"low", "medium", "high"' in p else "fine"
        return json.dumps({"verdict": v, "reason": "x", "cited": []})

    fake(by_type)
    items = [
        {"question": "q1", "type": "level", "facts": FACTS, "lang": "en"},
        {"question": "q2", "type": "suitability", "facts": None, "lang": "en"},
    ]
    assert [r["verdict"] for r in answer_mod.answer_many(items)] == ["high", "fine"]
