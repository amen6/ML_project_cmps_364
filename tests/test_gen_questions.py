"""M2 training questions (S9): templates, paraphrase parsing, filling, gold paths, leakage.

A fixture graph with one test dish and two training dishes, and a fake LLM (no GPU, no Drive).
"""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd
import pytest

from foodkg import llm
from foodkg.graph.io import Graph
from foodkg.m2 import gen_questions as gq
from foodkg.m2.templates import TEMPLATES, TYPE_SLOTS, Template, slots

TEST = "dish:arab:ttt_test"
TRAIN = ("dish:arab:aaa_train", "dish:arab:bbb_train")
SPLIT = {"train": ["aaa_train", "bbb_train"], "test": ["ttt_test"]}


def _edge(eid, h, r, t, status="extracted"):
    return {"edge_id": eid, "head": h, "relation": r, "tail": t, "status": status}


@pytest.fixture
def graph() -> Graph:
    nodes = pd.DataFrame(
        [
            ("dish:arab:aaa_train", "dish", "Aaa stew", "يخنة ااا"),
            ("dish:arab:bbb_train", "dish", "Bbb dip", "متبل ببب"),
            (TEST, "dish", "Ttt salad", "سلطة تتت"),
            ("ing:1", "ing", "tahini", "طحينة"),
            ("ing:2", "ing", "rice", "رز"),
            ("allergen:sesame", "allergen", "sesame", "سمسم"),
            ("cond:diabetes", "cond", "diabetes", "السكري"),
            ("level:sugars:high", "level", "sugars: high", ""),
            ("level:fat:low", "level", "fat: low", ""),
        ],
        columns=["node_id", "type", "name", "name_ar"],
    ).set_index("node_id")
    edges = pd.DataFrame([
        _edge("e_a1", TRAIN[0], "contains", "ing:2"),
        _edge("e_a2", TRAIN[0], "has_level", "level:sugars:high"),
        _edge("e_a3", TRAIN[0], "has_level", "level:fat:low"),
        _edge("e_b1", TRAIN[1], "contains", "ing:1"),
        _edge("e_b2", TRAIN[1], "has_level", "level:fat:low"),
        _edge("e_t1", TEST, "contains", "ing:1"),
        _edge("e_g1", "ing:1", "in_group", "allergen:sesame"),
        _edge("e_r1", "level:sugars:high", "limit_for", "cond:diabetes"),
    ])
    return Graph(nodes=nodes, edges=edges)


@pytest.fixture
def aliases() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (TRAIN[0], "Aaa stew", "en"), (TRAIN[0], "yakhnet aaa", "translit"),
            (TRAIN[0], "يخنة ااا", "ar"),
            (TRAIN[1], "Bbb dip", "en"), (TRAIN[1], "متبل ببب", "ar"),
            (TEST, "Ttt salad", "en"), (TEST, "Tetteh", "translit"), (TEST, "سلطة تتت", "ar"),
            ("cond:diabetes", "diabetes", "en"), ("cond:diabetes", "السكري", "ar"),
            ("allergen:sesame", "sesame", "en"), ("allergen:sesame", "السمسم", "ar"),
            ("allergen:milk", "milk", "en"), ("allergen:milk", "الحليب", "ar"),
        ],
        columns=["node_id", "alias", "lang"],
    )


@pytest.fixture
def dishes() -> pd.DataFrame:
    return pd.DataFrame(
        [("aaa_train", "Aaa stew", "يخنة ااا"), ("bbb_train", "Bbb dip", "متبل ببب"),
         ("ttt_test", "Ttt salad", "سلطة تتت")],
        columns=["dish_slug", "name_en", "name_ar"],
    )


def _fake(prompt: str) -> str:
    """Two good lines, a duplicate, a line that lost a slot and a numbered line."""
    q = prompt.rsplit("Question: ", 1)[1]
    if "in Arabic" in prompt:
        return f"1. سؤال: {q}\n2. من فضلك {q}\nسؤال: {q}\nبدون {q.replace('{dish}', '')}"
    return f"1. Tell me: {q}\n- Quick one: {q}\nTell me: {q}\n{q.replace('{dish}', 'it')}"


@pytest.fixture
def fake_llm():
    llm.set_fake(_fake)
    yield
    llm.set_fake(None)


def _generate(graph, aliases, dishes, paras, **kw):
    args = dict(per_paraphrase=3, val_dish_fraction=0.1, split_seed=42,
                allergen_hit_fraction=0.5, seed=0)
    args.update(kw)
    return gq.generate(graph, paras, SPLIT, aliases, dishes, **args)


# ------------------------------------------------------------------ templates


def test_fifty_templates_with_the_planned_counts_and_ids():
    assert len(TEMPLATES) == 50
    assert Counter(t.type for t in TEMPLATES) == {
        "level": 12, "allergen": 12, "suitability": 13, "two_constraint": 13}
    ids = [t.template_id for t in TEMPLATES]
    assert len(set(ids)) == 50
    assert {"lvl_01", "alg_12", "suit_13", "two_13"} <= set(ids)


def test_every_template_has_exactly_its_type_slots_once():
    for t in TEMPLATES:
        assert sorted(slots(t.text)) == sorted(TYPE_SLOTS[t.type]), t.template_id


# ------------------------------------------------------------------ paraphrases


def test_parse_drops_lost_slots_duplicates_and_numbering():
    t = Template("alg_01", "allergen", "Does {dish} contain {allergen}?")
    out = ("1. Does {dish} have {allergen}?\n2) Is {allergen} in {dish}?\n"
           "Does {dish} have {allergen}?\nDoes it contain {allergen}?\n"
           "Does {dish} contain {allergen} or {condition}?\n- Any {allergen} in {dish}?")
    assert gq.parse_paraphrases(out, t, "en", 20) == [
        "Does {dish} have {allergen}?", "Is {allergen} in {dish}?", "Any {allergen} in {dish}?"]
    assert gq.parse_paraphrases(out, t, "en", 2) == [
        "Does {dish} have {allergen}?", "Is {allergen} in {dish}?"]


def test_prompt_lists_three_placeholders():
    t = next(t for t in TEMPLATES if t.template_id == "two_01")
    assert "The placeholders are {condition}, {allergen} and {dish}." in gq.paraphrase_prompt(
        t, "en", 20)


def test_parse_keeps_arabic_lines_only_for_arabic():
    t = Template("alg_01", "allergen", "Does {dish} contain {allergen}?")
    out = "هل {dish} فيه {allergen}؟\nDoes {dish} contain {allergen}?"
    assert gq.parse_paraphrases(out, t, "ar", 20) == ["هل {dish} فيه {allergen}؟"]
    assert gq.parse_paraphrases(out, t, "en", 20) == ["Does {dish} contain {allergen}?"]


def test_paraphrase_uses_the_playbook_prompts(fake_llm):
    seen = []
    llm.set_fake(lambda p: seen.append(p) or _fake(p))
    paras = gq.paraphrase(TEMPLATES[:2], n_en=20, n_ar=20)
    assert len(seen) == 4
    assert seen[0].startswith("Rewrite this question in 20 different natural ways")
    assert "Keep every word in curly braces exactly as it is. One per line." in seen[0]
    assert "in Arabic (everyday Lebanese or Modern Standard Arabic)" in seen[1]
    assert "The placeholders are {nutrient} and {dish}." in seen[0]
    assert "Never translate them." in seen[1]
    assert seen[0].endswith("Question: How much {nutrient} is in {dish}?")
    assert "1. Does {dish} taste spicy?" in seen[0] and "{{" not in seen[0]
    assert Counter((p["template_id"], p["lang"]) for p in paras) == {
        ("lvl_01", "en"): 2, ("lvl_01", "ar"): 2, ("lvl_02", "en"): 2, ("lvl_02", "ar"): 2}


# ------------------------------------------------------------------ generate


@pytest.fixture
def paras(fake_llm) -> list[dict]:
    return gq.paraphrase(TEMPLATES, n_en=20, n_ar=20)


def test_no_test_dish_in_the_output(graph, aliases, dishes, paras):
    train, val = _generate(graph, aliases, dishes, paras)
    out = train + val
    assert out
    assert {q["dish"] for q in out} <= set(TRAIN)
    for q in out:
        for name in ("Ttt salad", "Tetteh", "سلطة تتت"):
            assert name not in q["question"]


def test_split_by_dish_and_record_format(graph, aliases, dishes, paras):
    train, val = _generate(graph, aliases, dishes, paras)
    assert train and val
    assert not {q["dish"] for q in train} & {q["dish"] for q in val}
    assert len({q["dish"] for q in val}) == 1  # max(1, round(0.1 * 2))
    qids = [q["qid"] for q in train + val]
    assert qids == [f"g{i:05d}" for i in range(len(qids))]
    keys = ["qid", "question", "lang", "type", "template_id", "dish", "nutrient", "condition",
            "allergen", "verdict", "gold_paths", "candidate_paths"]
    for q in train + val:
        assert list(q) == keys
        assert q["candidate_paths"] is None
        assert "{" not in q["question"]
        json.dumps(q, ensure_ascii=False)
    assert {q["lang"] for q in train + val} == {"en", "ar"}
    assert {q["type"] for q in train + val} == set(TYPE_SLOTS)


def test_verdicts_and_gold_paths_come_from_the_graph(graph, aliases, dishes, paras):
    train, val = _generate(graph, aliases, dishes, paras)
    by = {(q["type"], q["dish"], q["nutrient"], q["allergen"], q["condition"]): q
          for q in train + val}
    q = by[("allergen", TRAIN[1], None, "allergen:sesame", None)]
    assert (q["verdict"], q["gold_paths"]) == ("contains", [["e_b1", "e_g1"]])
    q = by[("allergen", TRAIN[0], None, "allergen:sesame", None)]
    assert (q["verdict"], q["gold_paths"]) == ("does not contain", [])
    q = by[("suitability", TRAIN[0], None, None, "cond:diabetes")]
    assert (q["verdict"], q["gold_paths"]) == ("limit", [["e_a2", "e_r1"]])
    q = by[("level", TRAIN[0], "sugars", None, None)]
    assert (q["verdict"], q["gold_paths"]) == ("high", [["e_a2"]])
    two = [q for q in train + val if q["type"] == "two_constraint" and q["dish"] == TRAIN[0]]
    assert two and all(q["verdict"] == "limit | does not contain" for q in two)


def test_names_are_filled_in_the_question_language(graph, aliases, dishes, paras):
    train, val = _generate(graph, aliases, dishes, paras)
    for q in train + val:
        if q["lang"] == "ar":
            assert not any(n in q["question"] for n in ("Aaa stew", "Bbb dip", "yakhnet aaa"))
        else:
            assert not any(n in q["question"] for n in ("يخنة ااا", "متبل ببب", "السكري"))


def test_same_seed_same_questions(graph, aliases, dishes, paras):
    assert _generate(graph, aliases, dishes, paras) == _generate(graph, aliases, dishes, paras)
    other = _generate(graph, aliases, dishes, paras, seed=1)
    assert other != _generate(graph, aliases, dishes, paras)


def test_dish_allergens_follows_contains_and_in_group(graph):
    assert gq.dish_allergens(graph) == {TRAIN[1]: {"allergen:sesame"}, TEST: {"allergen:sesame"}}


def test_allergen_hit_fraction_picks_allergens_the_dish_has(graph, aliases, dishes, paras):
    def bbb_allergens(fraction):
        train, val = _generate(graph, aliases, dishes, paras, allergen_hit_fraction=fraction)
        return Counter(q["allergen"] for q in train + val
                       if q["dish"] == TRAIN[1] and q["type"] == "allergen")
    always = bbb_allergens(1.0)
    assert set(always) == {"allergen:sesame"}  # every fill is the dish's own allergen
    never = bbb_allergens(0.0)
    assert set(never) == {"allergen:sesame", "allergen:milk"}  # any allergen


# ------------------------------------------------------------------ leakage


def test_fails_if_a_paraphrase_names_a_test_dish(graph, aliases, dishes):
    paras = [{"template_id": "alg_01", "type": "allergen", "lang": "en",
              "text": "Like Tetteh, does {dish} contain {allergen}?"}]
    with pytest.raises(gq.LeakageError, match="ttt_test"):
        _generate(graph, aliases, dishes, paras)


def test_fails_on_an_arabic_test_name_with_a_prefix(graph, aliases, dishes):
    paras = [{"template_id": "alg_01", "type": "allergen", "lang": "ar",
              "text": "مثل بسلطة تتت، هل {dish} فيه {allergen}؟"}]
    with pytest.raises(gq.LeakageError):
        _generate(graph, aliases, dishes, paras)


def test_fails_if_a_test_dish_is_also_a_training_dish(graph, aliases, dishes, paras):
    split = {"train": ["aaa_train", "ttt_test"], "test": ["ttt_test"]}
    with pytest.raises(gq.LeakageError):
        gq.generate(graph, paras, split, aliases, dishes, per_paraphrase=1,
                    val_dish_fraction=0.1, split_seed=42, allergen_hit_fraction=0.5, seed=0)


def test_fails_if_a_training_dish_has_a_test_dish_name(graph, aliases, dishes, paras):
    leaky = pd.concat([aliases, pd.DataFrame([(TRAIN[0], "Tetteh", "translit")],
                                             columns=aliases.columns)])
    with pytest.raises(gq.LeakageError, match="name of a test dish"):
        _generate(graph, leaky, dishes, paras, per_paraphrase=6)


def test_a_training_name_that_contains_a_test_name_is_allowed(graph, aliases, dishes):
    # "Potato kibbeh" (training) contains "kibbeh" (test): the filled name is not searched.
    longer = pd.concat([aliases, pd.DataFrame([(TRAIN[0], "Ttt salad deluxe", "en")],
                                              columns=aliases.columns)])
    paras = [{"template_id": "alg_01", "type": "allergen", "lang": "en",
              "text": "Does {dish} contain {allergen}?"}]
    train, val = _generate(graph, longer, dishes, paras, per_paraphrase=40)
    assert any("Ttt salad deluxe" in q["question"] for q in train + val)


def test_check_no_test_dish():
    with pytest.raises(gq.LeakageError):
        gq.check_no_test_dish([{"dish": TEST}], {TEST})
    gq.check_no_test_dish([{"dish": TRAIN[0]}], {TEST})


def test_val_dishes_is_seeded_and_ten_percent():
    ids = [f"dish:arab:d{i:02d}" for i in range(71)]
    a = gq.val_dishes(ids, 0.1, 42)
    assert len(a) == 7 and a == gq.val_dishes(ids, 0.1, 42)
    assert gq.val_dishes(ids, 0.0, 42) == set()


def test_write_jsonl_keeps_arabic(tmp_path):
    f = tmp_path / "m2" / "x.jsonl"
    assert gq.write_jsonl([{"question": "هل التبولة"}, {"question": "b"}], f) == 2
    lines = f.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"question": "هل التبولة"} and "هل" in lines[0]
