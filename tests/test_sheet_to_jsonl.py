"""Tests for foodkg.eval.sheet_to_jsonl. Invented dishes, values and questions only."""

import csv
import json

import pandas as pd
import pytest

from foodkg import verdict
from foodkg.eval import sheet_to_jsonl as s2j

SPLITS = {"test": ["zz_test_a", "zz_test_b"], "train": ["zz_train_c"]}
LU_REF = "Invented 2020 Tab.3 (sugar, sodium); Invented 2021 Tab.1 (fat, SFA)"
NUTRIENTS = pd.DataFrame([
    # dish_slug, source, source_ref, use, fat, sat fat, sugars, sodium mg
    ("zz_test_a", "lu", LU_REF, "label", 3.0, 4.0, 1.0, 620.0),     # fat low, salt 1.55 high
    ("zz_test_b", "lu", LU_REF, "label", 10.0, 0.5, 2.0, 200.0),    # sat low, salt 0.5 medium
    ("zz_train_c", "aub", "Invented book no. 1", "label", 20.0, None, None, None),  # fat high
], columns=["dish_slug", "source", "source_ref", "use", "fat_g_100g",
            "saturated_fat_g_100g", "sugars_g_100g", "sodium_mg_100g"])
RULES = [
    {"rule_id": "r01", "condition": "diabetes", "nutrient": "sugars", "level": "high",
     "relation": "avoid_for"},
    {"rule_id": "r04", "condition": "high_blood_pressure", "nutrient": "salt", "level": "high",
     "relation": "avoid_for"},
    {"rule_id": "r05", "condition": "high_blood_pressure", "nutrient": "salt", "level": "medium",
     "relation": "limit_for"},
    {"rule_id": "r10", "condition": "overweight", "nutrient": "fat", "level": "high",
     "relation": "limit_for"},
]


def table(dishes, contains=()):
    rows = []
    for d in dishes:
        for a in s2j.TABLE_ALLERGENS:
            hit = (d, a) in contains
            rows.append({"dish_slug": d, "allergen": a,
                         "verdict": "contains" if hit else "does not contain",
                         "evidence": "invented tahini" if hit else "", "notes": ""})
    return rows


@pytest.fixture
def src():
    return s2j.Sources(table(SPLITS["test"], {("zz_test_a", "sesame")}), rules=RULES,
                       nutrients=NUTRIENTS, splits=SPLITS, dishes=["zz_test_a", "zz_test_b",
                                                                   "zz_train_c"])


def q(qid, qtype, dish, nutrient="", condition="", allergen="", lang="en"):
    return {"qid": qid, "question": f"invented question {qid}", "lang": lang, "type": qtype,
            "dish": dish, "nutrient": nutrient, "condition": condition, "allergen": allergen}


def test_references_are_computed_from_the_sources(src):
    out = s2j.convert_questions([
        q("q002", "level", "dish:arab:zz_test_a", nutrient="salt"),
        q("q001", "level", "zz_test_a", nutrient="fat", lang="ar"),
        q("q003", "suitability", "zz_test_a", condition="high_blood_pressure"),
        q("q004", "suitability", "zz_test_b", condition="overweight"),
        q("q005", "allergen", "zz_test_a", allergen="sesame"),
        q("q006", "two_constraint", "zz_test_b", condition="high_blood_pressure",
          allergen="sesame"),
    ], src)
    by = {r["qid"]: r for r in out}
    assert [r["qid"] for r in out] == ["q001", "q002", "q003", "q004", "q005", "q006"]
    assert by["q001"]["reference_verdict"] == "low"           # exactly on the cutoff -> lower
    assert by["q002"]["reference_verdict"] == "high"
    assert "620 mg sodium = 1.55 g salt" in by["q002"]["reference_reason"]
    assert by["q002"]["reference_source"] == LU_REF
    assert by["q003"]["reference_verdict"] == "avoid"
    assert "rule r04" in by["q003"]["reference_reason"]
    assert by["q004"]["reference_verdict"] == "fine"
    assert by["q005"]["reference_verdict"] == "contains"
    assert by["q006"]["reference_verdict"] == "limit | does not contain"
    assert by["q001"]["dish"] == "dish:arab:zz_test_a"
    assert by["q001"]["condition"] is None and by["q001"]["gold_edge_ids"] == []
    # full ids, as foodkg.graph.paths.gold_paths compares them with the graph's nodes
    assert by["q006"]["condition"] == "cond:high_blood_pressure"
    assert by["q005"]["allergen"] == "allergen:sesame"


def test_dev_questions_use_training_dishes_and_say_unknown_without_a_value():
    src = s2j.Sources([], rules=RULES, nutrients=NUTRIENTS, splits=SPLITS)
    out = s2j.convert_questions([
        q("d01", "level", "zz_train_c", nutrient="fat"),
        q("d02", "level", "zz_train_c", nutrient="sugars"),
        q("d03", "suitability", "zz_train_c", condition="diabetes"),
        q("d04", "suitability", "zz_train_c", condition="overweight"),
    ], src, dev=True)
    assert [r["reference_verdict"] for r in out] == ["high", verdict.UNKNOWN, verdict.UNKNOWN,
                                                     "limit"]
    with pytest.raises(s2j.SheetError, match="not a training dish"):
        s2j.convert_questions([q("d05", "level", "zz_test_a", nutrient="fat")], src, dev=True)


def test_every_problem_is_listed_at_once(src):
    with pytest.raises(s2j.SheetError) as e:
        s2j.convert_questions([
            q("q001", "level", "zz_train_c", nutrient="fat"),          # training dish
            q("q001", "level", "zz_test_a", nutrient="protein"),       # duplicate, bad nutrient
            q("q003", "level", "zz_test_a", nutrient="fat", condition="diabetes"),
            q("q004", "suitabilty", "zz_test_a", condition="diabetes"),
            q("x5", "allergen", "zz_test_a", allergen="lupin", lang="fr"),
        ], src)
    text = str(e.value)
    for expected in ("not a test", "appears twice", "nutrient must be", "has no condition",
                     "type must be", "qid must look like", "lang must be", "allergen must be"):
        assert expected in text


def test_unanswerable_must_really_be_unanswerable(src):
    out = s2j.convert_unanswerable([
        q("u001", "level", "Invented dish", nutrient="fat"),
        q("u002", "level", "zz_test_a", nutrient="protein"),
    ], src)
    assert {r["reference_verdict"] for r in out} == {verdict.UNKNOWN}
    assert out[0]["dish"] == "Invented dish" and out[1]["dish"] == "dish:arab:zz_test_a"
    with pytest.raises(s2j.SheetError, match="answerable"):
        s2j.convert_unanswerable([q("u003", "level", "zz_test_a", nutrient="salt")], src)


def test_consistency_needs_three_rewordings_in_the_base_language(src):
    base = s2j.convert_questions([q("q017", "level", "zz_test_a", nutrient="fat")], src)
    rows = [{"qid": f"c017_v{i}", "base_qid": "q017", "question": f"reworded {i}", "lang": "en"}
            for i in (1, 2, 3)]
    assert len(s2j.convert_consistency(rows, base)) == 3
    with pytest.raises(s2j.SheetError, match="2 rewordings"):
        s2j.convert_consistency(rows[:2], base)
    bad = [dict(rows[0], lang="ar"), *rows[1:]]
    with pytest.raises(s2j.SheetError, match="differs"):
        s2j.convert_consistency(bad, base)


def test_allergen_table_must_be_complete():
    rows = table(SPLITS["test"])
    assert len(s2j.check_allergen_table(rows, SPLITS["test"])) == 24
    with pytest.raises(s2j.SheetError, match="no row for"):
        s2j.check_allergen_table(rows[:-1], SPLITS["test"])
    assert len(s2j.check_allergen_table(rows[:3], SPLITS["test"], complete=False)) == 3


def _write(file, columns, rows):
    with open(file, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def test_run_writes_the_four_files(monkeypatch, tmp_path):
    monkeypatch.setattr(s2j.arab, "split", lambda *a, **k: SPLITS)
    monkeypatch.setattr(s2j.arab, "published", lambda *a, **k: NUTRIENTS)
    monkeypatch.setattr(s2j.arab, "dishes", lambda *a, **k: pd.DataFrame(
        {"dish_slug": ["zz_test_a", "zz_test_b", "zz_train_c"]}))
    monkeypatch.setattr(s2j, "_read_rules", lambda: RULES)
    sheet = tmp_path / "sheet"
    sheet.mkdir()
    _write(sheet / "questions.csv", s2j.QUESTION_COLUMNS,
           [q("q001", "level", "zz_test_a", nutrient="salt")])
    _write(sheet / "consistency.csv", s2j.CONSISTENCY_COLUMNS,
           [{"qid": f"c001_v{i}", "base_qid": "q001", "question": "r", "lang": "en"}
            for i in (1, 2, 3)])
    _write(sheet / "unanswerable.csv", s2j.QUESTION_COLUMNS,
           [q("u001", "level", "Invented dish", nutrient="fat")])
    _write(sheet / "allergen_table.csv", s2j.ALLERGEN_COLUMNS, table(SPLITS["test"]))
    out = tmp_path / "out"
    written = s2j.run(sheet, out_dir=out)
    assert sorted(written.values()) == [1, 1, 3, 24]
    line = json.loads((out / "questions.jsonl").read_text(encoding="utf-8"))
    assert line["reference_verdict"] == "high"
    assert (out / "allergen_table.csv").read_text(encoding="utf-8").startswith(
        "dish_slug,allergen,verdict,evidence,notes")
