"""foodkg.graph.passages on small invented frames (no real recipe text, nothing from data/test)."""

from pathlib import Path

import pandas as pd
import pytest

from foodkg import levels, schema
from foodkg.config import REPO_ROOT
from foodkg.data import arab
from foodkg.graph import passages

SPLITS = {"train": ["pie"], "test": ["dip"]}


def dishes():
    df = pd.DataFrame({"dish_slug": ["pie", "dip", "unused"], "book_no": ["7", "3", "9"],
                       "name_en": ["Pie", "Dip", "Unused"], "name_ar": ["", "", ""]})
    df["dish_id"] = [schema.dish_id(s) for s in df["dish_slug"]]
    return df


def nutrients():
    nan = float("nan")
    return pd.DataFrame({
        "dish_slug": ["dip", "pie", "dip"], "source": ["lu", "aub", "aub"],
        "source_ref": ["LU Tab.3", "AUB IVb no. 7", "AUB IVb no. 3"],
        "use": ["label", "label", "calculator_only"], "fat_g_100g": [9.6, 2.0, 40.0],
        "saturated_fat_g_100g": [1.2, nan, nan], "sugars_g_100g": [0.3, nan, nan],
        "sodium_mg_100g": [620.0, nan, nan], "water_g_100g": [nan, 80.0, 60.0]})


def calc():
    return pd.DataFrame([{"dish_slug": "pie", "use": "label", "saturated_fat": "1.52",
                          "sugars": "", "salt": "0.3014"}])


def recipes():
    def line(slug, no, source, n, grams, text, sub=""):
        return {"dish_slug": slug, "book_no": no, "recipe_source": source,
                "recipe_ref": f"{source} {no or slug}", "line_no": str(n), "grams": grams,
                "ingredient_text": text, "sub_recipe_book_no": sub}
    return pd.DataFrame([
        line("pie", "7", "aub_book", 2, "", "Salt"),
        line("pie", "7", "aub_book", 10, "30", "Filling", "61"),
        line("pie", "7", "aub_book", 1, "500", "Dough"),
        line("", "61", "aub_book", 1, "20", "Rice"),
        line("dip", "3", "aub_book", 1, "900", "BOOK ONLY"),
        line("dip", "", "lu_table1", 1, "", "beans, oil (optional mint)."),
    ])


def rules():
    return pd.DataFrame([{"rule_id": "r01", "condition": "heart_disease",
                          "nutrient": "saturated_fat", "level": "high", "relation": "avoid_for",
                          "guideline": "Some guide",
                          "quote": "eat less of it"}])


def build():
    labels = arab.label_values(calc(), nutrients(), SPLITS)
    return labels, passages.build(dishes(), labels, nutrients(), recipes(), rules())


def test_one_passage_of_each_kind_with_the_contract_fields():
    labels, rows = build()
    assert passages.problems(rows, labels, rules()) == []
    assert all(tuple(r) == passages.COLUMNS for r in rows)
    assert [r["kind"] for r in rows] == ["recipe"] * 2 + ["table_row"] * 2 + ["rule"] + [
        "cutoff"] * 4
    assert [r["text"] for r in rows[-4:]] == levels.cutoff_sentences()


def test_recipes_expand_sub_recipes_and_never_use_a_test_dishs_book_recipe():
    by_id = {r["passage_id"]: r for r in build()[1]}
    assert by_id["p_rec_pie"]["text"] == \
        "Pie: 500 g Dough, Salt, 30 g Filling (made of: 20 g Rice)."
    assert by_id["p_rec_dip"]["text"] == "Dip: beans, oil (optional mint)."
    assert by_id["p_rec_dip"]["source"] == "lu"
    assert not any("BOOK ONLY" in r["text"] for r in by_id.values())


def test_table_rows_are_the_label_values_and_missing_ones_are_left_out():
    by_id = {r["passage_id"]: r for r in build()[1]}
    dip, pie = by_id["p_tbl_dip"], by_id["p_tbl_pie"]
    assert dip["text"] == \
        "Dip has 9.6 g fat, 1.2 g saturated fat, 0.3 g sugars and 620 mg sodium per 100 g."
    assert (dip["source"], dip["source_ref"]) == ("lu", "LU Tab.3")
    # 1.52 g saturated fat and 0.3014 g salt are medium: rounding may not print a low value
    assert pie["text"] == "Pie has 2 g fat, 1.52 g saturated fat and 120.6 mg sodium per 100 g."
    assert (pie["source"], pie["source_ref"]) == ("aub+calc", "AUB IVb no. 7; calc_values book:7")


def test_rule_passage_says_the_rule_and_quotes_it():
    rule = next(r for r in build()[1] if r["kind"] == "rule")
    assert rule["text"] == ("Saturated fat: high should be avoided with heart disease. "
                            'Some guide: "eat less of it"')
    assert (rule["dish"], rule["source_ref"]) == (None, "rules.csv r01")


def test_a_missing_list_or_a_cycle_stops():
    labels, _ = build()
    with pytest.raises(ValueError, match="LU lists"):
        passages.build(dishes(), labels, nutrients(), recipes().iloc[:-1], rules())
    loop = recipes()
    loop.loc[loop["book_no"] == "61", "sub_recipe_book_no"] = "7"
    with pytest.raises(ValueError, match="cycle"):
        passages.build(dishes(), labels, nutrients(), loop, rules())


def test_levels_must_be_those_of_the_graph():
    labels, _ = build()
    tails = {"dip": ["fat:medium", "saturated_fat:low", "sugars:low", "salt:high"],
             "pie": ["fat:low", "saturated_fat:medium", "salt:medium"]}
    edges = pd.DataFrame([{"head": f"dish:arab:{d}", "relation": "has_level", "source": "x",
                           "tail": f"level:{t}"} for d, ts in tails.items() for t in ts])
    assert passages.level_mismatches(labels, edges) == []
    assert passages.level_mismatches(labels, edges.iloc[:-1]) == [
        "dish:arab:pie: level:salt:medium only in one of the two"]


def test_the_module_never_reads_a_test_file():
    """LEAKAGE: passages come from the graph's sources; no path name of data/test in the code."""
    code = Path(REPO_ROOT / "src/foodkg/graph/passages.py").read_text(encoding="utf-8")
    for name in ("test_questions", "consistency", "unanswerable", "test_allergen_table",
                 "open(", "path("):
        assert name not in code
