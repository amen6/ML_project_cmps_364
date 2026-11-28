"""foodkg.data.arab: the manual tables, labels by label_source, and the recipe checks."""

import math

import pandas as pd
import pytest

from foodkg import levels
from foodkg.data import arab


def calc(rows):
    cols = ["dish_slug", "book_no", "use", "fat", "saturated_fat", "sugars", "sodium_mg", "salt"]
    return pd.DataFrame(rows, columns=cols)


def test_loaders_read_the_manual_files():
    d = arab.dishes()
    assert len(d) == 101 and d["dish_id"].str.startswith("dish:arab:").all()
    s = arab.split()
    assert len(s["train"]) == 71 and len(s["test"]) == 30
    p = arab.published()
    assert p["fat_g_100g"].dtype == float
    assert math.isnan(p.loc[p["source"] == "aub", "sugars_g_100g"].iloc[0])  # empty -> NaN


def test_label_values_without_calc_values():
    lab = arab.label_values(None).set_index("dish_slug")
    assert len(lab) == 101
    falafel = lab.loc["falafel"]
    assert falafel["split"] == "test" and falafel["fat_source"] == "lu"
    assert falafel["salt"] == pytest.approx(levels.sodium_mg_to_salt_g(620.0))  # from sodium
    kafta = lab.loc["kafta"]
    assert kafta["split"] == "train" and kafta["fat"] == 22.1 and kafta["fat_source"] == "aub"
    assert math.isnan(kafta["sugars"]) and kafta["sugars_source"] == ""


def test_label_values_never_use_a_calculator_only_row():
    # hummus_bi_tahini: LU fat 6.4 (label), book fat 19.7 (calculator_only)
    c = calc([
        ["hummus_bi_tahini", "14", "calculator_only", 19.0, 3.0, 1.0, 500.0, 1.25],
        ["kafta", "79", "label", 21.0, 8.0, 1.5, 400.0, 1.0],
    ])
    lab = arab.label_values(c).set_index("dish_slug")
    assert lab.loc["hummus_bi_tahini", "fat"] == 6.4
    assert lab.loc["hummus_bi_tahini", "saturated_fat"] == 2.8
    kafta = lab.loc["kafta"]
    assert kafta["fat"] == 22.1  # the book's fat, never the calculated one
    assert kafta["saturated_fat"] == 8.0 and kafta["saturated_fat_source"] == "calc"
    assert kafta["salt"] == 1.0 and kafta["salt_source"] == "calc"


def test_label_values_reject_a_label_row_for_a_test_dish():
    c = calc([["hummus_bi_tahini", "14", "label", 19.0, 3.0, 1.0, 500.0, 1.25]])
    with pytest.raises(ValueError, match="test dish"):
        arab.label_values(c)


BOOK = pd.DataFrame(
    [["1", "excluded_scope", ""], ["5", "train", "x"], ["6", "test_recipe", "y"],
     ["7", "excluded_scope", ""]],
    columns=["book_no", "decision", "dish_slug"],
)
SPLIT = {"train": ["x"], "test": ["y"]}
COLUMNS = ["dish_slug", "book_no", "recipe_source", "recipe_ref", "line_no", "grams",
           "ingredient_text", "sub_recipe_book_no", "typed_by", "checked_by"]


def line(**kw):
    row = dict.fromkeys(COLUMNS, "")
    row.update(recipe_source="aub_book", line_no="1", grams="100", typed_by="M1",
               checked_by="M4")
    row.update(kw)
    return row


def test_check_recipes_clean():
    df = pd.DataFrame([
        line(book_no="1", ingredient_text="Milk"),
        line(dish_slug="x", book_no="5", ingredient_text="Lamb"),
        line(dish_slug="x", book_no="5", line_no="2", grams="200", sub_recipe_book_no="1",
             ingredient_text="White sauce"),
        line(dish_slug="y", book_no="6", ingredient_text="Chickpeas"),
        line(dish_slug="y", book_no="6", line_no="2", grams="", ingredient_text="Pepper"),
        line(dish_slug="y", recipe_source="lu_table1", grams="", ingredient_text="a, b"),
    ])
    assert arab.check_recipes(df, BOOK, SPLIT) == []


def test_check_recipes_finds_each_problem():
    df = pd.DataFrame([
        line(dish_slug="x", book_no="5", grams="?", ingredient_text="Lamb"),        # ? + grams
        line(dish_slug="x", book_no="5", line_no="2", grams="abc"),                 # grams
        line(dish_slug="x", book_no="5", line_no="3", sub_recipe_book_no="200"),    # not a book no
        line(dish_slug="x", book_no="5", line_no="4", checked_by=""),               # unchecked
        line(dish_slug="y", book_no="6"),
    ])
    problems = arab.check_recipes(df, BOOK, SPLIT)
    text = "\n".join(problems)
    assert "book recipe 1 has no lines" in text          # sub-recipe 1 missing
    assert "test dish y has no LU list" in text
    assert "'?' in grams" in text
    assert "grams 'abc' is not a positive number" in text
    assert "sub_recipe_book_no '200' is not a book number" in text
    assert "checked_by is empty" in text
    assert len(problems) == 7  # the two above + ? and its grams + abc + 200 + checked_by
