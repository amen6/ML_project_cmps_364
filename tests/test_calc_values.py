"""calc_values wiring of script 03b (foodkg.data.calc): toy recipes, links and foods."""

import pandas as pd
import pytest

from foodkg.data import calc

COLS = ["dish_slug", "book_no", "recipe_source", "recipe_ref", "line_no", "grams",
        "ingredient_text", "sub_recipe_book_no", "typed_by", "checked_by"]
OIL, WATER, RICE, LAMB = 1, 2, 3, 4  # invented NDB numbers


def line(slug, no, ln, grams, text, sub=""):
    return [slug, no, "aub_book", f"AUB 1970 Sec. IVa no. {no}", str(ln), grams, text, sub,
            "claude", "M1"]


def recipes():
    return pd.DataFrame([
        line("", "61", 1, "200", "Rice"), line("", "61", 2, "100", "Lamb, ground"),
        line("tr", "10", 1, "500", "Water"), line("tr", "10", 2, "100", "Oil"),
        line("tr", "10", 3, "300", "Basic stuffing", "61"), line("tr", "10", 4, "", "Pepper"),
        line("te", "20", 1, "800", "Water"), line("te", "20", 2, "200", "Mystery leaves"),
        ["te", "", "lu_table1", "F1000", "1", "", "water, oil", "", "M1", "M3"],
    ], columns=COLS)


def links():
    rows = [("book:61", 1, RICE), ("book:61", 2, LAMB), ("book:10", 1, WATER),
            ("book:10", 2, RICE), ("book:20", 1, WATER), ("book:20", 2, ""),
            ("lu:te", 1, OIL)]
    return pd.DataFrame([{"recipe_id": r, "line_no": str(n), "mention": "m", "ndb": str(d)}
                         for r, n, d in rows])


def overrides():
    # line 2 of book 10 says "Oil" but the LLM linked rice: the calculator uses oil
    return pd.DataFrame([{"dish_slug": "tr", "book_no": "10", "line_no": "2",
                          "ingredient_text": "Oil", "ndb": str(OIL), "reason": "linked rice",
                          "checked_by": "M1"}])


def foods():
    return pd.DataFrame([
        {"ndb": OIL, "fat": 100.0, "saturated_fat": 14.0, "sugars": 0.0, "sodium_mg": 0.0,
         "water": 0.0},
        {"ndb": WATER, "fat": 0.0, "saturated_fat": 0.0, "sugars": 0.0, "sodium_mg": 4.0,
         "water": 100.0},
        {"ndb": RICE, "fat": 1.0, "saturated_fat": 0.2, "sugars": None, "sodium_mg": 5.0,
         "water": 10.0},
        {"ndb": LAMB, "fat": 20.0, "saturated_fat": 9.0, "sugars": 0.0, "sodium_mg": 60.0,
         "water": 60.0},
    ])


def nutrients():
    return pd.DataFrame([
        {"dish_slug": "tr", "source": "aub", "use": "label", "fat_g_100g": 13.0,
         "water_g_100g": 70.0},
        {"dish_slug": "te", "source": "aub", "use": "calculator_only", "fat_g_100g": 9.0,
         "water_g_100g": 80.0},
        {"dish_slug": "te", "source": "lu", "use": "label", "fat_g_100g": 2.0,
         "water_g_100g": None},
    ])


def book():
    return pd.DataFrame([
        {"book_no": "61", "decision": "excluded_scope", "dish_slug": ""},
        {"book_no": "10", "decision": "train", "dish_slug": "tr"},
        {"book_no": "20", "decision": "test_recipe", "dish_slug": "te"},
    ])


SPLITS = {"train": ["tr"], "test": ["te"]}


def run():
    return calc.calc_values(recipes(), links(), overrides(), foods(), nutrients(), book(),
                            SPLITS).set_index("dish_slug")


def test_rows_and_use():
    cv = run()
    assert list(cv.reset_index().columns) == list(calc.CALC_VALUES_COLUMNS)
    assert cv.loc["tr", "use"] == "label" and cv.loc["te", "use"] == "calculator_only"
    assert set(cv.index) == {"tr", "te"}          # sub-recipe 61 is not a calc_values row
    assert cv.loc["tr", "n_lines"] == 4 and cv.loc["tr", "fat_book"] == 13.0


def test_override_sub_recipe_and_no_grams_line():
    cv = run()
    # book 10: 500 water + 100 oil (override) + 300 of stuffing 61 (200 rice : 100 lamb)
    assert cv.loc["tr", "raw_g"] == 900
    grams = {WATER: 500, OIL: 100, RICE: 200, LAMB: 100}
    fat = sum(g * f for g, f in zip(grams.values(), [0, 100, 1, 20], strict=True)) / 100
    water = sum(g * w for g, w in zip(grams.values(), [100, 0, 10, 60], strict=True)) / 100
    cooked = (900 - water) / 0.30
    assert cv.loc["tr", "cooked_g"] == pytest.approx(cooked, abs=1e-3)
    assert cv.loc["tr", "fat"] == pytest.approx(fat / cooked * 100, abs=1e-3)
    assert cv.loc["tr", "sugars"] is None or pd.isna(cv.loc["tr", "sugars"])  # rice: 22% missing
    assert "no grams: line 4 (Pepper)" in cv.loc["tr", "missing_note"]
    assert "sugars empty" in cv.loc["tr", "missing_note"]


def test_unlinked_line_counts_as_missing():
    cv = run()
    # book 20: 200 g of 1000 g unlinked -> 20% without any value -> water unknown -> all empty
    assert pd.isna(cv.loc["te", "fat"]) and pd.isna(cv.loc["te", "cooked_g"])
    assert "unlinked: line 2 (Mystery leaves, 200 g)" in cv.loc["te", "missing_note"]
    assert pd.isna(cv.loc["te", "fat_check"]) or cv.loc["te", "fat_check"] is None


def test_overrides_only_change_book_lines_of_the_calculator():
    links_map = calc.book_links(links(), overrides())
    assert links_map[("10", 2)] == (OIL, "override")
    assert links_map[("10", 1)] == (WATER, "link")
    assert ("te", 1) not in links_map            # LU links are never calculator inputs


def test_decision_must_agree_with_the_split():
    with pytest.raises(ValueError, match="disagrees with split"):
        calc.calc_values(recipes(), links(), overrides(), foods(), nutrients(), book(),
                         {"train": [], "test": ["tr", "te"]})


def test_fat_check_report_lists_the_lines_of_failing_dishes():
    cv = run().reset_index()
    cv.loc[cv["dish_slug"] == "tr", "fat_check"] = False
    report = calc.fat_check_report(cv, recipes(), links(), overrides(), foods())
    assert list(report["line_no"]) == [1, 2, 3, 4]
    oil = report[report["line_no"] == 2].iloc[0]
    assert oil["how"] == "override" and oil["fat_g_brought"] == 100.0
