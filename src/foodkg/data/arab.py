"""The hand-made Arab-dish tables (data/manual/) and the labels they give.

    from foodkg.data import arab

    arab.dishes()                 # the 101 dishes + dish_id
    arab.split()                  # {"train": [71 slugs], "test": [30 slugs]}
    arab.published()              # arab_dish_nutrients.csv, numbers as float (empty = NaN)
    arab.label_values(calc)       # one row per dish: the 4 label values and their source
    arab.check_recipes(recipes)   # problems in the typed recipes (arab_recipes), [] if none

Labels follow label_source (docs/DATA_CONTRACTS.md §1, D2, D5, D9):
    test dishes (lu)          all four from the LU row; salt = sodium (mg) x 2.5 / 1000
    training dishes (aub_calc) fat from the book row with use = label (source aub);
                               saturated fat, sugars, salt from calc_values rows with
                               use = label (source calc)
LEAKAGE (rule 16): a book row with use = calculator_only (a test dish's book recipe) is never
read here, and a calc_values label row for a test dish is an error.

Each loader reads its file through foodkg.config.path by default; tests pass small frames.
Owner: Member 1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from foodkg import levels, schema
from foodkg.config import path

NUMERIC_COLUMNS = (
    "fat_g_100g", "saturated_fat_g_100g", "sugars_g_100g", "sodium_mg_100g", "water_g_100g",
)
# The basic components (white sauce, stuffing, pie dough): out of scope as dishes, but other
# recipes use them as sub-recipes, so their lines must be typed (docs/DATA_CONTRACTS.md §1).
SUB_RECIPE_BOOK_NOS = ("1", "61", "92")
RECIPE_SOURCES = ("aub_book", "lu_table1")


def _read_csv(file: Path) -> pd.DataFrame:
    return pd.read_csv(file, dtype=str, keep_default_na=False, encoding="utf-8")


def dishes(file: Path | None = None) -> pd.DataFrame:
    """arab_dishes.csv (all text) plus a dish_id column (schema.dish_id)."""
    df = _read_csv(file or path("arab_dishes"))
    df["dish_id"] = [schema.dish_id(s) for s in df["dish_slug"]]
    return df


def book(file: Path | None = None) -> pd.DataFrame:
    """book_dishes.csv (all text): the AUB book's 104 dishes and the decision for each."""
    return _read_csv(file or path("book_dishes"))


def split(file: Path | None = None) -> dict[str, list[str]]:
    """{"train": [...], "test": [...]} slugs from split.json."""
    data = json.loads((file or path("split")).read_text(encoding="utf-8"))
    return {"train": list(data["train"]), "test": list(data["test"])}


def published(file: Path | None = None) -> pd.DataFrame:
    """arab_dish_nutrients.csv: text columns as text, the numbers as float (empty = NaN)."""
    df = _read_csv(file or path("arab_dish_nutrients"))
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col].where(df[col] != ""), errors="raise").astype(float)
    return df


def _num(value) -> float:
    """A value as float; '' / None / NaN -> NaN."""
    if value is None or value == "":
        return math.nan
    return float(value)


def label_values(
    calc_values: pd.DataFrame | None,
    nutrients: pd.DataFrame | None = None,
    splits: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """One row per Arab dish: dish_slug, dish_id, split, and for each of levels.NUTRIENTS its
    value per 100 g (g; salt from sodium) and ``<nutrient>_source`` (lu / aub / calc, or "" when
    there is no value).

    Test dishes: the LU row. Training dishes: fat from the book row with use = label; the other
    three from calc_values rows with use = label (NaN if calc_values is None). Never reads a
    calculator_only row; raises ValueError if calc_values has a label row for a test dish.
    """
    nutrients = published() if nutrients is None else nutrients
    splits = split() if splits is None else splits
    test, train = set(splits["test"]), set(splits["train"])
    labels = nutrients[nutrients["use"] == "label"]  # calculator_only rows never pass here
    by_key = {(r["dish_slug"], r["source"]): r for r in labels.to_dict("records")}

    calc_rows: dict[str, dict] = {}
    if calc_values is not None:
        for r in calc_values[calc_values["use"] == "label"].to_dict("records"):
            slug = r["dish_slug"]
            if slug in test:
                raise ValueError(f"calc_values has a label row for test dish {slug!r} (rule 16)")
            if slug not in train:
                raise ValueError(f"calc_values has a label row for unknown dish {slug!r}")
            if slug in calc_rows:
                raise ValueError(f"calc_values has two label rows for {slug!r}")
            calc_rows[slug] = r

    out = []
    for slug in list(splits["test"]) + list(splits["train"]):
        row = {"dish_slug": slug, "dish_id": schema.dish_id(slug)}
        values: dict[str, tuple[float, str]] = {}
        if slug in test:
            row["split"] = "test"
            lu = by_key.get((slug, "lu"))
            if lu is None:
                raise ValueError(f"test dish {slug!r} has no LU label row")
            values["fat"] = (_num(lu["fat_g_100g"]), "lu")
            values["saturated_fat"] = (_num(lu["saturated_fat_g_100g"]), "lu")
            values["sugars"] = (_num(lu["sugars_g_100g"]), "lu")
            salt = levels.sodium_mg_to_salt_g(_num(lu["sodium_mg_100g"]))
            values["salt"] = (math.nan if salt is None else salt, "lu")
        else:
            row["split"] = "train"
            aub = by_key.get((slug, "aub"))
            if aub is None:
                raise ValueError(f"training dish {slug!r} has no book row with use = label")
            values["fat"] = (_num(aub["fat_g_100g"]), "aub")
            calc = calc_rows.get(slug, {})
            for n in ("saturated_fat", "sugars", "salt"):
                values[n] = (_num(calc.get(n)), "calc")
        for n in levels.NUTRIENTS:
            value, source = values[n]
            row[n] = value
            row[f"{n}_source"] = "" if math.isnan(value) else source
        out.append(row)
    return pd.DataFrame(out)


def check_recipes(
    arab_recipes: pd.DataFrame,
    book_rows: pd.DataFrame | None = None,
    splits: dict[str, list[str]] | None = None,
) -> list[str]:
    """Problems in the typed recipes (raw/arab_recipes.csv, read with dtype=str); [] = ready.

    Reports: a train / test_recipe book dish (and the sub-recipes 1, 61, 92) without lines; a
    test dish without its LU list; '?' in any cell; grams typed on a book line that are not a
    positive number (empty grams are allowed: the book prints no amount); sub_recipe_book_no
    that is not a book number; an empty checked_by; an unknown
    recipe_source.
    """
    book_rows = book() if book_rows is None else book_rows
    splits = split() if splits is None else splits
    df = arab_recipes.fillna("").astype(str)
    problems: list[str] = []

    def where(i: int) -> str:
        r = df.iloc[i]
        recipe = r["book_no"] or r["dish_slug"]
        return f"row {i + 2} ({r['recipe_source']} {recipe} line {r['line_no']})"

    book_nos = set(book_rows["book_no"])
    needed = set(book_rows.loc[book_rows["decision"].isin(["train", "test_recipe"]), "book_no"])
    needed |= set(SUB_RECIPE_BOOK_NOS) & book_nos
    book_lines = df[df["recipe_source"] == "aub_book"]
    typed = set(book_lines["book_no"].str.strip())
    for no in sorted(needed - typed, key=int):
        problems.append(f"book recipe {no} has no lines")
    lu_lines = df[df["recipe_source"] == "lu_table1"]
    for slug in splits["test"]:
        if slug not in set(lu_lines["dish_slug"]):
            problems.append(f"test dish {slug} has no LU list")

    for i, r in enumerate(df.to_dict("records")):
        if r["recipe_source"] not in RECIPE_SOURCES:
            problems.append(f"{where(i)}: unknown recipe_source {r['recipe_source']!r}")
        cells = [c for c, v in r.items() if "?" in v]
        if cells:
            problems.append(f"{where(i)}: '?' in {', '.join(cells)}")
        # Empty grams = the book prints no amount ("Pepper", "Bay leaf (one-half)"): the line is
        # kept for extraction and skipped by the calculator. A typed amount must be a number.
        if r["recipe_source"] == "aub_book" and r["grams"].strip():
            try:
                ok = float(r["grams"]) > 0
            except ValueError:
                ok = False
            if not ok:
                problems.append(f"{where(i)}: grams {r['grams']!r} is not a positive number")
        sub = r.get("sub_recipe_book_no", "").strip()
        if sub and sub not in book_nos:
            problems.append(f"{where(i)}: sub_recipe_book_no {sub!r} is not a book number")
        if not r.get("checked_by", "").strip():
            problems.append(f"{where(i)}: checked_by is empty")
    return problems
