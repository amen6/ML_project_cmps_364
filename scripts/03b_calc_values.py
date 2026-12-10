"""03b: Recipe calculator: per-100 g values of every AUB-book recipe (labels + a baseline).

Owner: Member 1 (Member 2 reports the baseline in RQ1). Due: Gate 1.
Logic: foodkg.data.calc (Line, expand, per_100g, fat_check; book_recipes, calc_values,
fat_check_report). Tests: tests/test_calc.py, tests/test_calc_values.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_recipes          book lines with grams (and sub-recipe references)
    usda_links            the ndb chosen for each book line (script 03)
    calc_link_overrides   human fixes for the calculator only (take precedence over usda_links)
    usda_foods
    arab_dish_nutrients   the book's water (cooked weight) and fat (the check)
    book_dishes, split
Outputs:
    calc_values   one row per book recipe used (decision train or test_recipe):
                  dish_slug, book_no, use (label / calculator_only), raw_g, cooked_g,
                  fat, saturated_fat, sugars, sodium_mg, salt (per 100 g), fat_book,
                  fat_check (True / False / empty), n_lines, missing_note
Notes:
  * foodkg.data.calc.expand turns sub-recipe lines (61 basic stuffing, 92 pie dough, 1 white
    sauce, 9 cooked rice) into their raw ingredients; per_100g applies the dry-matter water
    correction with the book's water for that dish and the 5% missing-value rule.
  * A line with no printed grams ("Pepper", "Bay leaf (one-half)") is skipped. A line with grams
    but no USDA food counts as an ingredient without values (it can trigger the 5% rule).
  * Training labels (use = label, the 71 training dishes): fat = the book's printed fat;
    saturated fat, sugars, salt = these calculated values (edges with source calc).
  * Baseline (use = calculator_only, the 20 test dishes with a book recipe): all four
    calculated values, compared with the LU measurements (RQ1 "USDA calculator" row).
    LEAKAGE (docs/LEAKAGE.md rule 16): these rows never become labels or graph edges.
  * fat_check False -> listed here, and every line of those dishes goes to --report-out:
    Member 1 checks the links and either adds a row to calc_link_overrides.csv (then runs 03b
    again) or writes why the book differs (docs/DECISIONS.md D9, D10; playbook J17).
  * Prints how many values are missing per nutrient and why (missing_note per dish).

Run from the repository root (CPU is enough):
    python scripts/03b_calc_values.py --report-out fat_check_report.csv
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and src/foodkg/data/calc.py.
"""

import argparse
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.data import arab, calc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-out", default=None,
                        help="write every line of the dishes whose fat_check is False here (J17)")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    text = {"dtype": str, "keep_default_na": False, "encoding": "utf-8"}
    recipes = pd.read_csv(path("arab_recipes"), **text)
    links = pd.read_csv(path("usda_links"), **text)
    overrides = pd.read_csv(path("calc_link_overrides"), **text)
    foods = pd.read_csv(path("usda_foods"), encoding="utf-8")
    print(f"arab_recipes {len(recipes)} rows, usda_links {len(links)}, "
          f"calc_link_overrides {len(overrides)}, usda_foods {len(foods)}")

    cv = calc.calc_values(recipes, links, overrides, foods, arab.published(), arab.book(),
                          arab.split())
    out = path("calc_values", mkdir=True)
    cv.to_csv(out, index=False, encoding="utf-8")
    print(f"wrote {out}: {len(cv)} rows {cv['use'].value_counts().to_dict()}")

    for use, part in cv.groupby("use"):
        missing = {n: int(part[n].isna().sum()) for n in ("fat", "saturated_fat", "sugars", "salt")}
        print(f"  {use}: values missing per nutrient {missing}")
    for r in cv[cv["missing_note"] != ""].itertuples():
        print(f"  {r.dish_slug} (book {r.book_no}): {r.missing_note}")

    checked = cv["fat_check"].dropna()
    bad = cv[cv["fat_check"].astype(str) == "False"]
    print(f"fat check: {int((checked.astype(str) == 'True').sum())} agree with the book, "
          f"{len(bad)} do not, {int(cv['fat_check'].isna().sum())} could not be checked")
    for r in bad.itertuples():
        print(f"  {r.dish_slug} (book {r.book_no}, {r.use}): calculated fat {r.fat} "
              f"vs book {r.fat_book}")
    if args.report_out:
        report = calc.fat_check_report(cv, recipes, links, overrides, foods)
        report.to_csv(args.report_out, index=False, encoding="utf-8")
        print(f"wrote {args.report_out}: {len(report)} lines of {len(bad)} dishes (J17)")


if __name__ == "__main__":
    main()
