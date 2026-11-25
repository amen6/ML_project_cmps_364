"""03b: Recipe calculator: per-100 g values of every AUB-book recipe (labels + a baseline).

Owner: Member 2. Due: Gate 1 (Sat Nov 28) for labels; the baseline numbers by Gate 2.
Status: STUB. The calculation itself is written and tested (foodkg.data.calc); wire it here.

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
    sauce) into their raw ingredients; per_100g applies the dry-matter water correction with
    the book's water for that dish and the 5% missing-value rule.
  * Training labels (use = label, the 71 training dishes): fat = the book's printed fat;
    saturated fat, sugars, salt = these calculated values (edges with source calc).
  * Baseline (use = calculator_only, the 20 test dishes with a book recipe): all four
    calculated values, compared with the LU measurements (RQ1 "USDA calculator" row).
    LEAKAGE (docs/LEAKAGE.md rule 16): these rows never become labels or graph edges.
  * fat_check False -> list the dish in the log; Member 1 checks its links and either adds a
    row to calc_link_overrides.csv or writes why the book differs (docs/DECISIONS.md D9, D10).
  * Print how many labels are missing per nutrient and why.

Run from the repository root:
    python scripts/03b_calc_values.py
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and src/foodkg/data/calc.py.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"03b_calc_values is not written yet: {args}")


if __name__ == "__main__":
    main()
