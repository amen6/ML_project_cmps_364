"""01: Write usda_foods.csv: one row per USDA ingredient, keyed by NDB number, values per 100 g.

Owner: Member 2. Due: Thu Nov 26 (Member 1's USDA linking and the calculator read it).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    usda_raw_dir             FDC SR Legacy CSV download (April 2018), unzipped
    fndds_raw_dir            FDC FNDDS 2021-2023 CSV download (input_food.csv: codes used)
    fndds_ingredient_values  ARS FNDDS 2021-2023 "Ingredient Nutrient Values" file
Outputs:
    usda_foods   ndb, fdc_id, description, food_category, fat, saturated_fat, sugars, sodium_mg,
                 salt, water, value_source   (per 100 g; salt = sodium_mg x 2.5 / 1000)
Notes:
  * One row per NDB number (= FNDDS "ingredient code" = input_food.sr_code). Ingredient ids in
    the graph are ing:<ndb> (schema.ing_id; docs/DECISIONS.md D3).
  * Values: SR Legacy first (all 7,793 foods, so linking can pick any of them). Then (a) add every
    ingredient code FNDDS uses that SR Legacy lacks (Foundation Foods codes), with values from the
    ARS ingredient file, and (b) fill SR Legacy cells that are empty (often sugars) from the ARS
    file when it has the same code. value_source says which (foodkg.data.usda.VALUE_SOURCES).
  * Select nutrients by nutrient_nbr (foodkg.data.usda.NUTRIENTS) and print the FDC name and unit
    of each in the log, so a reviewer sees "Total lipid (fat), G" etc. once.
  * Empty stays empty: never write 0 for a value USDA does not report.
  * Log: row counts per value_source; how many FNDDS codes had no values anywhere (they are
    dropped from FNDDS ingredient lists by script 02).

Run from the repository root:
    python scripts/01_prepare_usda.py
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and docs/DATASETS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"01_prepare_usda is not written yet: {args}")


if __name__ == "__main__":
    main()
