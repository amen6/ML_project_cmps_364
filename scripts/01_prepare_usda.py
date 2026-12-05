"""01: Write usda_foods.csv: one row per USDA ingredient, keyed by NDB number, values per 100 g.

Owner: Member 1. Due: Thu Nov 26 (the USDA linking and the calculator read it).
Logic: foodkg.data.usda (read_sr_legacy, read_ars_ingredient_values, fndds_ingredient_codes,
build_usda_foods). Tests: tests/test_usda.py.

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
  * If the FNDDS or ARS download is not on Drive yet, it writes SR Legacy alone
    (value_source = sr_legacy) and says so; run it again when they land (playbook J4 fallback).
  * Select nutrients by nutrient_nbr (foodkg.data.usda.NUTRIENTS) and print the FDC name and unit
    of each in the log, so a reviewer sees "Total lipid (fat), G" etc. once.
  * Empty stays empty: never write 0 for a value USDA does not report.
  * Log: row counts per value_source; how many FNDDS codes had no values anywhere (they are
    dropped from FNDDS ingredient lists by script 02).

Run from the repository root:
    python scripts/01_prepare_usda.py
Check: about 7,793 sr_legacy rows plus a few hundred fndds_ingredient; ndb unique.
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and docs/DATASETS.md.
"""

import argparse
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.data import usda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    sr = usda.read_sr_legacy(path("usda_raw_dir"))
    print(f"SR Legacy: {len(sr)} foods")

    fndds_dir, ars_file = path("fndds_raw_dir"), path("fndds_ingredient_values")
    if fndds_dir.exists() and ars_file.exists():
        ars = usda.read_ars_ingredient_values(ars_file)
        codes = usda.fndds_ingredient_codes(fndds_dir)
        print(f"ARS ingredient values: {len(ars)} codes; FNDDS uses {len(codes)} NDB codes")
    else:
        print(f"WARNING: FNDDS ({fndds_dir}) or ARS ({ars_file}) missing: SR Legacy alone. "
              "Run this script again when both are on Drive.")
        ars = pd.DataFrame(columns=["ndb", "description", *usda.VALUE_COLUMNS])
        codes = set()

    foods = usda.build_usda_foods(sr, ars, codes)
    no_values = sorted(codes - set(foods["ndb"]))
    out = path("usda_foods", mkdir=True)
    foods.to_csv(out, index=False, encoding="utf-8")

    print(f"wrote {out}: {len(foods)} rows")
    for source, n in foods["value_source"].value_counts().items():
        print(f"  {source}: {n}")
    for col in usda.VALUE_COLUMNS:
        print(f"  {col}: {foods[col].isna().sum()} empty")
    print(f"FNDDS codes with no values anywhere (script 02 drops them): {len(no_values)}"
          + (f", e.g. {no_values[:10]}" if no_values else ""))


if __name__ == "__main__":
    main()
