"""02: Write fndds_dishes.parquet: USDA FNDDS 2021-2023 foods as M1's large labeled dish set.

Owner: Member 2. Logic: src/foodkg/data/fndds.py (its docstring lists the real column names).
(The file keeps its old name; it prepared Recipe1M+ before the data plan of Nov 25.)

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    fndds_raw_dir   FDC FNDDS 2021-2023 CSV: food.csv, survey_fndds_food.csv, input_food.csv,
                    food_nutrient.csv, nutrient.csv, wweia_food_category.csv
    usda_foods      (which ingredient codes have values; run 01 with the FNDDS + ARS files first)
    aliases, arab_dishes  (to drop FNDDS foods that are Arab dishes)
    configs/m1.yaml (split_seed, fndds_val_fraction, fndds_test_fraction, fndds_min_ingredients,
                    fndds_sample)
Outputs:
    fndds_dishes    one row per kept food: food_code, fdc_id, description, wweia_category,
                    ingredient_ndbs (list of int), n_dropped_ingredients, fat_level,
                    saturated_fat_level, sugars_level, salt_level (null = not reported),
                    split (train/val/test)
    fndds_excluded  one row per dropped food: food_code, description, reason, detail
Notes:
  * Labels: the food's own FNDDS values per 100 g (food_nutrient; nutrient numbers in
    foodkg.data.usda.NUTRIENTS) through foodkg.levels.level_of; salt = sodium x 2.5.
  * Ingredients: input_food.sr_code of each food. A code that is itself an FNDDS food code
    (8 digits, "as ingredient" codes) is expanded into its own ingredients
    (foodkg.data.calc.expand; only the keys are kept). Drop single-nutrient / nutrient-composite
    codes (999xxx) and codes with no usda_foods row; count them in n_dropped_ingredients.
  * Drop, with a reason in fndds_excluded (one reason per food, in this order): beverage (WWEIA
    categories in fndds.BEVERAGE_RANGES: milks and dairy drinks 1002-1008, 1202-1208,
    1402-1404, plant-based milk 1902, all beverages, alcohol and water 7002-7804, baby juice and
    water 9202-9204, infant formulas 9402-9406, human milk 9602: 605 foods, as in the FNDDS
    documentation); arab_dish_match: any food whose description contains an English or translit
    alias of ANY Arab dish as whole words (detail = the alias); few_ingredients: fewer than
    fndds_min_ingredients after expansion (not dishes).
    The arab_dish_match list is checked by Members 1 and 2 once and pasted in the PR.
  * LEAKAGE (docs/LEAKAGE.md rules 10, 15): keep ingredient ids and the 4 levels only. Never keep
    ingredient gram weights or the food's nutrient values as columns: M1 must not see them.
  * Split: train/val/test by food code with split_seed (80/10/10). The test 10% is never used
    for training or tuning (rule 19). Prints level counts per split and nutrient.
  * --sample N (or fndds_sample in m1.yaml) keeps N training foods; val and test stay whole.
  * Sanity: 5,432 foods and beverages, 605 beverages in the release (foodkg.data.usda).

Run from the repository root:
    python scripts/02_prepare_recipes.py
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and docs/DATASETS.md.
"""

import argparse
import random

import numpy as np
import pandas as pd

from foodkg.config import load_config, path
from foodkg.data import fndds, usda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sample", type=int, default=None, help="keep N training foods (GPU time; see m1.yaml)"
    )
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:  # torch is not needed here; seed it when installed (AGENTS.md rule 7)
        import torch

        torch.manual_seed(args.seed)
    except ImportError:
        pass

    cfg = load_config("m1")
    usda_foods = pd.read_csv(path("usda_foods"))
    sources = usda_foods["value_source"].value_counts().to_dict()
    print(f"usda_foods: {len(usda_foods)} rows {sources}")
    if set(sources) == {"sr_legacy"}:
        print("WARNING: usda_foods has SR Legacy rows only. Re-run 01 with the FNDDS + ARS files "
              "first, or many FNDDS ingredient codes are dropped.")
    aliases = pd.read_csv(path("aliases"), dtype=str, keep_default_na=False)
    arab_dishes = pd.read_csv(path("arab_dishes"), dtype=str, keep_default_na=False)

    dishes, excluded = fndds.build(path("fndds_raw_dir"), usda_foods, aliases, arab_dishes, cfg)
    n_read = len(dishes) + len(excluded)
    n_bev = int((excluded["reason"] == "beverage").sum())
    print(f"foods read: {n_read} (documentation: {usda.FNDDS_FOODS_AND_BEVERAGES})")
    print(f"beverages dropped: {n_bev} (documentation: {usda.FNDDS_BEVERAGES})")
    for reason, n in excluded["reason"].value_counts().items():
        print(f"  dropped {reason}: {n}")

    match = excluded[excluded["reason"] == "arab_dish_match"]
    print(f"arab_dish_match per alias ({len(match)} foods; review with Member 1):")
    for alias, group in match.groupby("detail"):
        examples = "; ".join(group["description"].head(3))
        print(f"  {alias!r}: {len(group)}  e.g. {examples}")

    sample = args.sample if args.sample is not None else cfg.get("fndds_sample")
    if sample:
        dishes = fndds.sample_train(dishes, int(sample), int(cfg["split_seed"]))
        print(f"sampled training foods down to {sample}")

    drops = dishes["n_dropped_ingredients"]
    print(f"kept: {len(dishes)} foods; ingredients per food: median "
          f"{dishes['ingredient_ndbs'].map(len).median():.0f}; foods with a dropped code: "
          f"{int((drops > 0).sum())} (codes dropped: {int(drops.sum())})")
    for split in fndds.SPLITS:
        part = dishes[dishes["split"] == split]
        print(f"{split}: {len(part)} foods")
        for col in fndds.LEVEL_COLUMNS:
            counts = part[col].value_counts(dropna=False).to_dict()
            print(f"  {col}: {counts}")

    out = path("fndds_dishes", mkdir=True)
    dishes.to_parquet(out, index=False)
    print(f"wrote {out}: {len(dishes)} rows")
    out = path("fndds_excluded", mkdir=True)
    excluded.to_csv(out, index=False, encoding="utf-8")
    print(f"wrote {out}: {len(excluded)} rows")


if __name__ == "__main__":
    main()
