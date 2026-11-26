"""02: Write fndds_dishes.parquet: USDA FNDDS 2021-2023 foods as M1's large labeled dish set.

Owner: Member 2. Due: Fri Nov 27 (Gate 1 at the latest, Sun Nov 29).
Status: STUB. Replace the body of main(); keep the docstring up to date.
(The file keeps its old name; it prepared Recipe1M+ before the data plan of Nov 25.)

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    fndds_raw_dir   FDC FNDDS 2021-2023 CSV: food.csv, survey_fndds_food.csv, input_food.csv,
                    food_nutrient.csv, nutrient.csv, wweia_food_category.csv
    usda_foods      (which ingredient codes have values)
    aliases, arab_dishes  (to drop FNDDS foods that are Arab dishes)
    configs/m1.yaml (split_seed, fndds_val_fraction, fndds_test_fraction, fndds_min_ingredients)
Outputs:
    fndds_dishes    one row per kept food: food_code, fdc_id, description, wweia_category,
                    ingredient_ndbs (list of int), n_dropped_ingredients, fat_level,
                    saturated_fat_level, sugars_level, salt_level, split (train/val/test)
    fndds_excluded  one row per dropped food: food_code, description, reason, detail
Notes:
  * Labels: the food's own FNDDS values per 100 g (food_nutrient; nutrient numbers in
    foodkg.data.usda.NUTRIENTS) through foodkg.levels.level_of; salt = sodium x 2.5.
  * Ingredients: input_food.sr_code of each food. A code that is itself an FNDDS food code
    (8 digits, "as ingredient" codes) is expanded into its own ingredients
    (foodkg.data.calc.expand; only the keys are kept). Drop single-nutrient / nutrient-composite
    codes and codes with no usda_foods row; count them in n_dropped_ingredients and the log.
  * Drop, with a reason in fndds_excluded: beverages (WWEIA beverage, milk-drink, juice, alcohol
    and water categories: the UK cutoffs we use are for foods, drinks have their own); foods
    with fewer than fndds_min_ingredients ingredients after expansion (not dishes);
    and arab_dish_match: any food whose description contains an English or translit alias of
    ANY Arab dish as whole words (hummus, falafel, tabbouleh, stuffed grape leaves, ...).
    The arab_dish_match list is checked by Members 1 and 2 once and pasted in the PR.
  * LEAKAGE (docs/LEAKAGE.md rules 10, 15): keep ingredient ids and the 4 levels only. Never keep
    ingredient gram weights or the food's nutrient values as columns: M1 must not see them.
  * Split: train/val/test by food code with split_seed (80/10/10). The test 10% is never used
    for training or tuning (rule 19). Print level counts per split and nutrient.
  * Sanity: 5,432 foods and beverages, 605 beverages in the release (foodkg.data.usda).

Run from the repository root:
    python scripts/02_prepare_recipes.py
Details: scripts/README.md, docs/DATA_CONTRACTS.md §4 and docs/DATASETS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sample", type=int, default=None, help="keep N training foods (GPU time; see m1.yaml)"
    )
    args = parser.parse_args()
    raise NotImplementedError(f"02_prepare_recipes is not written yet: {args}")


if __name__ == "__main__":
    main()
