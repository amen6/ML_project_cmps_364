"""01: Write usda_foods.csv from the USDA FoodData Central SR Legacy download.

Owner: Member 2. Due: Gate 1 (early week 1: Member 1's USDA linking reads it).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    usda_raw_dir   (SR Legacy CSV download, unzipped)
Outputs:
    usda_foods     one row per SR Legacy food: fdc_id, description, fat, saturated_fat, sugars,
    salt (per 100 g)
Notes:
  * Salt = sodium x 2.5 (foodkg.levels.sodium_to_salt).
  * Keep every SR Legacy food, not only the ones we use: linking needs the full list.

Run from the repository root:
    python scripts/01_prepare_usda.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"01_prepare_usda is not written yet: {args}")


if __name__ == "__main__":
    main()
