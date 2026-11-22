"""02: Write r1m_dishes.parquet from the Recipe1M+ nutrition subset (RecipeNLG stand-in until
    access arrives).

Owner: Member 2. Due: Gate 1.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    recipe1m_raw_dir   (Recipe1M+ nutrition file)
    recipenlg_raw_dir  (stand-in only)
    usda_foods
Outputs:
    r1m_dishes   one row per recipe: recipe_id, title, ingredient fdc_ids, 4 levels from
    fsa_lights_per100g
Notes:
  * Levels come from fsa_lights_per100g (foodkg.levels.FSA_LIGHT_TO_LEVEL); spot-check 20 recipes
    with levels.level_of.
  * Map ingredient descriptions to SR Legacy fdc_ids by exact description match; log every miss.
  * LEAKAGE: keep only ingredient ids. Never keep per-ingredient weights or nutrient values: M1
    must not see them.
  * RecipeNLG stand-in: at most 1 day of work, only so the code runs. Its levels are never reported.

Run from the repository root:
    python scripts/02_prepare_recipes.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", choices=["recipe1m", "recipenlg"], default="recipe1m")
    parser.add_argument("--sample", type=int, default=None, help="keep N recipes (GPU time)")
    args = parser.parse_args()
    raise NotImplementedError(f"02_prepare_recipes is not written yet: {args}")


if __name__ == "__main__":
    main()
