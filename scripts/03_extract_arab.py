"""03: LLM extraction of Arab recipe ingredients (with evidence quotes) and linking to USDA SR
    Legacy.

Owner: Member 1. Due: Gate 1 (then FROZEN: no fixing triples by hand).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_recipes   (typed recipes)
    arab_dishes
    usda_foods
    configs/llm.yaml (through foodkg.llm)
Outputs:
    arab_extracted   one JSON line per recipe: ingredient, quantity, unit, grams, evidence quote
    usda_links       one row per ingredient mention: top-5 candidates, chosen fdc_id, link_score
Notes:
  * Try the prompt on 5 recipes, fix it, then run on all.
  * Linking: top 5 SR Legacy foods by rapidfuzz + embedding similarity, the LLM picks one.

Run from the repository root:
    python scripts/03_extract_arab.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N recipes (prompt testing)"
    )
    args = parser.parse_args()
    raise NotImplementedError(f"03_extract_arab is not written yet: {args}")


if __name__ == "__main__":
    main()
