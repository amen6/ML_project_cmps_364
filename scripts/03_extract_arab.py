"""03: LLM extraction of Arab-dish ingredients (with evidence quotes) and linking to USDA.

Owner: Member 1. Due: Gate 1 (Sat Nov 28), then FROZEN: no fixing triples by hand.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_recipes   one row per ingredient line: book recipes (with grams) and LU Table 1 lists
    arab_dishes, book_dishes
    usda_foods
    configs/llm.yaml (through foodkg.llm)
Outputs:
    arab_extracted   one JSON line per recipe: mentions with line_no, grams, evidence quote
    usda_links       one row per mention: top-5 candidate NDB numbers, chosen ndb, link_score
Notes:
  * Two kinds of input (docs/DATA_CONTRACTS.md §3): book lines are already one ingredient per
    line with grams, so the LLM only names and links each line (keep line_no, the calculator
    joins on it); an LU list is free text, so the LLM also splits it into mentions (no grams).
  * LU list conventions (DATA_CONTRACTS.md §3): every listed item counts, including stated
    accompaniments; "A and/or B" gives both; "optional X" gives X with optional=true; sub-recipes
    named in the book ("Basic stuffing") stay a sub-recipe reference, not a USDA link.
  * Linking: top 5 usda_foods rows by rapidfuzz + embedding similarity, the LLM picks one;
    save ndb and link_score. Try the prompt on 5 recipes, fix it, then run on all.
  * Extraction runs on ALL 101 dishes (test dishes too: the graph needs their ingredients).
  * Freeze after gate 1 (docs/LEAKAGE.md rule 13). Calculator-only fixes go to
    calc_link_overrides.csv, never into these files (rule 18).

Run from the repository root:
    python scripts/03_extract_arab.py --limit 5     # prompt testing
    python scripts/03_extract_arab.py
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
