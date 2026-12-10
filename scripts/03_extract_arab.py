"""03: LLM extraction of Arab-dish ingredients (with evidence quotes) and linking to USDA.

Owner: Member 1. Due: Gate 1, then FROZEN: no fixing triples by hand (LEAKAGE rule 13).
Logic: foodkg.extraction.extract (J13), foodkg.extraction.usda_link (J14). Tests:
tests/test_extract.py, tests/test_usda_link.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_recipes   one row per ingredient line: book recipes (with grams) and LU Table 1 lists
    arab_dishes, book_dishes   (dish names for the prompts)
    usda_foods                 (the linking step)
    configs/llm.yaml (through foodkg.llm: Qwen2.5-7B-Instruct 4-bit, temperature 0, disk cache)
Outputs:
    arab_extracted   one JSON line per recipe (124): mentions with line_no, grams, evidence quote
    usda_links       one row per mention: top-5 candidate NDB numbers, chosen ndb, link_score
Notes:
  * Book lines are one ingredient each: the LLM only names each line's food; line_no and grams
    come from the sheet; a sub-recipe line ("Cooked rice (9)") is built in code, not sent to the
    LLM and not linked. LU lists are split by the LLM following DATA_CONTRACTS §3.
  * A record with problems is retried once with the problems listed, then kept as it is
    (logged as KEPT WITH PROBLEMS). Never fix the output by hand: M1 must find the errors.
  * Linking: top 10 by rapidfuzz WRatio + top 10 by e5 embedding cosine, best 5 by the mean
    of the two scores, the LLM picks one (or 0); an exact description match skips the LLM.
  * Extraction runs on all 124 recipes (the 30 test dishes' LU lists too: the graph needs them).
  * First checks the sheet with foodkg.data.arab.check_recipes and stops on any problem;
    --ignore-unchecked lets it run when the only problem left is an empty checked_by.
  * --limit N extracts the first N recipes and PRINTS them (nothing written): prompt testing.
  * Refuses to overwrite an existing output without --overwrite (extraction is frozen).

Run from the repository root (GPU; Colab cells in notebooks/jad_data.ipynb):
    python scripts/03_extract_arab.py --limit 5            # prompt testing, prints 5 records
    python scripts/03_extract_arab.py --step extract       # all 124 -> arab_extracted
    python scripts/03_extract_arab.py --step link          # -> usda_links
    python scripts/03_extract_arab.py --spot-check 20 --out spot_check.csv   # J14 check
    python scripts/03_extract_arab.py --linked-foods-out linked_foods.csv    # rows for J18
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.data import arab
from foodkg.extraction import extract, usda_link


def names() -> dict[str, str]:
    """Prompt context: book:<no> -> the book's English name, lu:<slug> -> the dish's name."""
    out = {f"book:{r['book_no']}": r["name_en"] for r in arab.book().to_dict("records")}
    for r in arab.dishes().to_dict("records"):
        out[f"lu:{r['dish_slug']}"] = r["name_en"]
    return out


def read_sheet(ignore_unchecked: bool) -> pd.DataFrame:
    sheet = pd.read_csv(path("arab_recipes"), dtype=str, keep_default_na=False, encoding="utf-8")
    found = arab.check_recipes(sheet)
    unchecked = [p for p in found if "checked_by is empty" in p]
    other = [p for p in found if "checked_by is empty" not in p]
    print(f"arab_recipes: {len(sheet)} rows; check_recipes: {len(other)} problems, "
          f"{len(unchecked)} rows without checked_by")
    for p in other[:30]:
        print("  " + p)
    if other or (unchecked and not ignore_unchecked):
        raise SystemExit("arab_recipes is not final (J12): fix the sheet, export it again "
                         "(or --ignore-unchecked if only checked_by is missing)")
    return sheet


def step_extract(args) -> None:
    out = path("arab_extracted", mkdir=True)
    if out.exists() and not args.overwrite and not args.limit:
        raise SystemExit(f"{out} exists and extraction is frozen; --overwrite to replace it")
    recipes = extract.recipes_from_sheet(read_sheet(args.ignore_unchecked), names())
    print(f"recipes: {len(recipes)} "
          f"({sum(r['recipe_source'] == 'aub_book' for r in recipes)} book, "
          f"{sum(r['recipe_source'] == 'lu_table1' for r in recipes)} LU)")
    records = extract.run(recipes, limit=args.limit)
    if args.limit:
        for rec in records:
            print(json.dumps(rec, ensure_ascii=False, indent=1))
        print(f"--limit {args.limit}: printed only, nothing written")
        return
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_ing = sum(len(r["ingredients"]) for r in records)
    empty = [r["recipe_id"] for r in records if not r["ingredients"]]
    print(f"wrote {out}: {len(records)} recipes, {n_ing} ingredient mentions; "
          f"recipes without ingredients: {empty or 'none'}")


def read_records() -> list[dict]:
    with open(path("arab_extracted"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def step_link(args) -> None:
    out = path("usda_links", mkdir=True)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists and extraction is frozen; --overwrite to replace it")
    records = read_records()
    foods = pd.read_csv(path("usda_foods"), encoding="utf-8")
    print(f"usda_foods: {len(foods)} rows; embedding every description once ...")
    links = usda_link.run(records, usda_link.Linker(foods), names())
    links.to_csv(out, index=False, encoding="utf-8")
    linked = links["ndb"].astype(str).str.strip() != ""
    print(f"wrote {out}: {len(links)} mentions, {int(linked.sum())} linked, "
          f"{int((~linked).sum())} unlinked; by method: "
          f"{links.loc[linked, 'method'].value_counts().to_dict()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", choices=["extract", "link", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None,
                        help="extract only the first N recipes and print them (prompt testing)")
    parser.add_argument("--ignore-unchecked", action="store_true",
                        help="run although some sheet rows have no checked_by")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing arab_extracted / usda_links (frozen!)")
    parser.add_argument("--spot-check", type=int, default=None,
                        help="write N random links for the by-eye check (J14) to --out")
    parser.add_argument("--linked-foods-out", default=None,
                        help="write every distinct linked NDB number (the rows of J18) here")
    parser.add_argument("--out", default=None, help="file for --spot-check")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.spot_check or args.linked_foods_out:
        links = pd.read_csv(path("usda_links"), dtype=str, keep_default_na=False)
        if args.spot_check:
            table = usda_link.spot_check(links, read_records(), n=args.spot_check,
                                         seed=args.seed)
            if args.out:
                table.to_csv(args.out, index=False, encoding="utf-8")
                print(f"wrote {args.out}: {len(table)} links")
            print(table.to_string())
        if args.linked_foods_out:
            lf = usda_link.linked_foods(links)
            lf.to_csv(args.linked_foods_out, index=False, encoding="utf-8")
            print(f"wrote {args.linked_foods_out}: {len(lf)} distinct linked foods")
        return
    if args.step in ("extract", "all"):
        step_extract(args)
    if args.step in ("link", "all") and not args.limit:
        step_link(args)


if __name__ == "__main__":
    main()
