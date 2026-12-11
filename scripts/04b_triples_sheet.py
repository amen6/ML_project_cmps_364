"""04b: The 200 extracted triples to label (J21), their import, and M1's replacements (J27).

Owner: Member 1. Logic: foodkg.extraction.quality. Tests: tests/test_quality.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges (graph v0, through foodkg.graph.io.load_graph), usda_links
    triples_labeled, m1_errors_json (the replacements only)
Outputs:
    --out FILE         the rows of the sheet "P12 triples": 200 random Arab contains edges with
                       source llm (seed 42), the dish and USDA names, the mention and evidence, 50
                       rows marked double_label, empty label columns
    --double-out FILE  those 50 rows alone, for the second labeler's own sheet: no label of the
                       first labeler is in it (a hidden column can be shown again, so a second
                       file, not a hidden column)
    --first FILE [--second FILE]
                       the exports of the two sheets -> triples_labeled. Writes nothing while
                       check_labeled finds a problem
    --check FILE       checks a labeled file (columns, labels, error types) and prints the summary
                       (precision, error types, by split, agreement) that script 12 turns into a
                       table
    --replacements-out FILE
                       the sheet "P12 replacements": the wrong triples M1 replaced (Member 2's
                       G16), to mark right / wrong against the recipe
    --replacements-check FILE
                       the marked export: prints how many are right (Member 2's "fixed")
Notes:
  * Sample only after the extraction is frozen (graph v0 built from the final 03 outputs).
  * Labels and marks come from a person who reads the recipe text and the evidence. Nobody labels
    data for a model they train (LEAKAGE rule 12): not Member 2.

Run from the repository root:
    python scripts/04b_triples_sheet.py --out /content/triples_sheet.csv \\
        --double-out /content/triples_double.csv
    python scripts/04b_triples_sheet.py --first first.csv --second second.csv
    python scripts/04b_triples_sheet.py --check data/test/triples_labeled.csv
"""

import argparse
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.extraction import quality
from foodkg.graph.io import load_graph


def _read(file) -> pd.DataFrame:
    return pd.read_csv(file, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def make_sheet(seed: int) -> pd.DataFrame:
    g = load_graph("v0")
    sample = quality.sample_triples(g.edges, n=200, seed=seed)
    return quality.triples_sheet(sample, g.nodes.reset_index(), _read(path("usda_links")),
                                 seed=seed)


def report(labeled: pd.DataFrame, name) -> bool:
    """Print the problems, or the summary if there are none (then True)."""
    problems = quality.check_labeled(labeled)
    for p in problems[:40]:
        print("  " + p)
    print(f"{name}: {len(labeled)} rows, {len(problems)} problems")
    if not problems:
        print(json.dumps(quality.summarize(labeled), indent=1))
    return not problems


def removed_wrong() -> list[dict]:
    """The caught wrong triples with M1's replacements, from Member 2's results."""
    entries = [e for e in json.loads(path("m1_errors_json").read_text(encoding="utf-8"))
               if e["eval"] == "repair_triples_labeled"]
    if len(entries) != 1:
        raise SystemExit("m1_errors.json has no repair_triples_labeled entry yet: Jouni runs 07 "
                         "once triples_labeled is merged (G16)")
    return entries[0]["removed_wrong"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (playbook: 42)")
    parser.add_argument("--out", default=None, help="write the sheet rows here (CSV)")
    parser.add_argument("--double-out", default=None,
                        help="write the 50 rows of the second labeler here (CSV)")
    parser.add_argument("--first", default=None, help="the labeled export of all rows")
    parser.add_argument("--second", default=None, help="the second labeler's export (with --first)")
    parser.add_argument("--check", default=None, help="check this labeled CSV and summarize")
    parser.add_argument("--replacements-out", default=None,
                        help="write M1's replacements to mark here (CSV)")
    parser.add_argument("--replacements-check", default=None, help="count this marked CSV")
    args = parser.parse_args()
    if args.second and not args.first:
        parser.error("--second goes with --first")
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.out or args.double_out or args.first:
        sheet = make_sheet(args.seed)
    if args.out:
        sheet.to_csv(args.out, index=False, encoding="utf-8")
        print(f"wrote {args.out}: {len(sheet)} triples "
              f"({(sheet['double_label'] == 'yes').sum()} marked double_label); "
              f"{sheet['head'].nunique()} dishes")
    if args.double_out:
        double = quality.double_sheet(sheet)
        double.to_csv(args.double_out, index=False, encoding="utf-8")
        print(f"wrote {args.double_out}: {len(double)} triples for the second labeler")
    if args.first:
        labeled = quality.import_labels(sheet, _read(args.first),
                                        _read(args.second) if args.second else None)
        if not report(labeled, args.first):
            raise SystemExit("nothing written: fix these rows in the sheet and export it again")
        file = path("triples_labeled", mkdir=True)
        labeled.to_csv(file, index=False, encoding="utf-8", lineterminator="\n")
        print(f"wrote {file}: {len(labeled)} rows")
    if args.check:
        report(_read(args.check), args.check)
    if args.replacements_out:
        caught = removed_wrong()
        out = quality.replacements_sheet(caught, load_graph("v0").nodes,
                                         _read(path("triples_labeled")))
        out.to_csv(args.replacements_out, index=False, encoding="utf-8")
        print(f"wrote {args.replacements_out}: {len(out)} replacements to mark "
              f"({len(caught)} wrong triples caught)")
    if args.replacements_check:
        caught = removed_wrong()
        n = quality.count_fixed(_read(args.replacements_check), caught)
        print(f"fixed: {n} of {len(caught)} caught (tell Jouni: \"fixed\" in m1_errors.json)")


if __name__ == "__main__":
    main()
