"""04b: The 200 extracted triples to label (J21), and the check of the labeled file.

Owner: Member 1. Logic: foodkg.extraction.quality. Tests: tests/test_quality.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges (graph v0, through foodkg.graph.io.load_graph), usda_links
Outputs:
    --out FILE   the rows of the sheet "P12 triples": 200 random Arab contains edges with source
                 llm (seed 42), the dish and USDA names, the mention and evidence, 50 rows
                 marked double_label (Member 4 labels them blind), empty label columns
    --check FILE checks a labeled export (columns, labels, error types) and prints the summary
                 (precision, error types, by split) that script 12 turns into a table
Notes:
  * Sample only after the extraction is frozen (graph v0 built from the final 03 outputs).
  * The labeled file goes to data/test/triples_labeled.csv only after Member 1's blind answers
    are in (LEAKAGE rule 20); labels come from the recipe text and the evidence, by a person.

Run from the repository root:
    python scripts/04b_triples_sheet.py --out /content/drive/MyDrive/P12-data/triples_sheet.csv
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (playbook: 42)")
    parser.add_argument("--out", default=None, help="write the sheet rows here (CSV)")
    parser.add_argument("--check", default=None, help="check this labeled CSV and summarize")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.out:
        g = load_graph("v0")
        links = pd.read_csv(path("usda_links"), dtype=str, keep_default_na=False)
        sample = quality.sample_triples(g.edges, n=200, seed=args.seed)
        sheet = quality.triples_sheet(sample, g.nodes.reset_index(), links, seed=args.seed)
        sheet.to_csv(args.out, index=False, encoding="utf-8")
        print(f"wrote {args.out}: {len(sheet)} triples "
              f"({(sheet['double_label'] == 'yes').sum()} marked double_label); "
              f"{sheet['head'].nunique()} dishes")
    if args.check:
        labeled = pd.read_csv(args.check, dtype=str, keep_default_na=False)
        problems = quality.check_labeled(labeled)
        for p in problems[:40]:
            print("  " + p)
        print(f"{args.check}: {len(labeled)} rows, {len(problems)} problems")
        if not problems:
            print(json.dumps(quality.summarize(labeled), indent=1))


if __name__ == "__main__":
    main()
