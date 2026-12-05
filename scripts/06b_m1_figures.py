"""06b: The two RQ1 figures (G17) from M1's result files.

Owner: Member 2. Logic: src/foodkg/m1/figures.py. Needs matplotlib (Colab has it).

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    m1_levels_json        every level result of 06 (all models, seeds, eval sets)
    m1_level_predictions  main_seed0 rows (06 --mode main --seed 0), for the confusion matrix
    edges (load_graph), split   the 30 test dishes' lu levels (metrics only)
Outputs (figures_dir, PNG under 300 KB each; commit them):
    m1_macro_f1.png   per-nutrient macro-F1 of each model on arab_test, arab_cv, fndds_test,
                      mean ± SD over seeds, most-frequent as a dashed line
    m1_confusion.png  M1 (main_seed0) on the 30 test dishes, fat and salt
Notes:
  * Sets or models that have not run yet are left out of figure 1; figure 2 is skipped (with a
    message) while m1_level_predictions is missing.
  * Re-run after every final 06 run; the figures are only as final as m1_levels.json.

Run from the repository root (after 06):
    python scripts/06b_m1_figures.py
Details: scripts/README.md and src/foodkg/m1/README.md.
"""

import argparse
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.m1 import figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graph", default="v0", help="graph version for load_graph")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = path("figures_dir", mkdir=True)
    entries = json.loads(path("m1_levels_json").read_text(encoding="utf-8"))
    table = figures.macro_f1_table(entries)
    print(f"m1_levels_json: {len(entries)} entries -> {len(table)} bars/lines "
          f"(sets {sorted(table['eval'].unique())})")
    f1 = figures.plot_macro_f1(table, out_dir / "m1_macro_f1.png")
    print(f"wrote {f1} ({f1.stat().st_size} bytes)")

    preds_file = path("m1_level_predictions")
    if not preds_file.exists():
        print(f"{preds_file} not there: run 06 --mode main --seed 0; confusion figure skipped")
        return
    from foodkg.graph.io import load_graph

    split = json.loads(path("split").read_text(encoding="utf-8"))
    truth = figures.truth_levels(load_graph(args.graph).edges, split)
    preds = pd.read_csv(preds_file)
    mats = figures.confusion(preds, truth, ("fat", "salt"))
    print("confusion (rows true, columns predicted; low, medium, high): "
          + "; ".join(f"{n} {m.tolist()}" for n, m in mats.items()))
    f2 = figures.plot_confusion(mats, out_dir / "m1_confusion.png")
    print(f"wrote {f2} ({f2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
