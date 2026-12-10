"""04: Build the knowledge graph: write nodes.csv and edges.csv (graph v0), and the passages.

Owner: Member 1. Due: Gate 1 (Sun Nov 29: graph v0). Logic: src/foodkg/graph/build.py and
passages.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_dishes, arab_dish_nutrients, allergen_map, rules, split, aliases (Arabic names of
    allergen and condition nodes)  (data/manual)
    arab_extracted, usda_links, usda_foods, calc_values, fndds_dishes
    arab_recipes (the passages only)
Outputs:
    nodes        node_id, type, name, name_ar
    edges        the 10 columns in foodkg.schema.EDGE_COLUMNS
    graph_stats  counts by node type and by relation x source x status (committed)
    passages     text RAG passages (docs/DATA_CONTRACTS.md section 4)
Notes:
  * --passages-only writes the passages and leaves graph v0 alone: the graph is frozen and M1 was
    trained on it. It stops if the label values no longer give the levels in graph v0, so text
    RAG and graph RAG always see the same information.
  * Ids from foodkg.schema only; edge_id = schema.edge_id(head, relation, tail, source).
  * Dish levels (docs/DATA_CONTRACTS.md §5):
      test dishes      the 4 LU values (source lu)
      training dishes  fat from the book (source aub); saturated fat, sugars, salt from
                       calc_values rows with use = label (source calc)
      FNDDS dishes     fndds_dishes levels (source fndds)
    LEAKAGE: never write a level from an arab_dish_nutrients row with use = calculator_only.
  * Dish levels for the 30 test dishes ARE written (the system answers from them); M1 hides them
    itself (they are labels, never message-passing edges: schema.in_gnn_graph).
  * Arab contains edges: from arab_extracted + usda_links (source llm, status extracted), as
    extracted, including mistakes. FNDDS contains edges: source fndds, status verified.
  * Run schema.validate_edge on every row before writing; stop on any problem.
  * Builds what its inputs allow and says what it skipped: with only fndds_dishes and
    usda_foods it writes the FNDDS part (the partial graph of Sat Nov 28).
  * Also writes graph_stats (results/graph/graph_stats.json); unlinked_mentions is null until
    usda_links exists. Every missing input is listed at the end (PARTIAL GRAPH: ...).
  * Stops if an ingredient of an Arab dish has no allergen_map row (J18).
  * The walking skeleton uses tests/fixtures/toy_graph/ (foodkg.graph.io.load_graph('toy')).

Run from the repository root:
    python scripts/04_build_graph.py
    python scripts/04_build_graph.py --passages-only      # after the freeze (J22)
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import path
from foodkg.data import arab
from foodkg.graph import build, passages
from foodkg.graph.io import load_graph


def _csv(name: str, **kw) -> pd.DataFrame | None:
    file = path(name)
    if not file.exists():
        print(f"{name}: not there ({file})")
        return None
    df = pd.read_csv(file, encoding="utf-8", **kw)
    print(f"{name}: {len(df)} rows")
    return df


def write_passages(edges: pd.DataFrame) -> None:
    """passages.jsonl from the label values, arab_recipes and rules.csv; ``edges`` = graph v0."""
    text = {"dtype": str, "keep_default_na": False}
    recipes, calc, rules = (_csv(n, **text) for n in ("arab_recipes", "calc_values", "rules"))
    if recipes is None or calc is None or rules is None:
        raise SystemExit("passages: an input is missing (see above)")
    labels = arab.label_values(calc)
    found = passages.level_mismatches(labels, edges)
    if found:
        raise SystemExit("calc_values and graph v0 give different levels, nothing written:\n  "
                         + "\n  ".join(found))
    rows = passages.build(arab.dishes(), labels, arab.published(), recipes, rules)
    found = passages.problems(rows, labels, rules)
    if found:
        raise SystemExit("passages not written:\n  " + "\n  ".join(found))
    file = path("passages", mkdir=True)
    file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    counts = {k: sum(r["kind"] == k for r in rows) for k in passages.KINDS}
    print(f"wrote {file}: {len(rows)} passages {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--passages-only", action="store_true",
                        help="write only the text RAG passages; graph v0 is not touched")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.passages_only:
        write_passages(load_graph("v0").edges)
        return

    text = {"dtype": str, "keep_default_na": False}
    fndds = None
    if path("fndds_dishes").exists():
        fndds = pd.read_parquet(path("fndds_dishes"))
        print(f"fndds_dishes: {len(fndds)} rows")
    else:
        print(f"fndds_dishes: not there ({path('fndds_dishes')})")
    extracted = None
    if path("arab_extracted").exists():
        extracted = build.read_extracted(path("arab_extracted"))
        print(f"arab_extracted: {len(extracted)} recipes")
    else:
        print(f"arab_extracted: not there ({path('arab_extracted')})")
    inp = build.Inputs(
        dishes=arab.dishes(), nutrients=arab.published(), splits=arab.split(),
        usda_foods=_csv("usda_foods"), fndds_dishes=fndds, extracted=extracted,
        usda_links=_csv("usda_links", **text), calc_values=_csv("calc_values", **text),
        allergen_map=_csv("allergen_map", **text), rules=_csv("rules", **text),
        aliases=_csv("aliases", **text),
    )
    nodes, edges, stats, skipped = build.build(inp)

    nodes.to_csv(path("nodes", mkdir=True), index=False, encoding="utf-8")
    edges.to_csv(path("edges", mkdir=True), index=False, encoding="utf-8")
    stats_file = path("graph_stats", mkdir=True)
    stats_file.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    print(f"wrote {path('nodes')}: {len(nodes)} rows {stats['nodes']}")
    print(f"wrote {path('edges')}: {len(edges)} rows")
    for rel, by_source in stats["edges"].items():
        print(f"  {rel}: {by_source}")
    print(f"wrote {stats_file}; unlinked mentions {stats['unlinked_mentions']}; "
          f"Arab dishes without contains: {len(stats['arab_dishes_without_contains'])}")
    if skipped:
        print("PARTIAL GRAPH (playbook J15): " + "; ".join(skipped))
    elif path("arab_recipes").exists():
        write_passages(edges)


if __name__ == "__main__":
    main()
