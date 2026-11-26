"""04: Build the knowledge graph: write nodes.csv and edges.csv (graph v0).

Owner: Member 1. Due: Gate 1 (Sun Nov 29: graph v0).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_dishes, arab_dish_nutrients, allergen_map, rules, split  (data/manual)
    arab_extracted, usda_links, usda_foods, calc_values, fndds_dishes
Outputs:
    nodes        node_id, type, name, name_ar
    edges        the 10 columns in foodkg.schema.EDGE_COLUMNS
    graph_stats  counts by node type and by relation x source x status (committed)
    passages     text RAG passages (phase 2; docs/DATA_CONTRACTS.md section 4)
Notes:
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
  * Also writes graph_stats (results/graph/graph_stats.json) and, from phase 2, passages.
  * The walking skeleton uses tests/fixtures/toy_graph/ (foodkg.graph.io.load_graph('toy')).

Run from the repository root:
    python scripts/04_build_graph.py
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"04_build_graph is not written yet: {args}")


if __name__ == "__main__":
    main()
