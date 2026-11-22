"""04: Build the knowledge graph: write nodes.csv and edges.csv (graph v0).

Owner: Member 1. Due: Gate 1 (graph v0).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    arab_dishes, arab_dish_nutrients, allergen_map, rules, split  (data/manual)
    arab_extracted, usda_links, usda_foods, r1m_dishes
Outputs:
    nodes   node_id, type, name, name_ar
    edges   the 10 columns in foodkg.schema.EDGE_COLUMNS
Notes:
  * Ids from foodkg.schema only; edge_id = schema.edge_id(head, relation, tail, source).
  * Run schema.validate_edge on every row before writing; stop on any problem.
  * Dish levels for the 30% test dishes ARE written (the system answers from them); M1 hides them
    itself.

Run from the repository root:
    python scripts/04_build_graph.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--toy", action="store_true", help="build the 10-dish toy graph for the walking skeleton"
    )
    args = parser.parse_args()
    raise NotImplementedError(f"04_build_graph is not written yet: {args}")


if __name__ == "__main__":
    main()
