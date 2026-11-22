"""05: Compute the starting feature vector of every node (multilingual-e5-small name embedding +
    USDA values).

Owner: Member 2. Due: Gate 1.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes
    usda_foods
    configs/m1.yaml (feature_encoder, feature_prefix, usda_features)
Outputs:
    node_features   tensor [num_nodes, 384 (+4 for ingredients)] and the node_id order
Notes:
  * Computed once and saved; the MLP baseline gets exactly the same inputs.

Run from the repository root:
    python scripts/05_node_features.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"05_node_features is not written yet: {args}")


if __name__ == "__main__":
    main()
