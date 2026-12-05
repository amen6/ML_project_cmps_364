"""05: Compute the starting feature vector of every node (multilingual-e5-small name embedding +
    USDA values).

Owner: Member 2. Logic: src/foodkg/m1/features.py.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes           (through foodkg.graph.io.load_graph; --graph toy for a quick check)
    usda_foods
    configs/m1.yaml (feature_encoder, feature_prefix, usda_features)
Outputs:
    node_features   torch.save({"node_ids", "x" [N, 384], "usda" [N, 4], "encoder"}):
                    x = feature_prefix + English name through the encoder (normalized, batch
                    256); usda = log1p of fat, saturated fat, sugars, salt per 100 g for
                    ingredient nodes (missing -> 0), zeros for every other node
Notes:
  * Computed once and saved; the MLP baseline gets exactly the same inputs.
  * Run it again whenever nodes.csv changes (partial graph, graph v0): to_pyg checks that the
    node ids match.
  * About a minute on a T4. Needs the llm extra (sentence-transformers).

Run from the repository root:
    python scripts/05_node_features.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md §5.
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch

from foodkg.config import load_config, path
from foodkg.m1.features import build_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graph", default="v0", help="graph version for load_graph (v0, toy)")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from foodkg.graph.io import load_graph  # Member 1's loader (PR #89)

    cfg = load_config("m1")
    nodes = load_graph(args.graph).nodes
    usda_foods = pd.read_csv(path("usda_foods"))
    print(f"nodes: {len(nodes)} {nodes['type'].value_counts().to_dict()}")
    feats = build_features(nodes, usda_foods, cfg)

    is_ing = nodes["type"].eq("ing").to_numpy()
    with_values = int((feats["usda"][torch.from_numpy(is_ing)].abs().sum(1) > 0).sum())
    print(f"x: {tuple(feats['x'].shape)}; usda: {tuple(feats['usda'].shape)}; "
          f"ingredients with USDA values: {with_values} of {int(is_ing.sum())}")
    out = path("node_features", mkdir=True)
    torch.save(feats, out)
    print(f"wrote {out}: {len(feats['node_ids'])} rows")


if __name__ == "__main__":
    main()
