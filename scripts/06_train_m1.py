"""06: Train M1 (R-GCN encoder + level head + DistMult link head) and its baselines.

Owner: Member 2. Due: Gate 1 (first run), Gate 2 (joint graph), Gate 3 (seeds 0-2).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges, node_features, split
    configs/m1.yaml
Outputs:
    m1_model, m1_node_embeddings  (main 70/30 model, per seed)
    m1_cv_dir                    (5-fold runs, for out-of-fold scores only)
    m1_levels_json, m1_links_json, m1_errors_json  (metrics, committed)
Notes:
  * Run the baselines FIRST (most-frequent, MLP, DistMult alone), then the R-GCN.
  * LEAKAGE: dish levels are labels, never edges (schema.in_gnn_graph). Test-dish levels are hidden.
  * LEAKAGE: M2 only ever gets embeddings from the main 70/30 model, never from a CV fold.
  * Checkpoint to Drive every 10 epochs; --resume continues from the last one.

Run from the repository root:
    python scripts/06_train_m1.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model", choices=["rgcn", "mlp", "distmult", "most_frequent"], default="rgcn"
    )
    parser.add_argument("--mode", choices=["main", "cv", "arab_only"], default="main")
    parser.add_argument("--fold", type=int, default=None, help="CV fold 0-4 (with --mode cv)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raise NotImplementedError(f"06_train_m1 is not written yet: {args}")


if __name__ == "__main__":
    main()
