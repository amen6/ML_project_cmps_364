"""06: Train M1 (R-GCN encoder + level head + DistMult link head) and its baselines.

Owner: Member 2. Due: Gate 1 (first run on FNDDS), Gate 2 (joint graph, Thu Dec 3),
Gate 3 (seeds 0-2). Final seed-0 outputs to Members 3 and 4 by Fri Dec 4.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    nodes, edges, node_features, split, fndds_dishes (its split column)
    configs/m1.yaml
Outputs:
    m1_model, m1_node_embeddings  (main model, per seed)
    m1_cv_dir                    (5-fold runs: out-of-fold triple scores + CV levels only)
    m1_levels_json, m1_links_json, m1_errors_json  (metrics, committed)
Notes:
  * Run the baselines FIRST (most-frequent, MLP, DistMult alone), then the R-GCN.
  * Level results on three sets (m1.yaml level_evals; docs/DECISIONS.md D8): arab_test (the 30
    LU dishes, the main result), arab_cv (5 folds over the 71 training dishes), fndds_test
    (the 10% FNDDS hold-out). Always report accuracy and macro-F1 next to most-frequent.
  * --mode arab_only trains on the 71 Arab training dishes alone ("what FNDDS adds").
  * LEAKAGE: dish levels are labels, never edges (schema.in_gnn_graph). The 30 test dishes'
    levels are hidden in EVERY run, CV included (rule 6). FNDDS weights and values are never
    inputs (rule 10).
  * LEAKAGE: M2 only ever gets embeddings from the main model (seed 0), never from a CV fold.
  * Checkpoint to Drive every 10 epochs; --resume continues from the last one.

Run from the repository root:
    python scripts/06_train_m1.py --model rgcn --mode main --seed 0
Details: scripts/README.md, src/foodkg/m1/README.md and docs/DATA_CONTRACTS.md.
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
