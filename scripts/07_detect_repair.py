"""07: Score every LLM-extracted triple out-of-fold, repair the graph, add may_contain edges, write
    level predictions.

Owner: Member 2. Due: Gate 2 (first version), Gate 3 (final, seed 0).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    edges
    m1_cv_dir (5 folds)
    m1_model (seed 0)
    triples_labeled (for reporting only)
Outputs:
    m1_triple_scores       one score per extracted triple, from the model that did NOT train on it
    edges_repaired         edges.csv + status=removed for bad triples + M1's predicted edges
    (source m1)
    m1_level_predictions   predicted levels for every Arab dish (main model seed 0: all 101;
                           CV folds: the 71 training dishes, each from the fold that hid it)
Notes:
  * Scores cover every LLM-extracted contains triple (training AND test dishes), each from the
    fold that did not train on it (docs/LEAKAGE.md rule 7). FNDDS triples are not scored.
  * Threshold = the one that maximizes F1 on injected corruptions (never on triples_labeled).
  * Repair never deletes a row: it sets status to removed.

Run from the repository root:
    python scripts/07_detect_repair.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"07_detect_repair is not written yet: {args}")


if __name__ == "__main__":
    main()
