"""10: RQ2: Recall@5 for keyword (BM25), untrained encoder, stage 1, stage 1 + 2.

Owner: Member 3. Due: Gate 3.
Status: done (S14); the test run is S15.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    m2_val (gold_paths) or test_questions (gold_edge_ids)
    nodes + edges_repaired
    m2_encoder, m2_fusion (stage1, stage2), M1's seed-0 embeddings (stage2)
Outputs:
    --questions m2_val          prints Recall@5 (all, and by question type); writes nothing
    --questions test_questions  also writes retrieval_run (results/runs/retrieval_{variant}_
                                seed{seed}.jsonl): per question the top 20 paths with scores
                                and the gold paths (docs/DATA_CONTRACTS.md §8)
How (foodkg.m2.metrics.run_retrieval): every question goes through qa.retrieve (link ->
candidates -> rank), as in every system.
Notes:
  * A hit needs ALL gold paths in the top 5 (both parts for two-constraint questions);
    questions without gold paths are left out and counted.
  * test_questions only after the final checkpoints are in configs/m2.yaml (LEAKAGE rule 20):
    the script refuses otherwise, and a trained variant must use one of their seeds.
    bm25 and untrained have no seed: run them with --seed 0.

Run from the repository root:
    python scripts/10_eval_retrieval.py --variant stage1 --seed 0 --questions m2_val
    python scripts/10_eval_retrieval.py --variant stage2 --seed 1 --questions test_questions
Details: scripts/README.md and src/foodkg/m2/README.md.
"""

import argparse
import random

import numpy as np


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--questions", choices=["m2_val", "test_questions"], default="m2_val"
    )  # test_questions only with the final checkpoints (LEAKAGE rule 20)
    parser.add_argument(
        "--variant", choices=["bm25", "untrained", "stage1", "stage2"], required=True
    )
    parser.add_argument("--graph", choices=["repaired", "v0"], default="repaired")
    args = parser.parse_args()
    set_seeds(args.seed)

    from foodkg.m2.metrics import run_retrieval

    out = run_retrieval(args.variant, args.seed, args.questions, args.graph)
    print(f"{args.variant} seed {args.seed} on {args.questions} ({out['questions']} questions; "
          "questions without a gold path left out)")
    for t, r in out["recall"].items():
        value = "-" if r["recall"] is None else f"{r['recall']:.3f}"
        print(f"  Recall@5 {t:15} {value}  ({r['hits']} of {r['n']}; {r['n_no_gold']} no gold)")
    if out["written"]:
        print(f"wrote retrieval_run: {out['written']} ({out['questions']} rows)")


if __name__ == "__main__":
    main()
