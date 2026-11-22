"""10: RQ2: Recall@5 for keyword (BM25), untrained encoder, stage 1, stage 1 + 2.

Owner: Member 3. Due: Gate 3.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    test_questions (gold_edge_ids)
    edges_repaired
    m2_encoder, m2_fusion
Outputs:
    retrieval_run   ranked paths per question, per variant and seed
Notes:
  * A hit needs ALL gold paths in the top 5 (both parts for two-constraint questions).

Run from the repository root:
    python scripts/10_eval_retrieval.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variant", choices=["bm25", "untrained", "stage1", "stage2"], required=True
    )
    args = parser.parse_args()
    raise NotImplementedError(f"10_eval_retrieval is not written yet: {args}")


if __name__ == "__main__":
    main()
