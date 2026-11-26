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
  * Develop and test it with --questions m2_val (prints Recall@5, writes nothing). The run on
    test_questions happens only after the final checkpoints are in configs/m2.yaml (Sun Dec 6;
    LEAKAGE rule 20) and writes retrieval_run.

Run from the repository root:
    python scripts/10_eval_retrieval.py --variant stage1 --seed 0 --questions m2_val
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--questions", choices=["m2_val", "test_questions"], default="m2_val"
    )  # test_questions only after Dec 6 (LEAKAGE rule 20)
    parser.add_argument(
        "--variant", choices=["bm25", "untrained", "stage1", "stage2"], required=True
    )
    args = parser.parse_args()
    raise NotImplementedError(f"10_eval_retrieval is not written yet: {args}")


if __name__ == "__main__":
    main()
