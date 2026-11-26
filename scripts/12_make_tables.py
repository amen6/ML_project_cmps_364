"""12: Score every run file and make every results table (CIs, McNemar, splits, safety, error
    breakdown).

Owner: Member 4. Due: Gate 3 (regenerate from a clean session, tag gate3-results).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    run_file (all)
    retrieval_run (all)
    m1_levels_json, m1_links_json, m1_errors_json
    ratings
    graph_stats, triples_labeled (extraction quality: foodkg.extraction.quality.summarize)
    configs/eval.yaml
Outputs:
    tables_dir   one Markdown + CSV file per table in the report
Notes:
  * Reads only result files: it never calls a model, so it runs in seconds on a laptop.

Run from the repository root:
    python scripts/12_make_tables.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"12_make_tables is not written yet: {args}")


if __name__ == "__main__":
    main()
