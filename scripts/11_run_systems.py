"""11: Run the four systems, the ablations and the oracle on the test sets.

Owner: Member 4. Due: Gate 2 (all systems live), Gate 3 (all runs).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    test_questions, consistency, unanswerable, dev_questions (--test-set dev)
    edges / edges_repaired
    m1_level_predictions
    M2 checkpoints (configs/m2.yaml)
    configs/llm.yaml, configs/eval.yaml
Outputs:
    run_file   one JSON line per question: qid, system, verdict, reason, cited, facts, raw output
Notes:
  * Every system: same LLM, same prompt, same JSON format, exactly 5 facts (except LLM only).
  * run_file system name: the system + _dev / _consistency / _unanswerable for those sets.
  * Which graph, ranker and levels each system uses: src/foodkg/systems/README.md.

Run from the repository root:
    python scripts/11_run_systems.py --system graph_rag_untrained --test-set dev --graph toy
    python scripts/11_run_systems.py --system ours --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse

SYSTEMS = [
    "llm_only", "text_rag", "graph_rag_untrained", "ours",
    "ours_before_repair", "ours_m2_stage1_only", "ours_predicted_levels", "oracle_gold_paths",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument(
        "--graph", choices=["toy", "v0", "repaired"], default=None,
        help="default: the system's own graph (src/foodkg/systems/README.md)",
    )
    parser.add_argument("--levels", choices=["graph", "predicted"], default="graph")
    parser.add_argument(
        "--test-set", choices=["dev", "test", "consistency", "unanswerable"], default="test"
    )
    args = parser.parse_args()
    raise NotImplementedError(f"11_run_systems is not written yet: {args}")


if __name__ == "__main__":
    main()
