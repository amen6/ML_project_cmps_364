"""08: Generate M2 training questions with gold paths, from TRAINING dishes only.

Owner: Member 3. Due: Gate 2.
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    edges_repaired (or edges before gate 2)
    split
    aliases
    rules
    configs/m2.yaml
Outputs:
    m2_train, m2_val   one JSON line per question: question, lang, type, dish, gold path ids,
    candidates
Notes:
  * LEAKAGE: fail loudly if any test dish (split.json) appears in a question.
  * Paraphrase the ~50 templates (20 EN + 20 AR each) with the LLM, THEN fill names in code.
  * Gold paths come from foodkg.verdict, the same rule the test references use.

Run from the repository root:
    python scripts/08_gen_m2_data.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"08_gen_m2_data is not written yet: {args}")


if __name__ == "__main__":
    main()
