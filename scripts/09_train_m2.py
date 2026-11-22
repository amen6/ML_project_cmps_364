"""09: Train M2: stage 1 fine-tunes e5-small (MNRL); stage 2 adds M1's embeddings with a small MLP.

Owner: Member 3. Due: Gate 2 (stage 1), Gate 3 (stage 2, seeds 0-2).
Status: STUB. Replace the body of main(); keep the docstring up to date.

Inputs (names from configs/paths.yaml; get them with foodkg.config.path("name")):
    m2_train, m2_val
    m1_node_embeddings (seed 0, main model)
    configs/m2.yaml
Outputs:
    m2_encoder (stage 1)
    m2_fusion (stage 2)
Notes:
  * Stage 1 alone is the 'without M1 embeddings' ablation: no extra run needed.

Run from the repository root:
    python scripts/09_train_m2.py --seed 0
Details: scripts/README.md and docs/DATA_CONTRACTS.md.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    raise NotImplementedError(f"09_train_m2 is not written yet: {args}")


if __name__ == "__main__":
    main()
