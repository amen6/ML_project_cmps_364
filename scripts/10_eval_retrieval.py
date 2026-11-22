"""Recall@5 for keyword, untrained, stage 1, stage 1+2.

Owner: Member 3. Stub created by the repo skeleton; replace the body.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"10_eval_retrieval is not written yet (seed={args.seed})")


if __name__ == "__main__":
    main()
