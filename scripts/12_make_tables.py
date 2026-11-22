"""Score runs and make every results table.

Owner: Member 4. Stub created by the repo skeleton; replace the body.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"12_make_tables is not written yet (seed={args.seed})")


if __name__ == "__main__":
    main()
