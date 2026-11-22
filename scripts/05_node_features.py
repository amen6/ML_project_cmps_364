"""Write e5-small embeddings for every node.

Owner: Member 2. Stub created by the repo skeleton; replace the body.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"05_node_features is not written yet (seed={args.seed})")


if __name__ == "__main__":
    main()
