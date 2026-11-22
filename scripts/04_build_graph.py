"""Write data/graph/nodes.csv and edges.csv (graph v0).

Owner: Member 1. Stub created by the repo skeleton; replace the body.
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raise NotImplementedError(f"04_build_graph is not written yet (seed={args.seed})")


if __name__ == "__main__":
    main()
