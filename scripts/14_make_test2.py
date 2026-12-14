"""14: test set 2, new questions about the 30 test dishes (foodkg.eval.testset2).

Owner: Member 1 (D64). Run once, then commit the file: it is locked before any system runs on it.

Inputs: arab_dish_nutrients (LU values), rules, data/test/allergen_table.csv, aliases,
        data/test/questions.jsonl (test set 1: its combinations are left out, and every one of
        its references must be reproduced first), split.json (the 30 test dishes).
Output: data/test2/questions.jsonl, and a summary (types, languages, verdicts).

    python scripts/14_make_test2.py --seed 2026
"""

import argparse
import hashlib
import json
import random

import numpy as np
import pandas as pd

from foodkg.config import REPO_ROOT, path
from foodkg.data import arab
from foodkg.eval import testset2

OUT = REPO_ROOT / "data" / "test2" / "questions.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-type", type=int, default=40)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    text = dict(dtype=str, keep_default_na=False)
    nutrients = pd.read_csv(path("arab_dish_nutrients"), **text)
    rules = pd.read_csv(path("rules"), **text).to_dict("records")
    table = pd.read_csv(REPO_ROOT / "data" / "test" / "allergen_table.csv", **text)
    aliases = pd.read_csv(path("aliases"), **text)
    with open(path("test_questions"), encoding="utf-8") as f:
        test1 = [json.loads(line) for line in f if line.strip()]
    dishes = arab.split()["test"]

    bad = testset2.check_against_test1(test1, testset2.lu_levels(nutrients, dishes), rules,
                                       table)
    print(f"test set 1 references reproduced: {len(test1) - len(bad)} of {len(test1)}")
    if bad:
        raise SystemExit(f"the reference functions differ from test set 1 on {bad[:10]}")

    qs = testset2.build(test1, nutrients, rules, table, aliases, dishes, args.per_type,
                        args.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = testset2.to_jsonl(qs)
    OUT.write_text(body, encoding="utf-8", newline="\n")
    print(json.dumps(testset2.summary(qs), ensure_ascii=False, indent=1))
    print(f"wrote {OUT}: {len(qs)} questions, sha256 {hashlib.sha256(body.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
