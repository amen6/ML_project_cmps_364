"""Gold paths of the test questions (playbook A14, with Member 1's J23).

    python -m foodkg.eval.gold --propose gold.csv     # for the sheet "P12 gold"
    python -m foodkg.eval.gold --apply checked.csv    # the checked sheet -> questions.jsonl

``--propose`` runs ``graph.paths.reference`` on every test question over the repaired graph.
One row per question: the question, its reference, the verdict the graph gives, the proposed
paths as sentences, their edge ids, and ``missing`` = yes when the graph's verdict is not the
reference (the graph lacks the fact, or has a wrong one). A person checks every row against
the sources, corrects ``missing`` and signs ``checked_by`` (planned: Member 1; done by Member 4 on
their behalf, ``M4``: docs/DECISIONS.md, D44, so there is no independent check). The sheet holds
test questions and references: keep the CSV outside the repository (LEAKAGE rule 20).

``--apply`` writes ``gold_edge_ids`` (a list of paths, each a list of edge ids, as in
``m2_train``'s ``gold_paths``) and ``missing`` into ``test_questions``. Nothing else changes.

Owner: Member 4.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

from foodkg import verdict
from foodkg.config import REPO_ROOT, path
from foodkg.graph.io import load_graph
from foodkg.graph.paths import reference
from foodkg.systems.runs import read_jsonl, write_run

COLUMNS = ("qid", "question", "reference", "graph_verdict", "paths", "edge_ids", "missing",
           "checked_by", "notes")


def propose(questions: Sequence[dict], graph) -> list[dict]:
    rows = []
    for q in questions:
        v, paths = reference(graph, q)
        missing = not verdict.verdicts_match(v, q["reference_verdict"], q["type"])
        rows.append({
            "qid": q["qid"], "question": q["question"], "reference": q["reference_verdict"],
            "graph_verdict": v, "paths": "\n".join(p["text"] for p in paths),
            "edge_ids": json.dumps([p["edge_ids"] for p in paths]),
            "missing": "yes" if missing else "no", "checked_by": "", "notes": "",
        })
    return rows


def apply(rows: Sequence[dict], questions: Sequence[dict]) -> list[dict]:
    """The questions with ``gold_edge_ids`` and ``missing`` from the checked rows."""
    by_qid = {r["qid"]: r for r in rows}
    problems = []
    if len(by_qid) != len(rows):
        problems.append("a qid appears twice")
    if set(by_qid) != {q["qid"] for q in questions}:
        problems.append(f"qids differ: {sorted(set(by_qid) ^ {q['qid'] for q in questions})[:10]}")
    for r in rows:
        if r["missing"].strip().lower() not in ("yes", "no"):
            problems.append(f"{r['qid']}: missing must be yes or no, not {r['missing']!r}")
        if not r["checked_by"].strip():
            problems.append(f"{r['qid']}: checked_by is empty")
    if problems:
        raise ValueError("\n".join(problems))
    return [{**q, "gold_edge_ids": json.loads(by_qid[q["qid"]]["edge_ids"]),
             "missing": by_qid[q["qid"]]["missing"].strip().lower() == "yes"}
            for q in questions]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="unused: nothing here is random")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--propose", type=Path, metavar="OUT.csv")
    group.add_argument("--apply", type=Path, metavar="CHECKED.csv")
    args = parser.parse_args()
    questions = read_jsonl(path("test_questions"))
    if args.propose:
        if args.propose.resolve().is_relative_to(REPO_ROOT):
            raise SystemExit("write the proposals outside the repository: they hold test questions")
        rows = propose(questions, load_graph("repaired"))
        with open(args.propose, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        n = sum(r["missing"] == "yes" for r in rows)
        print(f"wrote {args.propose}: {len(rows)} rows, {n} proposed as missing")
    else:
        with open(args.apply, encoding="utf-8-sig", newline="") as f:
            out = apply(list(csv.DictReader(f)), questions)
        write_run(out, path("test_questions"))
        print(f"wrote {path('test_questions')}: {len(out)} questions, "
              f"{sum(bool(q['gold_edge_ids']) for q in out)} with gold paths, "
              f"{sum(q['missing'] for q in out)} missing")


if __name__ == "__main__":
    main()
