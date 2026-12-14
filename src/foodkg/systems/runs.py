"""Run files: questions + the facts each one gets -> LLM answers -> ``run_file`` lines.

Every system goes through ``answer_lines`` (same prompt, same LLM, same output), so the
systems differ only in the facts they pass (LEAKAGE rule 14). Format: DATA_CONTRACTS §8.

    load_questions("dev")                      # the test sets by name, ready for a system
    answer_lines(questions, facts, "ours", 0)  # one run-file line per question
    write_run(lines, path("run_file", system="ours", seed=0))

Owner: Member 4.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from foodkg.config import path
from foodkg.qa.answer import answer_many

TEST_SETS = {"dev": "dev_questions", "test": "test_questions", "consistency": "consistency",
             "unanswerable": "unanswerable", "test2": "test2_questions", "val": "val_questions"}


def read_jsonl(file: Path) -> list[dict]:
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(test_set: str) -> list[dict]:
    """Questions of a test set. A consistency rewording gets its base question's type (its
    file holds only qid, base_qid, question, lang); nothing else of the base is copied."""
    rows = read_jsonl(path(TEST_SETS[test_set]))
    if test_set == "consistency":
        base = {q["qid"]: q for q in read_jsonl(path("test_questions"))}
        rows = [{**r, "type": base[r["base_qid"]]["type"]} for r in rows]
    return rows


def run_name(system: str, test_set: str) -> str:
    """``system`` in the run file: the system's name, with a suffix outside test set 1."""
    return system if test_set == "test" else f"{system}_{test_set}"


def answer_lines(
    questions: Sequence[dict], facts: Sequence[list[dict] | None], system: str, seed: int
) -> list[dict]:
    """Ask the LLM every question with its facts (None = LLM only); return the run lines."""
    items = [
        {"question": q["question"], "type": q["type"], "lang": q["lang"], "facts": f}
        for q, f in zip(questions, facts, strict=True)
    ]
    out = []
    for q, f, a in zip(questions, facts, answer_many(items), strict=True):
        given = []
        for n, fact in enumerate(f or [], start=1):
            row = {"n": n, "edge_ids": list(fact.get("edge_ids", [])), "text": fact["text"],
                   "predicted": bool(fact.get("predicted", False))}
            if "passage_id" in fact:
                row["passage_id"] = fact["passage_id"]
            given.append(row)
        out.append({"qid": q["qid"], "system": system, "seed": seed, "verdict": a["verdict"],
                    "reason": a["reason"], "cited": a["cited"], "facts": given,
                    "raw_output": a["raw_output"], "parse_ok": a["parse_ok"]})
    return out


def write_run(lines: Sequence[dict], file: Path) -> None:
    """Write the run file in one go (a stopped run never leaves half a file)."""
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
    tmp.write_bytes(text.encode("utf-8"))
    tmp.replace(file)
