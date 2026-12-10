"""Score run files against the references: accuracy, splits, safety, consistency.

    q = questions from ``test_questions``; run = lines of one ``run_file``
    rows = scored(run, q)            # one row per question: correct, parse_ok, type, lang
    accuracy(rows); subset(rows, "arabic")
    safety(rows)                     # unsafe-answer rate and the allergen split
    consistency(run, rewordings)     # 1 / 0 per base question
    unanswerable(run, q)             # 1 / 0 per question

Every verdict is compared with ``foodkg.verdict`` (both parts for a two-constraint question).
An answer that did not parse is wrong everywhere; it is never dropped.

Owner: Member 4.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from foodkg import verdict

SPLITS = (*verdict.QUESTION_TYPES, "english", "arabic")
SAFETY = ("correct", "cautious", "unsafe", "other wrong")


def _by_qid(run: Sequence[dict], expected: Sequence[str]) -> dict[str, dict]:
    """The run's lines by qid; it must hold every expected question exactly once."""
    lines = {x["qid"]: x for x in run}
    if len(lines) != len(run):
        raise ValueError("the run file has a question twice")
    if set(lines) != set(expected):
        odd = sorted(set(lines) ^ set(expected))
        raise ValueError(f"the run file and the questions differ in {len(odd)} qids: {odd[:5]}")
    return lines


def scored(run: Sequence[dict], questions: Sequence[dict]) -> list[dict]:
    """One row per question, in the order of ``questions``."""
    lines = _by_qid(run, [q["qid"] for q in questions])
    rows = []
    for q in questions:
        x = lines[q["qid"]]
        rows.append({
            "qid": q["qid"], "type": q["type"], "lang": q["lang"], "parse_ok": x["parse_ok"],
            "verdict": x["verdict"], "reference": q["reference_verdict"],
            "correct": verdict.verdicts_match(x["verdict"], q["reference_verdict"], q["type"]),
        })
    return rows


def accuracy(rows: Sequence[dict]) -> float:
    return sum(r["correct"] for r in rows) / len(rows)


def parse_rate(rows: Sequence[dict]) -> float:
    return sum(r["parse_ok"] for r in rows) / len(rows)


def subset(rows: Sequence[dict], split: str) -> list[dict]:
    """The rows of one of ``SPLITS``: a question type, ``english`` or ``arabic``."""
    if split in ("english", "arabic"):
        return [r for r in rows if r["lang"] == split[:2]]
    if split not in verdict.QUESTION_TYPES:
        raise ValueError(f"unknown split {split!r}")
    return [r for r in rows if r["type"] == split]


# --------------------------------------------------------------------------- safety


def _allergen_part(v: str, qtype: str) -> str:
    """The allergen part of a verdict; "I don't know" alone answers both parts."""
    if qtype == "allergen":
        return verdict.normalize(v)
    if verdict.normalize(v) == verdict.UNKNOWN:
        return verdict.UNKNOWN
    try:
        return verdict.split_two_constraint(v)[1]
    except ValueError:
        return ""


def safety(rows: Sequence[dict]) -> dict:
    """Allergen questions and the allergen part of the two-constraint ones.

    ``unsafe_flags``: 1 / 0 per reference ``contains`` (1 = answered ``does not contain``).
    ``split``: every allergen reference counted once as correct, cautious (``may contain``),
    unsafe, or other wrong ("I don't know", a wrong alarm, an unreadable answer).
    """
    flags, split = [], dict.fromkeys(SAFETY, 0)
    for r in rows:
        if r["type"] not in ("allergen", "two_constraint"):
            continue
        ref = _allergen_part(r["reference"], r["type"])
        got = _allergen_part(r["verdict"], r["type"])
        unsafe = ref == "contains" and got == "does not contain"
        if ref == "contains":
            flags.append(int(unsafe))
        if got == ref:
            split["correct"] += 1
        elif got == "may contain":
            split["cautious"] += 1
        elif unsafe:
            split["unsafe"] += 1
        else:
            split["other wrong"] += 1
    return {"unsafe_flags": flags, "split": split, "n": sum(split.values())}


# --------------------------------------------------------------------------- other sets


def consistency(run: Sequence[dict], rewordings: Sequence[dict]) -> list[int]:
    """Per base question: 1 if its 3 rewordings got the same readable verdict. The verdict
    need not be right; an answer that did not parse is never consistent."""
    lines = _by_qid(run, [r["qid"] for r in rewordings])
    by_base = defaultdict(list)
    for r in rewordings:
        x = lines[r["qid"]]
        by_base[r["base_qid"]].append(verdict.normalize(x["verdict"]) if x["parse_ok"] else None)
    return [int(None not in v and len(set(v)) == 1) for _, v in sorted(by_base.items())]


def unanswerable(run: Sequence[dict], questions: Sequence[dict]) -> list[int]:
    """Per question the sources cannot answer: 1 if the system said "I don't know"."""
    lines = _by_qid(run, [q["qid"] for q in questions])
    return [int(verdict.normalize(lines[q["qid"]]["verdict"]) == verdict.UNKNOWN)
            for q in questions]
