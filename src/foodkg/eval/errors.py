"""Why did "ours" get a question wrong? One cause per wrong answer, the first that applies:

1. linking          the question was linked to another dish, or to none
2. missing fact     the graph lacks the fact (``missing`` of the question, checked by Member 1)
3. retrieval miss   a gold path is not among the 5 facts the LLM got
4. LLM reasoning    every gold path was given and the verdict is still wrong

The reference itself may be wrong: that is found by people (Member 1's blind answers), so a
question listed in ``reference_errors`` is counted as ``reference error`` before anything else.
For each cause the table also counts how many of these questions the oracle (gold paths given)
gets right: a retrieval miss the oracle also fails would not be fixed by a better retriever.

Owner: Member 4.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

CAUSES = ("reference error", "linking", "missing fact", "retrieval miss", "LLM reasoning")


def cause(line: Mapping, question: Mapping, linked_dish: str | None) -> str:
    if linked_dish != question["dish"]:
        return "linking"
    if question["missing"]:
        return "missing fact"
    given = {tuple(f["edge_ids"]) for f in line["facts"]}
    if any(tuple(p) not in given for p in question["gold_edge_ids"]):
        return "retrieval miss"
    return "LLM reasoning"


def breakdown(
    run: Sequence[Mapping], rows: Sequence[Mapping], questions: Sequence[Mapping],
    link_dish: Callable[[str], str | None], oracle_rows: Sequence[Mapping] = (),
    reference_errors: Sequence[str] = (),
) -> list[dict]:
    """Every wrong answer: ``{"qid", "type", "cause", "oracle_correct"}``.

    ``rows``: ``score.scored`` of ``run``; ``link_dish(question text)`` -> dish id or None;
    ``oracle_rows``: the scored oracle run (``oracle_correct`` is None without it).
    """
    if not any(q["gold_edge_ids"] for q in questions):
        raise ValueError("no question has gold_edge_ids: fill them first (foodkg.eval.gold)")
    lines = {x["qid"]: x for x in run}
    by_qid = {q["qid"]: q for q in questions}
    oracle = {r["qid"]: r["correct"] for r in oracle_rows}
    out = []
    for r in rows:
        if r["correct"]:
            continue
        q = by_qid[r["qid"]]
        why = ("reference error" if r["qid"] in reference_errors
               else cause(lines[r["qid"]], q, link_dish(q["question"])))
        out.append({"qid": r["qid"], "type": r["type"], "cause": why,
                    "oracle_correct": oracle.get(r["qid"])})
    return out
