"""Recall@5: the share of questions whose gold paths are ALL in the ranker's top 5.

    from foodkg.m2.metrics import recall_at_k, evaluate
    recall_at_k([[["e1"], ["e2", "e3"]]], [[["e2", "e3"]]], k=5)   # {"recall": 1.0, ...}
    evaluate(questions, graph, ranker)                             # m2_val, by question type

Questions without gold paths ("does not contain", "I don't know") are left out of the share
and counted in ``n_no_gold`` (playbook S12).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

from collections.abc import Sequence


def recall_at_k(
    ranked: Sequence[Sequence[Sequence[str]]],
    gold: Sequence[Sequence[Sequence[str]]],
    k: int = 5,
) -> dict:
    """``ranked[i]``: question i's paths best first, each a list of edge ids; ``gold[i]``: its
    gold paths. Returns {"recall", "hits", "n", "n_no_gold"}; ``recall`` is None if n = 0."""
    if len(ranked) != len(gold):
        raise ValueError(f"{len(ranked)} rankings for {len(gold)} questions")
    hits = n = skipped = 0
    for r, g in zip(ranked, gold, strict=True):
        if not g:
            skipped += 1
            continue
        n += 1
        top = {tuple(p) for p in list(r)[:k]}
        hits += all(tuple(p) in top for p in g)
    return {"recall": hits / n if n else None, "hits": hits, "n": n, "n_no_gold": skipped}


def evaluate(questions: Sequence[dict], graph, ranker, k: int = 5, aliases=None) -> dict:
    """Recall@k of ``ranker`` over the question records (``m2_val`` format), through the same
    path every system uses (``qa.retrieve``: link -> candidates -> rank). Returns
    {"all": recall_at_k(...), "<type>": recall_at_k(...) per question type}."""
    from foodkg.qa.retrieve import retrieve

    ranked = [[p["edge_ids"] for p in retrieve(q["question"], graph, ranker, k=k,
                                               aliases=aliases)["paths"]]
              for q in questions]
    gold = [q["gold_paths"] for q in questions]
    out = {"all": recall_at_k(ranked, gold, k)}
    for t in sorted({q["type"] for q in questions}):
        idx = [i for i, q in enumerate(questions) if q["type"] == t]
        out[t] = recall_at_k([ranked[i] for i in idx], [gold[i] for i in idx], k)
    return out
