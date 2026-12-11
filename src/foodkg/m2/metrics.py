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


def gold_of(q: dict) -> list:
    """A question's gold paths: ``gold_paths`` (m2_train / m2_val) or ``gold_edge_ids``
    (test questions)."""
    if "gold_paths" in q:
        return q["gold_paths"] or []
    return q.get("gold_edge_ids") or []


def retrieval_rows(questions: Sequence[dict], graph, ranker, variant: str, seed: int,
                   keep: int = 20, aliases=None) -> list[dict]:
    """One ``retrieval_run`` row per question (DATA_CONTRACTS §8): {"qid", "variant", "seed",
    "ranked": [{"edge_ids", "score"}] (top ``keep``), "gold_paths"}. Retrieval goes through
    ``qa.retrieve`` (link -> candidates -> rank), as in every system."""
    from foodkg.qa.retrieve import retrieve

    rows = []
    for q in questions:
        top = retrieve(q["question"], graph, ranker, k=keep, aliases=aliases)["paths"]
        rows.append({"qid": q["qid"], "variant": variant, "seed": seed,
                     "ranked": [{"edge_ids": p["edge_ids"], "score": p["score"]} for p in top],
                     "gold_paths": gold_of(q)})
    return rows


def recall_by_type(rows: Sequence[dict], questions: Sequence[dict], k: int = 5) -> dict:
    """{"all": recall_at_k(...), "<type>": ...} from ``retrieval_rows`` (same order)."""
    ranked = [[p["edge_ids"] for p in r["ranked"]] for r in rows]
    gold = [r["gold_paths"] for r in rows]
    out = {"all": recall_at_k(ranked, gold, k)}
    for t in sorted({q["type"] for q in questions}):
        idx = [i for i, q in enumerate(questions) if q["type"] == t]
        out[t] = recall_at_k([ranked[i] for i in idx], [gold[i] for i in idx], k)
    return out


def evaluate(questions: Sequence[dict], graph, ranker, k: int = 5, aliases=None) -> dict:
    """Recall@k of ``ranker`` over the question records, overall and by question type
    (``retrieval_rows`` + ``recall_by_type``)."""
    rows = retrieval_rows(questions, graph, ranker, getattr(ranker, "name", ""), 0, keep=k,
                          aliases=aliases)
    return recall_by_type(rows, questions, k)


VARIANTS = ("bm25", "untrained", "stage1", "stage2")


def check_final(variant: str, seed: int) -> None:
    """Test questions only with the final M2 checkpoints in configs/m2.yaml (LEAKAGE rule
    20); a trained variant only with one of their seeds."""
    from foodkg.config import load_config

    ckpt = load_config("m2").get("checkpoints") or {}
    if not ckpt.get("final"):
        raise SystemExit("configs/m2.yaml has no final M2 checkpoints: test questions are "
                         "off limits until they are merged (LEAKAGE rule 20)")
    if variant in ("stage1", "stage2") and seed not in ckpt["seeds"]:
        raise SystemExit(f"seed {seed} is not one of the final M2 seeds {ckpt['seeds']}")


def make_ranker(variant: str, seed: int):
    from foodkg.m2 import rankers

    if variant == "bm25":
        return rankers.BM25Ranker()
    if variant == "untrained":
        return rankers.EncoderRanker()
    if variant == "stage1":
        return rankers.M2Stage1Ranker(seed)
    if variant == "stage2":
        return rankers.M2Stage2Ranker(seed)
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def run_retrieval(variant: str, seed: int, questions_name: str,
                  graph_version: str = "repaired") -> dict:
    """Script 10. ``m2_val``: Recall@5, nothing written. ``test_questions``: only with the
    final checkpoints; writes ``retrieval_run`` (top 20 per question)."""
    import json

    from foodkg.config import path
    from foodkg.graph.io import load_graph
    from foodkg.m2.train import read_jsonl

    if questions_name not in ("m2_val", "test_questions"):
        raise ValueError(f"unknown question set {questions_name!r}")
    if questions_name == "test_questions":
        check_final(variant, seed)
    file = path(questions_name)
    if not file.exists():
        raise SystemExit(f"{questions_name} not found at {file}"
                         + (" (hidden? bash tools/hide_test_set.sh status)"
                            if questions_name == "test_questions" else ""))
    questions = read_jsonl(file)
    rows = retrieval_rows(questions, load_graph(graph_version), make_ranker(variant, seed),
                          variant, seed)
    out = {"questions": len(questions), "recall": recall_by_type(rows, questions),
           "written": None}
    if questions_name == "test_questions":
        run_file = path("retrieval_run", variant=variant, seed=seed, mkdir=True)
        with open(run_file, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out["written"] = run_file
    return out
