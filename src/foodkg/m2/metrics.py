"""Recall@5: the share of questions whose gold paths are ALL in the ranker's top 5.

    from foodkg.m2.metrics import recall_at_k, evaluate
    recall_at_k([[["e1"], ["e2", "e3"]]], [[["e2", "e3"]]], k=5)   # {"recall": 1.0, ...}
    evaluate(questions, graph, ranker)                             # m2_val, by question type
    run_misses(seed=0)            # S16: 20 test misses of stage 1 + 2 with their reasons

Questions without gold paths ("does not contain", "I don't know") are left out of the share
and counted in ``n_no_gold`` (playbook S12).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

from collections import Counter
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


# ------------------------------------------------------------------ S16: why the misses miss

# The reasons the code decides, the first that applies. "graph lacks the fact" is decided by
# a person (Moussa) in ``confirmed_reason``; the code never writes it.
MISS_REASONS = ("linking failed", "gold not among the candidates", "ranked 6-20",
                "ranked below 20")
CONFIRMED_REASONS = (*MISS_REASONS, "graph lacks the fact")
MISS_COLUMNS = ("qid", "variant", "seed", "type", "lang", "gold_rank", "reason",
                "confirmed_reason", "notes")


def is_miss(row: dict, k: int = 5) -> bool:
    """A ``retrieval_run`` row with gold paths whose gold paths are not all in the top k."""
    if not row["gold_paths"]:
        return False
    return not recall_at_k([[p["edge_ids"] for p in row["ranked"]]], [row["gold_paths"]],
                           k)["hits"]


def gold_rank(row: dict) -> int | None:
    """1-based rank of the LAST gold path in the kept top 20; None if one is not there."""
    ranks = [i + 1 for i, p in enumerate(row["ranked"])]
    where = {tuple(p["edge_ids"]): r for p, r in zip(row["ranked"], ranks, strict=True)}
    found = [where.get(tuple(g)) for g in row["gold_paths"]]
    return None if None in found else max(found)


def miss_reason(row: dict, question: dict, entities: dict, candidates: list[dict]) -> str:
    """Why a miss missed (S16), the first that applies: the dish was not linked to the
    question's dish; a gold path is not among the candidate paths; all gold paths are in the
    kept top 20 (ranked 6-20); otherwise they are candidates ranked below 20."""
    if entities.get("dish") != question["dish"]:
        return "linking failed"
    have = {tuple(p["edge_ids"]) for p in candidates}
    if any(tuple(g) not in have for g in row["gold_paths"]):
        return "gold not among the candidates"
    if gold_rank(row) is not None:
        return "ranked 6-20"
    return "ranked below 20"


def pick_misses(runs: dict[str, list[dict]], n: int, seed: int, k: int = 5
                ) -> list[tuple[str, dict]]:
    """``n`` misses in all, shared evenly between the variants of ``runs`` ({variant: rows});
    a variant with fewer misses than its share gives the rest to the others. Random with
    ``seed``, then sorted by variant and qid."""
    import random

    rng = random.Random(seed)
    pools = {v: [r for r in rows if is_miss(r, k)] for v, rows in sorted(runs.items())}
    for pool in pools.values():
        rng.shuffle(pool)
    picked: dict[str, list[dict]] = {v: [] for v in pools}
    while sum(map(len, picked.values())) < n and any(pools.values()):
        for v in pools:
            if pools[v] and sum(map(len, picked.values())) < n:
                picked[v].append(pools[v].pop())
    return [(v, r) for v in picked for r in sorted(picked[v], key=lambda r: r["qid"])]


def miss_rows(picked: Sequence[tuple[str, dict]], questions: Sequence[dict], graph,
              aliases=None) -> list[dict]:
    """The ``retrieval_misses`` rows of the picked misses: ``reason`` from the code,
    ``confirmed_reason`` and ``notes`` empty for the person who checks them."""
    from foodkg.qa.retrieve import link_and_candidates

    by_qid = {q["qid"]: q for q in questions}
    out = []
    for variant, row in picked:
        q = by_qid[row["qid"]]
        entities, candidates = link_and_candidates(q["question"], graph, aliases)
        rank = gold_rank(row)
        out.append({"qid": q["qid"], "variant": variant, "seed": row["seed"], "type": q["type"],
                    "lang": q["lang"], "gold_rank": "" if rank is None else rank,
                    "reason": miss_reason(row, q, entities, candidates),
                    "confirmed_reason": "", "notes": ""})
    return out


def run_misses(seed: int, n: int = 20, variants: Sequence[str] = ("stage1", "stage2"),
               graph_version: str = "repaired") -> dict:
    """Script 10 ``--misses``: ``n`` misses of the ``variants``' test runs (seed ``seed``) with
    their reasons, written to ``retrieval_misses``. Never overwrites a file that already has a
    confirmed reason."""
    import csv
    import json

    from foodkg.config import path
    from foodkg.graph.io import load_graph
    from foodkg.m2.train import read_jsonl

    out_file = path("retrieval_misses", mkdir=True)
    if out_file.exists():
        with open(out_file, encoding="utf-8", newline="") as f:
            if any(r.get("confirmed_reason") for r in csv.DictReader(f)):
                raise SystemExit(f"{out_file} already has confirmed reasons: move it away first")
    runs = {}
    for v in variants:
        f = path("retrieval_run", variant=v, seed=seed)
        if not f.exists():
            raise SystemExit(f"{f} not found: run script 10 --variant {v} --seed {seed} "
                             "--questions test_questions first")
        runs[v] = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
    picked = pick_misses(runs, n, seed)
    rows = miss_rows(picked, read_jsonl(path("test_questions")), load_graph(graph_version))
    with open(out_file, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MISS_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"written": out_file, "rows": len(rows),
            "misses": {v: sum(is_miss(r) for r in rs) for v, rs in runs.items()},
            "reasons": dict(Counter(r["reason"] for r in rows))}
