"""retrieve(): question -> linked entities -> candidate paths -> ranked -> top k.

    from foodkg.graph.io import load_graph
    from foodkg.m2.rankers import BM25Ranker
    from foodkg.qa.retrieve import retrieve

    r = retrieve("Is kibbeh OK for heart disease?", load_graph("v0"), BM25Ranker())
    r["entities"]       # link(): {"dish", "condition", "allergen", "nutrient", "matches"}
    r["n_candidates"]   # how many candidate paths the dish has (<= max_paths_per_question)
    r["paths"]          # the top k path dicts, best first, each with its "score" added

The ranker is a parameter (anything with ``rank(question, paths)``: BM25, the untrained
encoder, M2 stage 1 or 2), so every graph system runs the same code and differs only in the
ranker (RQ2; LEAKAGE rule 14: every system passes exactly k = 5 facts). The oracle system does
not call this: it passes the question's gold paths (``graph.paths.gold_paths``) directly.

No dish linked -> no candidates -> ``paths = []``; the answer step then says "I don't know".
Linking threshold, hops and the path cap come from ``configs/m2.yaml``.

Owner: Member 3 (task S11). See README.md.
"""

from __future__ import annotations

import pandas as pd

from foodkg.config import load_config, path
from foodkg.graph.paths import candidate_paths
from foodkg.qa.link import link

_ALIASES: pd.DataFrame | None = None


def default_aliases() -> pd.DataFrame:
    """``path("aliases")``, read once per process."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = pd.read_csv(path("aliases"))
    return _ALIASES


def link_and_candidates(question: str, graph, aliases=None) -> tuple[dict, list[dict]]:
    """The first two steps of ``retrieve``: (``link()`` entities, candidate paths), with the
    threshold, hops and cap of ``configs/m2.yaml``. Also used by the miss analysis (S16)."""
    cfg = load_config("m2")
    aliases = default_aliases() if aliases is None else aliases
    entities = link(question, aliases, fuzzy_threshold=cfg["fuzzy_threshold"])
    candidates = candidate_paths(
        graph, entities, max_hops=cfg["max_hops"], cap=cfg["max_paths_per_question"]
    )
    return entities, candidates


def retrieve(question: str, graph, ranker, k: int = 5, aliases=None) -> dict:
    """{"entities": link(...), "n_candidates": int, "paths": the top k path dicts, each +
    "score"}. No dish linked -> no candidates -> paths = [] (the answer step then says I
    don't know).

    ``graph`` is a ``foodkg.graph.io.Graph``; ``aliases`` defaults to ``path("aliases")``.
    The returned path dicts are copies: the candidates themselves are not changed.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    entities, candidates = link_and_candidates(question, graph, aliases)
    ranked = ranker.rank(question, candidates) if candidates else []
    top = [{**p, "score": float(s)} for p, s in ranked[:k]]
    return {"entities": entities, "n_candidates": len(candidates), "paths": top}
