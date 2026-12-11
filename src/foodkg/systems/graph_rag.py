"""Every graph system: one function, with the graph, the ranker and the levels as parameters.

    run(questions, "repaired", EncoderRanker(), system="graph_rag_untrained")
    run(questions, "repaired", M2Stage2Ranker(0), system="ours")
    run(questions, "v0", M2Stage2Ranker(0), system="ours_before_repair")
    run(questions, "repaired", M2Stage2Ranker(0), levels="predicted",
        system="ours_predicted_levels")
    run_oracle(questions, "repaired")          # the gold paths instead of a ranker

``SPECS`` is the table of src/foodkg/systems/README.md in code. ``levels="predicted"``: the
test dishes' LU level edges are taken out of the graph and M1's ``main_seed0`` predictions are
put in (``source m1``, ``status predicted``), so no measured level of a test dish is left.

Owner: Member 4.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from foodkg import schema
from foodkg.config import path
from foodkg.data import arab
from foodkg.graph.io import Graph, load_graph
from foodkg.graph.paths import gold_paths
from foodkg.levels import LEVELS, NUTRIENTS
from foodkg.qa.retrieve import retrieve
from foodkg.systems.runs import answer_lines


@dataclass(frozen=True)
class Spec:
    graph: str                 # v0 or repaired
    ranker: str                # untrained, stage1, stage2 or gold (the oracle)
    levels: str = "graph"


SPECS = {
    "graph_rag_untrained": Spec("repaired", "untrained"),
    "ours": Spec("repaired", "stage2"),
    "ours_before_repair": Spec("v0", "stage2"),
    "ours_m2_stage1_only": Spec("repaired", "stage1"),
    "ours_predicted_levels": Spec("repaired", "stage2", "predicted"),
    "oracle_gold_paths": Spec("repaired", "gold"),
}


STAND_INS = ("untrained", "stage1")


def ranker_of(system: str, stand_in: str | None = None) -> str:
    """The ranker a system runs with. ``stand_in`` (``m2_stand_in`` of configs/eval.yaml) takes
    the place of stage 2 in **every** system that has it, so ours and its ablations still differ
    in one thing only. No stand-in for ``ours_m2_stage1_only``: it would not be that ablation."""
    if stand_in is not None and stand_in not in STAND_INS:
        raise ValueError(f"m2_stand_in must be null or one of {STAND_INS}, not {stand_in!r}")
    ranker = SPECS[system].ranker
    return stand_in if stand_in and ranker == "stage2" else ranker


def make_ranker(name: str, seed: int):
    """The ranker of a ``Spec``. The trained ones are Member 3's (``foodkg.m2.rankers``)."""
    from foodkg.m2 import rankers

    if name == "bm25":
        return rankers.BM25Ranker()
    if name == "untrained":
        return rankers.EncoderRanker()
    cls = {"stage1": "M2Stage1Ranker", "stage2": "M2Stage2Ranker"}[name]
    if not hasattr(rankers, cls):
        raise SystemExit(f"foodkg.m2.rankers has no {cls} yet: ask Moussa (S12 / S13)")
    return getattr(rankers, cls)(seed)


def with_predicted_levels(
    graph: Graph, predictions: pd.DataFrame, test_slugs: Sequence[str]
) -> Graph:
    """A copy of ``graph`` where every test dish has M1's predicted levels and no other.

    ``predictions``: ``m1_level_predictions``; only its ``main_seed0`` rows are used.
    """
    dishes = [schema.dish_id(s) for s in test_slugs]
    dishes = [d for d in dishes if d in graph.nodes.index]
    main = predictions[predictions["model"] == "main_seed0"]
    pred = {(r["dish"], r["nutrient"]): r for r in main.to_dict("records")}
    rows = []
    for d in dishes:
        for n in NUTRIENTS:
            if (d, n) not in pred:
                raise ValueError(f"m1_level_predictions has no main_seed0 row for {d}, {n}")
            p = pred[(d, n)]
            tail = schema.level_id(n, p["predicted_level"])
            rows.append({
                "edge_id": schema.edge_id(d, "has_level", tail, "m1"), "head": d,
                "relation": "has_level", "tail": tail, "source": "m1", "source_ref": "m1 seed0",
                "confidence": max(float(p[f"p_{lv}"]) for lv in LEVELS),
                "status": "predicted", "evidence": "", "split": "test",
            })
    known = (graph.edges["relation"] == "has_level") & graph.edges["head"].isin(dishes)
    edges = pd.concat(
        [graph.edges[~known], pd.DataFrame(rows, columns=list(schema.EDGE_COLUMNS))],
        ignore_index=True,
    )
    return Graph(nodes=graph.nodes, edges=edges)


def load(graph_version: str, levels: str = "graph") -> Graph:
    graph = load_graph(graph_version)
    if levels == "graph":
        return graph
    if levels != "predicted":
        raise ValueError(f"levels must be graph or predicted, not {levels!r}")
    return with_predicted_levels(
        graph, pd.read_csv(path("m1_level_predictions")), arab.split()["test"])


def run(
    questions: Sequence[dict], graph_version: str, ranker, levels: str = "graph", k: int = 5,
    *, system: str, seed: int = 0, aliases: pd.DataFrame | None = None,
) -> list[dict]:
    """Retrieve the top ``k`` paths of every question, then ask the LLM. The question text is
    all ``retrieve`` sees: the annotated dish, condition or reference is never used."""
    graph = load(graph_version, levels)
    facts = [retrieve(q["question"], graph, ranker, k=k, aliases=aliases)["paths"]
             for q in questions]
    return answer_lines(questions, facts, system, seed)


def oracle_facts(graph: Graph, question: dict) -> list[dict]:
    """The question's checked gold paths (``gold_edge_ids``) as facts.

    The sentences come from ``gold_paths``; a gold path the graph no longer gives is an error,
    so the oracle can never quietly answer from other facts than the checked ones.
    """
    wanted = [tuple(p) for p in question["gold_edge_ids"]]
    if not wanted:
        return []
    found = {tuple(p["edge_ids"]): p for p in gold_paths(graph, question)}
    lost = [p for p in wanted if p not in found]
    if lost:
        raise ValueError(f"{question['qid']}: gold paths {lost} are not in this graph")
    return [found[p] for p in wanted]


def run_oracle(questions: Sequence[dict], graph_version: str = "repaired", *,
               system: str = "oracle_gold_paths", seed: int = 0) -> list[dict]:
    graph = load_graph(graph_version)
    if not any(q["gold_edge_ids"] for q in questions):
        raise SystemExit("no question has gold_edge_ids yet: fill them first (playbook A14)")
    return answer_lines(questions, [oracle_facts(graph, q) for q in questions], system, seed)
