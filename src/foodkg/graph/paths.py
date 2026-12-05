"""Candidate paths and gold paths: graph facts written as sentences that keep their edge ids.

    from foodkg.graph.paths import candidate_paths, gold_paths
    entities = link(question, aliases)          # {"dish", "condition", "allergen", "nutrient"}
    paths = candidate_paths(graph, entities)    # every schema path from the dish, <= 3 hops
    gold = gold_paths(graph, {"type": "suitability", "dish": ..., "condition": ...})

A *path* is the object of docs/DATA_CONTRACTS.md §9:
    {"path_id": "p_<12 hex>", "edge_ids": [...], "text": "...", "predicted": bool}

Paths always start at the linked dish. The shapes (relations in order):

    has_level                                     Falafel has salt: high.
    has_level -> limit_for | avoid_for            ... Salt: high is a limit for high blood pressure.
    contains                                      Hummus contains tahini.
    contains -> in_group                          ... Tahini is in the sesame group.
    may_contain -> in_group                       Hummus may contain sesame seeds (predicted). ...
    contains -> has_level                         ... Tahini has fat: high.
    contains -> has_level -> limit_for | avoid_for

``graph`` is a ``foodkg.graph.io.Graph`` (only ``graph.edges`` and ``graph.name`` are used).
Edges with status ``removed`` are never used. Any edge that is M1-predicted (relation
``may_contain`` or status ``predicted``) makes the path ``predicted`` and its sentence ends
with "(predicted)".

Gold paths (the facts that decide the reference verdict, with ``foodkg.verdict``):
    level           the dish's has_level edge for that nutrient
    suitability     every rule that fires (dish has_level L, L limit_for/avoid_for C); if none
                    fires ("fine"), the dish's has_level edges of the nutrients that C's rules
                    mention; "I don't know" -> none
    allergen        "contains" -> every sourced contains -> in_group path to the group;
                    "may contain" -> the predicted paths to the group; otherwise none
    two_constraint  the union of the suitability and allergen parts

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

from foodkg import verdict
from foodkg.levels import NUTRIENTS

# Paths of these relation sequences, starting at the dish.
SHAPES: tuple[tuple[str, ...], ...] = (
    ("has_level",),
    ("has_level", "rule"),
    ("contains",),
    ("contains", "in_group"),
    ("may_contain", "in_group"),
    ("contains", "has_level"),
    ("contains", "has_level", "rule"),
)
_RULES = ("limit_for", "avoid_for")


def path_id(edge_ids: list[str]) -> str:
    """``"p_" + sha1("|".join(edge_ids))[:12]``."""
    return "p_" + hashlib.sha1("|".join(edge_ids).encode("utf-8")).hexdigest()[:12]


def _is_predicted(e: dict) -> bool:
    return e["relation"] == "may_contain" or e["status"] == "predicted"


def _level_parts(node: str) -> tuple[str, str]:
    """'level:saturated_fat:high' -> ('saturated_fat', 'high')."""
    _, nutrient, level = node.split(":")
    return nutrient, level


def _level_text(node: str) -> str:
    nutrient, level = _level_parts(node)
    return f"{nutrient.replace('_', ' ')}: {level}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


class _Adjacency:
    """Out-edges per head node, as dicts, built once per graph (removed edges dropped)."""

    def __init__(self, graph) -> None:
        self.graph = graph
        self.out: dict[str, list[dict]] = defaultdict(list)
        cols = ["edge_id", "head", "relation", "tail", "status"]
        for e in graph.edges[cols].to_dict("records"):
            if e["status"] != "removed":
                self.out[e["head"]].append(e)
        for edges in self.out.values():
            edges.sort(key=lambda e: e["edge_id"])
        self._names: dict[str, str] = {}

    def name(self, node: str) -> str:
        if node not in self._names:
            self._names[node] = str(self.graph.name(node, "en"))
        return self._names[node]

    def sentence(self, e: dict) -> str:
        h, r, t = e["head"], e["relation"], e["tail"]
        if r == "has_level":
            s = f"{self.name(h)} has {_level_text(t)}."
        elif r == "limit_for":
            s = f"{_level_text(h)} is a limit for {self.name(t)}."
        elif r == "avoid_for":
            s = f"{_level_text(h)} should be avoided with {self.name(t)}."
        elif r == "contains":
            s = f"{self.name(h)} contains {self.name(t)}."
        elif r == "may_contain":
            s = f"{self.name(h)} may contain {self.name(t)}."
        elif r == "in_group":
            s = f"{self.name(h)} is in the {self.name(t)} group."
        else:
            raise ValueError(f"no sentence for relation {r!r}")
        if _is_predicted(e):
            s = s[:-1] + " (predicted)."
        return _cap(s)

    def make(self, edges: list[dict]) -> dict:
        ids = [e["edge_id"] for e in edges]
        return {
            "path_id": path_id(ids),
            "edge_ids": ids,
            "text": " ".join(self.sentence(e) for e in edges),
            "predicted": any(_is_predicted(e) for e in edges),
        }


# One adjacency per graph object (the graph is kept so its id() cannot be reused).
_CACHE: dict[int, _Adjacency] = {}


def _adjacency(graph) -> _Adjacency:
    adj = _CACHE.get(id(graph))
    if adj is None or adj.graph is not graph:
        if len(_CACHE) >= 4:
            _CACHE.clear()
        adj = _Adjacency(graph)
        _CACHE[id(graph)] = adj
    return adj


def _walk(adj: _Adjacency, dish: str, max_hops: int) -> list[list[dict]]:
    """Every path of a SHAPE (at most ``max_hops`` edges) from ``dish``, as lists of edges."""
    found: list[list[dict]] = []
    shapes = [s for s in SHAPES if len(s) <= max_hops]
    for shape in shapes:
        partial: list[list[dict]] = [[]]
        for step in shape:
            relations = _RULES if step == "rule" else (step,)
            nxt = []
            for p in partial:
                node = p[-1]["tail"] if p else dish
                for e in adj.out.get(node, []):
                    if e["relation"] in relations:
                        nxt.append(p + [e])
            partial = nxt
        found.extend(partial)
    return found


def _ends_at_linked(edges: list[dict], entities: dict) -> bool:
    end = edges[-1]["tail"]
    if end in (entities.get("condition"), entities.get("allergen")):
        return True
    nutrient = entities.get("nutrient")
    return bool(nutrient) and end.startswith("level:") and _level_parts(end)[0] == nutrient


def candidate_paths(graph, entities: dict, max_hops: int = 3, cap: int = 300) -> list[dict]:
    """Every schema path of up to ``max_hops`` edges from the linked dish, as path dicts.

    Order (and, above ``cap``, what is kept): paths that end at the linked condition,
    allergen or nutrient first, then shorter paths, then by ``path_id``. No linked dish ->
    [].
    """
    dish = entities.get("dish")
    if not dish:
        return []
    adj = _adjacency(graph)
    walked = _walk(adj, dish, max_hops)
    walked.sort(
        key=lambda es: (not _ends_at_linked(es, entities), len(es), path_id(_ids(es)))
    )
    return [adj.make(es) for es in walked[:cap]]


def _ids(edges: list[dict]) -> list[str]:
    return [e["edge_id"] for e in edges]


# ---------------------------------------------------------------- gold paths


def _dish_levels(adj: _Adjacency, dish: str) -> dict[str, dict]:
    """nutrient -> the dish's has_level edge (first by edge_id if several)."""
    levels: dict[str, dict] = {}
    for e in adj.out.get(dish, []):
        if e["relation"] == "has_level":
            levels.setdefault(_level_parts(e["tail"])[0], e)
    return levels


def _condition_rules(adj: _Adjacency, condition: str) -> list[dict]:
    """Rule edges (level -> condition) of one condition."""
    rules = []
    for nutrient in NUTRIENTS:
        for lvl in ("low", "medium", "high"):
            node = f"level:{nutrient}:{lvl}"
            for e in adj.out.get(node, []):
                if e["relation"] in _RULES and e["tail"] == condition:
                    rules.append(e)
    return rules


def _suitability(adj: _Adjacency, dish: str, condition: str) -> tuple[str, list[dict]]:
    levels = _dish_levels(adj, dish)
    rules = _condition_rules(adj, condition)
    rows = [
        {
            "condition": condition,
            "nutrient": _level_parts(r["head"])[0],
            "level": _level_parts(r["head"])[1],
            "relation": r["relation"],
        }
        for r in rules
    ]
    v = verdict.condition_verdict(
        {n: _level_parts(e["tail"])[1] for n, e in levels.items()}, rows
    )
    if v == verdict.UNKNOWN:
        return v, []
    fired = [
        [levels[row["nutrient"]], r]
        for row, r in zip(rows, rules, strict=True)
        if row["nutrient"] in levels and levels[row["nutrient"]]["tail"] == r["head"]
    ]
    if fired:
        return v, [adj.make(p) for p in fired]
    mentioned = sorted({row["nutrient"] for row in rows})
    return v, [adj.make([levels[n]]) for n in mentioned if n in levels]


def _allergen(adj: _Adjacency, dish: str, allergen: str) -> tuple[str, list[dict]]:
    sourced, predicted = [], []
    has_data = False
    for e in adj.out.get(dish, []):
        if e["relation"] not in ("contains", "may_contain"):
            continue
        if not _is_predicted(e):
            has_data = True
        for g in adj.out.get(e["tail"], []):
            if g["relation"] == "in_group" and g["tail"] == allergen:
                path = [e, g]
                (predicted if any(_is_predicted(x) for x in path) else sourced).append(path)
    v = verdict.allergen_verdict(has_data, bool(sourced), bool(predicted))
    if v == "contains":
        return v, [adj.make(p) for p in sourced]
    if v == "may contain":
        return v, [adj.make(p) for p in predicted]
    return v, []


def reference(graph, q: dict) -> tuple[str, list[dict]]:
    """(verdict, gold paths) of a question ``{"type", "dish", "nutrient", "condition",
    "allergen"}`` from the graph, with the rules of ``foodkg.verdict``."""
    adj = _adjacency(graph)
    qtype, dish = q["type"], q["dish"]
    if qtype == "level":
        e = _dish_levels(adj, dish).get(q["nutrient"])
        levels = {q["nutrient"]: _level_parts(e["tail"])[1]} if e else {}
        return verdict.level_verdict(levels, q["nutrient"]), ([adj.make([e])] if e else [])
    if qtype == "suitability":
        return _suitability(adj, dish, q["condition"])
    if qtype == "allergen":
        return _allergen(adj, dish, q["allergen"])
    if qtype == "two_constraint":
        v1, p1 = _suitability(adj, dish, q["condition"])
        v2, p2 = _allergen(adj, dish, q["allergen"])
        seen = {p["path_id"] for p in p1}
        union = p1 + [p for p in p2 if p["path_id"] not in seen]
        return verdict.two_constraint_verdict(v1, v2), union
    raise ValueError(f"unknown question type {qtype!r}")


def gold_paths(graph, q: dict) -> list[dict]:
    """The paths that decide the reference verdict of ``q`` (see the module docstring).
    ``q``: {"type", "dish", "nutrient", "condition", "allergen"} (test, dev or training)."""
    return reference(graph, q)[1]
