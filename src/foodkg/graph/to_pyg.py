"""The PyG graph M1 trains on: GNN edges + reverses, dish labels, masks. Owner: Member 2.

    from foodkg.graph.io import load_graph
    from foodkg.graph.to_pyg import build

    m1 = build(load_graph("v0"), torch.load(path("node_features")), split, fndds_dishes, cfg)
    m1.data            # x [N, 388] (= 384 + 4), edge_index [2, E], edge_type [E]
    m1.y[m1.masks["fndds_train"]]

Edges (LEAKAGE rule 5): only rows with ``schema.in_gnn_graph(head, relation)`` and status not
``removed``, i.e. dish-contains-ingredient (type 0), ingredient-has_level (1),
ingredient-in_group (2), plus one reverse edge each (types 3-5). Dish ``has_level`` edges are
LABELS, never edges. ``hide_edges`` (edge ids) leaves edges out together with their reverses
(link hold-out, CV folds). Nodes without GNN edges (conditions) are still indexed.

Labels ``y`` [num_dishes, 4] (nutrients in ``levels.NUTRIENTS`` order; 0/1/2 = low/medium/high;
-1 = missing): FNDDS dishes from their ``fndds`` has_level edges, Arab training dishes from
``aub`` / ``calc``. **Arab test dishes are always -1** (rule 6); only ``arab_test_labels`` reads
their ``lu`` levels, and only metrics code calls it. ``hide_label_dishes`` sets more rows to -1
(CV folds).

Masks over dishes: ``fndds_train/val/test`` from ``fndds_dishes.split``; ``arab_val`` =
``val_arab_dishes`` (10) of the 71 training dishes drawn with ``split_seed``, ``arab_train`` the
others. ``drop_fndds=True`` removes FNDDS dishes and their edges (the Arab-only run).
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from foodkg import schema
from foodkg.levels import LEVELS, NUTRIENTS

if TYPE_CHECKING:
    import torch

REL = ["contains", "has_level", "in_group", "rev_contains", "rev_has_level", "rev_in_group"]
LABEL_SOURCES = {"fndds": ("fndds",), "arab": ("aub", "calc")}  # dish has_level -> label
TEST_LABEL_SOURCE = "lu"
MASKS = ("fndds_train", "fndds_val", "fndds_test", "arab_train", "arab_val")


@dataclass
class M1Data:
    data: Any                      # torch_geometric.data.Data: x, edge_index, edge_type
    node_ids: list[str]
    index: dict[str, int]
    dish: torch.Tensor             # node indices of all dishes (FNDDS + Arab), in node order
    y: torch.Tensor                # [num_dishes, 4] in {0, 1, 2}; -1 = missing (Arab test: always)
    masks: dict[str, torch.Tensor]  # bool over dishes, keys MASKS
    contains: torch.Tensor         # [2, C] (dish, ingredient) node indices of every contains edge
    contains_edge_ids: list[str]   # edge id of each column of ``contains`` (hidden ones included)


def _gnn_edges(edges: pd.DataFrame) -> pd.DataFrame:
    keep = [
        status != "removed" and schema.in_gnn_graph(head, rel)
        for head, rel, status in zip(edges["head"], edges["relation"], edges["status"],
                                     strict=True)
    ]
    return edges[keep]


def arab_val_dishes(train_slugs: list[str], n: int, seed: int) -> set[str]:
    """The ``n`` Arab training dishes used for validation (sorted, then drawn with ``seed``)."""
    return set(random.Random(seed).sample(sorted(train_slugs), min(n, len(train_slugs))))


def build(
    graph,
    features: Mapping[str, Any],
    split: Mapping[str, list[str]],
    fndds_dishes: pd.DataFrame | None,
    cfg: Mapping,
    *,
    hide_edges: set[str] = frozenset(),
    hide_label_dishes: set[str] = frozenset(),
    drop_fndds: bool = False,
) -> M1Data:
    """M1's graph from a ``load_graph`` Graph and the saved ``node_features``.

    split: split.json (``train`` / ``test`` slugs); fndds_dishes: its food_code and split
    columns (None when there are no FNDDS dishes); cfg: configs/m1.yaml (split_seed,
    val_arab_dishes); hide_label_dishes: dish node ids.
    """
    import torch
    from torch_geometric.data import Data

    graph_ids = [str(n) for n in graph.nodes.index]
    feat_ids = [str(n) for n in features["node_ids"]]
    if set(graph_ids) != set(feat_ids):
        missing = sorted(set(graph_ids) - set(feat_ids))[:5]
        raise ValueError(f"node_features do not match the graph (e.g. {missing}): re-run 05")
    keep_rows = [
        i for i, n in enumerate(feat_ids) if not (drop_fndds and n.startswith("dish:fndds:"))
    ]
    node_ids = [feat_ids[i] for i in keep_rows]
    index = {n: i for i, n in enumerate(node_ids)}
    rows = torch.tensor(keep_rows, dtype=torch.long)
    x = torch.cat([features["x"][rows], features["usda"][rows]], dim=1).float()

    edges = graph.edges
    edges = edges[edges["head"].isin(index) & edges["tail"].isin(index)]
    gnn = _gnn_edges(edges)
    shown = gnn[~gnn["edge_id"].isin(hide_edges)]
    heads = torch.tensor([index[h] for h in shown["head"]], dtype=torch.long)
    tails = torch.tensor([index[t] for t in shown["tail"]], dtype=torch.long)
    types = torch.tensor([REL.index(r) for r in shown["relation"]], dtype=torch.long)
    edge_index = torch.cat([torch.stack([heads, tails]), torch.stack([tails, heads])], dim=1)
    edge_type = torch.cat([types, types + 3])
    data = Data(x=x, edge_index=edge_index, edge_type=edge_type, num_nodes=len(node_ids))

    dish_ids = [n for n in node_ids if schema.node_type(n) == "dish"]
    dish = torch.tensor([index[n] for n in dish_ids], dtype=torch.long)
    row_of = {n: i for i, n in enumerate(dish_ids)}
    test_dishes = {schema.dish_id(s) for s in split["test"]}
    train_dishes = {schema.dish_id(s) for s in split["train"]}

    y = torch.full((len(dish_ids), len(NUTRIENTS)), -1, dtype=torch.long)
    labels = edges[(edges["relation"] == "has_level") & edges["head"].isin(row_of)
                   & (edges["status"] != "removed")]
    for head, tail, source in zip(labels["head"], labels["tail"], labels["source"], strict=True):
        if head in test_dishes or head in hide_label_dishes:
            continue
        origin = "fndds" if head.startswith("dish:fndds:") else "arab"
        if source not in LABEL_SOURCES[origin]:
            continue
        if origin == "arab" and head not in train_dishes:
            continue
        _, nutrient, level = tail.split(":")
        y[row_of[head], NUTRIENTS.index(nutrient)] = LEVELS.index(level)

    masks = {name: torch.zeros(len(dish_ids), dtype=torch.bool) for name in MASKS}
    if fndds_dishes is not None and not drop_fndds:
        for code, part in zip(fndds_dishes["food_code"], fndds_dishes["split"], strict=True):
            node = schema.dish_id(int(code), "fndds")
            if node in row_of:
                masks[f"fndds_{part}"][row_of[node]] = True
    val = arab_val_dishes(list(split["train"]), int(cfg["val_arab_dishes"]),
                          int(cfg["split_seed"]))
    for slug in split["train"]:
        node = schema.dish_id(slug)
        if node in row_of:
            masks["arab_val" if slug in val else "arab_train"][row_of[node]] = True

    contains = edges[(edges["relation"] == "contains") & (edges["status"] != "removed")]
    pairs = torch.tensor(
        [[index[h] for h in contains["head"]], [index[t] for t in contains["tail"]]],
        dtype=torch.long,
    ).reshape(2, -1)
    return M1Data(
        data=data, node_ids=node_ids, index=index, dish=dish, y=y, masks=masks,
        contains=pairs, contains_edge_ids=list(contains["edge_id"]),
    )


def dish_labels(graph, dishes, sources) -> dict[str, list[int]]:
    """dish node id -> [4] labels (-1 = none) from the dishes' has_level edges of ``sources``."""
    dishes = set(dishes)
    out = {d: [-1] * len(NUTRIENTS) for d in sorted(dishes)}
    e = graph.edges
    e = e[(e["relation"] == "has_level") & e["head"].isin(dishes)
          & e["source"].isin(list(sources)) & (e["status"] != "removed")]
    for head, tail in zip(e["head"], e["tail"], strict=True):
        _, nutrient, level = tail.split(":")
        out[head][NUTRIENTS.index(nutrient)] = LEVELS.index(level)
    return out


def arab_training_labels(graph, split: Mapping[str, list[str]]) -> dict[str, list[int]]:
    """dish node id -> [4] labels of the 71 training dishes from their ``aub`` / ``calc``
    has_level edges: the truth for the CV level results (arab_cv)."""
    return dish_labels(graph, [schema.dish_id(s) for s in split["train"]],
                       LABEL_SOURCES["arab"])


def arab_test_labels(graph, split: Mapping[str, list[str]], m1: M1Data):
    """(rows, labels) of the 30 Arab test dishes: rows index ``m1.dish`` / ``m1.y``; labels
    [n, 4] from their ``lu`` has_level edges (-1 = not measured). ONLY metrics code calls this.

    Takes ``m1`` too (the playbook's signature has only graph and split) so the rows line up
    with the model's dish outputs.
    """
    import torch

    dish_ids = [m1.node_ids[i] for i in m1.dish.tolist()]
    row_of = {n: i for i, n in enumerate(dish_ids)}
    tests = [schema.dish_id(s) for s in split["test"] if schema.dish_id(s) in row_of]
    labels = torch.full((len(tests), len(NUTRIENTS)), -1, dtype=torch.long)
    pos = {n: i for i, n in enumerate(tests)}
    e = graph.edges
    e = e[(e["relation"] == "has_level") & (e["source"] == TEST_LABEL_SOURCE)
          & e["head"].isin(pos) & (e["status"] != "removed")]
    for head, tail in zip(e["head"], e["tail"], strict=True):
        _, nutrient, level = tail.split(":")
        labels[pos[head], NUTRIENTS.index(nutrient)] = LEVELS.index(level)
    rows = torch.tensor([row_of[n] for n in tests], dtype=torch.long)
    return rows, labels
