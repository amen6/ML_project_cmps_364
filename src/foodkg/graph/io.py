"""load_graph(): the one way every member reads the knowledge graph.

    from foodkg.graph.io import load_graph

    g = load_graph("toy")                     # tests/fixtures/toy_graph/ (no Drive needed)
    g = load_graph("v0")                      # path("nodes"), path("edges")  (graph v0, script 04)
    g = load_graph("repaired")                # path("nodes"), path("edges_repaired")  (script 07)
    g.out("dish:arab:tabbouleh", "contains")  # edges with head == the dish
    g.into("allergen:sesame")                 # edges with tail == the allergen
    g.name("dish:arab:tabbouleh", lang="ar")  # 'تبولة'
    nxg = g.to_networkx()                     # MultiDiGraph, one edge per row, keyed by edge_id

Both files are read as text (dtype=str, keep_default_na=False), so empty cells stay "" and ids
like "ing:0123" are never turned into numbers; only ``confidence`` becomes a float.
Rows with ``status == "removed"`` (M1 repair) are dropped unless ``drop_removed=False``.
Formats: docs/DATA_CONTRACTS.md §5. Owner: Member 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from foodkg import schema
from foodkg.config import REPO_ROOT, path

if TYPE_CHECKING:  # networkx is imported only inside to_networkx()
    import networkx as nx

TOY_DIR = REPO_ROOT / "tests" / "fixtures" / "toy_graph"
VERSIONS = ("v0", "repaired", "toy")


@dataclass
class Graph:
    """The knowledge graph as two data frames.

    nodes  index node_id; columns type, name, name_ar
    edges  columns schema.EDGE_COLUMNS (confidence as float); removed rows dropped by default
    """

    nodes: pd.DataFrame
    edges: pd.DataFrame

    def out(self, node: str, relation: str | None = None) -> pd.DataFrame:
        """Edges whose head is ``node`` (optionally only one relation)."""
        mask = self.edges["head"] == node
        if relation is not None:
            mask &= self.edges["relation"] == relation
        return self.edges[mask]

    def into(self, node: str, relation: str | None = None) -> pd.DataFrame:
        """Edges whose tail is ``node`` (optionally only one relation)."""
        mask = self.edges["tail"] == node
        if relation is not None:
            mask &= self.edges["relation"] == relation
        return self.edges[mask]

    def name(self, node: str, lang: str = "en") -> str:
        """The node's name; with lang="ar", its Arabic name when it has one."""
        if node not in self.nodes.index:
            raise KeyError(f"unknown node {node!r}")
        row = self.nodes.loc[node]
        if lang == "ar" and row["name_ar"]:
            return row["name_ar"]
        return row["name"]

    def to_networkx(self) -> nx.MultiDiGraph:
        """A networkx MultiDiGraph: node attributes type, name, name_ar; one edge per row,
        keyed by edge_id, carrying every edge column as an attribute."""
        import networkx as nx

        g = nx.MultiDiGraph()
        for node_id, row in self.nodes.iterrows():
            g.add_node(node_id, **row.to_dict())
        for row in self.edges.to_dict("records"):
            g.add_edge(row["head"], row["tail"], key=row["edge_id"], **row)
        return g


def _files(version: str) -> tuple[tuple[str, Path], tuple[str, Path]]:
    """((name, path) of the nodes file, (name, path) of the edges file) for a version."""
    if version == "toy":
        return ("toy nodes", TOY_DIR / "nodes.csv"), ("toy edges", TOY_DIR / "edges.csv")
    if version == "v0":
        return ("nodes", path("nodes")), ("edges", path("edges"))
    if version == "repaired":
        return ("nodes", path("nodes")), ("edges_repaired", path("edges_repaired"))
    raise ValueError(f"unknown graph version {version!r}; expected one of {VERSIONS}")


def _read(name: str, file: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    if not file.exists():
        raise FileNotFoundError(f"graph file {name!r} not found at {file}")
    df = pd.read_csv(file, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} ({file}) lacks the columns {missing}")
    return df[list(columns)]


def load_graph(version: str = "v0", drop_removed: bool = True) -> Graph:
    """Read a version of the graph: "v0" (script 04), "repaired" (script 07) or "toy".

    Raises FileNotFoundError naming the path name when a file is missing.
    """
    (nodes_name, nodes_file), (edges_name, edges_file) = _files(version)
    nodes = _read(nodes_name, nodes_file, schema.NODE_COLUMNS)
    if nodes["node_id"].duplicated().any():
        dup = nodes.loc[nodes["node_id"].duplicated(), "node_id"].tolist()[:5]
        raise ValueError(f"{nodes_name} has duplicated node ids, e.g. {dup}")
    nodes = nodes.set_index("node_id")
    edges = _read(edges_name, edges_file, schema.EDGE_COLUMNS)
    edges["confidence"] = pd.to_numeric(edges["confidence"], errors="raise").astype(float)
    if drop_removed:
        edges = edges[edges["status"] != "removed"]
    return Graph(nodes=nodes, edges=edges.reset_index(drop=True))
