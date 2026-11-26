"""Toy-graph stand-in for Member 3's tests (test_paths.py, test_rankers.py).

Until foodkg.graph.io.load_graph lands (Member 1), ``toy_graph()`` reads the toy CSVs with
pandas and offers the part of the Graph interface paths.py uses (edges, name). Swap it for
``load_graph("toy")`` when io.py is merged.
"""

from pathlib import Path

import pandas as pd

TOY = Path(__file__).parent / "fixtures" / "toy_graph"


class ToyGraph:
    """Stand-in for foodkg.graph.io.Graph (nodes, edges, name)."""

    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
        self.nodes = nodes.set_index("node_id")
        self.edges = edges

    def name(self, node: str, lang: str = "en") -> str:
        row = self.nodes.loc[node]
        return row["name_ar"] if lang == "ar" and row["name_ar"] else row["name"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TOY / name, dtype=str, keep_default_na=False)


def toy_graph() -> ToyGraph:
    return ToyGraph(read("nodes.csv"), read("edges.csv"))
