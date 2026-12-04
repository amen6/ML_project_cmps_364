"""The toy graph for Member 2's tests: load_graph("toy") once it is on main (PR #89), else a
pandas stand-in with the same two attributes (nodes indexed by node_id, edges)."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TOY_DIR = Path(__file__).parent / "fixtures" / "toy_graph"


@dataclass
class ToyGraph:
    nodes: pd.DataFrame
    edges: pd.DataFrame


def toy_graph():
    try:
        from foodkg.graph.io import load_graph
    except ImportError:
        nodes = pd.read_csv(TOY_DIR / "nodes.csv", dtype=str, keep_default_na=False)
        edges = pd.read_csv(TOY_DIR / "edges.csv", dtype=str, keep_default_na=False)
        edges["confidence"] = edges["confidence"].astype(float)
        return ToyGraph(nodes=nodes.set_index("node_id"), edges=edges)
    return load_graph("toy")
