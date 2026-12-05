"""The toy graph for Member 2's tests, through the shared loader (foodkg.graph.io)."""

from foodkg.graph.io import load_graph


def toy_graph():
    return load_graph("toy")
