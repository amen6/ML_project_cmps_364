"""foodkg.graph.io.load_graph on the toy graph (no Drive needed)."""

import shutil

import pytest

from foodkg import schema
from foodkg.graph import io
from foodkg.graph.io import load_graph


def test_load_toy_graph():
    g = load_graph("toy")
    assert g.nodes.index.name == "node_id"
    assert list(g.nodes.columns) == ["type", "name", "name_ar"]
    assert list(g.edges.columns) == list(schema.EDGE_COLUMNS)
    assert g.edges["confidence"].dtype == float
    assert len(g.nodes) == 17 and len(g.edges) == 14
    assert (g.edges["split"] == "").sum() == 4  # empty cells stay "", not NaN


def test_out_and_into():
    g = load_graph("toy")
    contains = g.out("dish:arab:tabbouleh", "contains")
    assert set(contains["tail"]) == {"ing:900001", "ing:900002", "ing:900003", "ing:900006"}
    assert len(g.out("dish:arab:tabbouleh")) == 6  # 4 contains + 2 has_level
    assert list(g.into("allergen:sesame")["head"]) == ["ing:900005"]
    assert g.into("allergen:sesame", "contains").empty


def test_name():
    g = load_graph("toy")
    assert g.name("dish:arab:tabbouleh") == "tabbouleh"
    assert g.name("dish:arab:tabbouleh", lang="ar") == "تبولة"
    assert g.name("ing:900001", lang="ar") == "bulgur"  # no Arabic name -> English
    with pytest.raises(KeyError):
        g.name("dish:arab:nope")


def test_to_networkx_keeps_every_edge():
    g = load_graph("toy")
    nxg = g.to_networkx()
    assert nxg.number_of_edges() == len(g.edges)
    assert nxg.number_of_nodes() == len(g.nodes)
    data = nxg.get_edge_data("dish:arab:hummus", "ing:900005")["e_3a4470798900"]
    assert data["relation"] == "contains" and data["source"] == "llm"


def test_removed_rows_are_dropped(tmp_path, monkeypatch):
    shutil.copy(io.TOY_DIR / "nodes.csv", tmp_path / "nodes.csv")
    lines = (io.TOY_DIR / "edges.csv").read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace(",extracted,", ",removed,")  # first edge removed by M1 repair
    (tmp_path / "edges.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(io, "TOY_DIR", tmp_path)
    assert len(load_graph("toy").edges) == 13
    kept = load_graph("toy", drop_removed=False).edges
    assert len(kept) == 14 and (kept["status"] == "removed").sum() == 1


def test_missing_file_names_the_path(tmp_path, monkeypatch):
    monkeypatch.setenv("FOODKG_DATA_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="'nodes'"):
        load_graph("v0")


def test_unknown_version():
    with pytest.raises(ValueError):
        load_graph("v9")
