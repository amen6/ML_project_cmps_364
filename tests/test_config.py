"""Tests for foodkg.config and for keeping configs/paths.yaml and the docs in step."""

import re
from pathlib import Path

import pytest

from foodkg import config

REPO = Path(__file__).resolve().parents[1]


def test_paths_resolve_without_placeholders(monkeypatch, tmp_path):
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp_path))
    edges = config.path("edges")
    assert edges == tmp_path / "graph" / "edges.csv"
    assert "${" not in str(edges) and "{" not in str(edges)
    assert config.path("rules") == REPO / "data" / "manual" / "rules.csv"


def test_fields_are_filled(monkeypatch, tmp_path):
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp_path))
    assert config.path("m1_model", seed=2) == tmp_path / "artifacts/m1/seed2/model.pt"
    assert config.path("run_file", system="ours", seed=0).name == "ours_seed0.jsonl"
    with pytest.raises(KeyError):
        config.path("m1_model")  # seed missing


def test_mkdir_creates_parent(monkeypatch, tmp_path):
    monkeypatch.setenv(config.DATA_ROOT_ENV, str(tmp_path))
    p = config.path("m2_fusion", seed=0, mkdir=True)
    assert p.parent.is_dir()


def test_unknown_name_lists_known_names():
    with pytest.raises(KeyError, match="Known names"):
        config.path("edgez")


def test_every_config_loads():
    for name in ("paths", "m1", "m2", "llm", "eval"):
        assert isinstance(config.load_config(name), dict)


def test_every_path_name_is_documented():
    """Each name in configs/paths.yaml must be described in docs/DATA_CONTRACTS.md."""
    doc = (REPO / "docs" / "DATA_CONTRACTS.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`([a-z0-9_]+)`", doc))
    names = set(config.load_config("paths")["paths"])
    missing = sorted(names - documented)
    assert not missing, f"add these path names to docs/DATA_CONTRACTS.md: {missing}"
