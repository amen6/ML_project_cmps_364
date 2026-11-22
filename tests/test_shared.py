"""Tests for the shared modules every member imports: schema, levels, verdict.

If one of these fails, something that four people depend on changed. Fix it before merging.
"""

import csv
import hashlib
from pathlib import Path

import pytest

from foodkg import levels, schema, verdict

TOY = Path(__file__).parent / "fixtures" / "toy_graph"


# ---------------------------------------------------------------- schema


def test_edge_id_is_deterministic():
    a = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:170012", "llm")
    b = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:170012", "llm")
    assert a == b and a.startswith("e_") and len(a) == 14


def test_edge_id_changes_with_source():
    a = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:170012", "llm")
    b = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:170012", "manual")
    assert a != b


def test_edge_id_is_frozen():
    # gold_edge_ids in the test set depend on this exact value; never change edge_id().
    expected = "e_" + hashlib.sha1(b"dish:arab:x|contains|ing:1|llm").hexdigest()[:12]
    assert schema.edge_id("dish:arab:x", "contains", "ing:1", "llm") == expected


def test_ids_reject_unknown_names():
    assert schema.cond_id("diabetes") == "cond:diabetes"
    assert schema.allergen_id("sesame") == "allergen:sesame"
    assert schema.level_id("saturated_fat", "high") == "level:saturated_fat:high"
    with pytest.raises(ValueError):
        schema.cond_id("hypertension")  # we use high_blood_pressure
    with pytest.raises(ValueError):
        schema.allergen_id("nuts")  # we use tree_nuts or peanuts
    with pytest.raises(ValueError):
        schema.level_id("salt", "red")  # levels are low/medium/high
    with pytest.raises(ValueError):
        schema.dish_id("Tabbouleh Salad")  # slugs are lowercase with _


def test_vocabulary_sizes_match_the_plan():
    assert len(schema.CONDITIONS) == 5
    assert len(schema.ALLERGENS) == 14
    assert len(schema.NODE_TYPES) == 5
    assert len(schema.RELATIONS) == 6


def test_dish_levels_never_enter_the_gnn_graph():
    assert schema.in_gnn_graph("dish:arab:tabbouleh", "contains")
    assert schema.in_gnn_graph("ing:170012", "has_level")
    assert schema.in_gnn_graph("ing:170012", "in_group")
    assert not schema.in_gnn_graph("dish:arab:tabbouleh", "has_level")  # label, not an edge
    assert not schema.in_gnn_graph("dish:r1m:abc", "has_level")
    assert not schema.in_gnn_graph("dish:arab:tabbouleh", "may_contain")
    assert not schema.in_gnn_graph("level:sugars:high", "limit_for")


def test_toy_graph_edges_are_valid():
    with open(TOY / "edges.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        assert schema.validate_edge(row) == [], row


def test_validate_edge_catches_mistakes():
    good = {
        "edge_id": schema.edge_id("dish:arab:x", "contains", "ing:1", "llm"),
        "head": "dish:arab:x", "relation": "contains", "tail": "ing:1", "source": "llm",
        "source_ref": "p. 12", "confidence": "0.9", "status": "extracted",
        "evidence": "1 cup bulgur", "split": "train",
    }
    assert schema.validate_edge(good) == []
    assert schema.validate_edge({**good, "edge_id": "e_000000000000"})
    assert schema.validate_edge({**good, "tail": "allergen:sesame"})
    assert schema.validate_edge({**good, "status": "ok"})
    assert schema.validate_edge({**good, "split": "val"})


# ---------------------------------------------------------------- levels


def test_level_boundaries():
    assert levels.level_of("sugars", 5.0) == "low"
    assert levels.level_of("sugars", 5.1) == "medium"
    assert levels.level_of("sugars", 22.5) == "medium"
    assert levels.level_of("sugars", 22.6) == "high"
    assert levels.level_of("salt", 0.3) == "low"
    assert levels.level_of("salt", 1.51) == "high"
    assert levels.sodium_to_salt(0.4) == 1.0


def test_missing_value_gives_no_level():
    assert levels.level_of("fat", None) is None
    assert levels.level_of("fat", float("nan")) is None


def test_unknown_nutrient_is_an_error():
    with pytest.raises(ValueError):
        levels.level_of("sodium", 1.0)  # convert sodium to salt first


# ---------------------------------------------------------------- verdict

RULES = [
    {"condition": "diabetes", "nutrient": "sugars", "level": "high", "relation": "avoid_for"},
    {"condition": "diabetes", "nutrient": "fat", "level": "high", "relation": "limit_for"},
    {"condition": "heart_disease", "nutrient": "salt", "level": "high", "relation": "avoid_for"},
]


def test_worst_rule_wins():
    d = "diabetes"
    assert verdict.condition_verdict({"sugars": "high", "fat": "high"}, RULES, d) == "avoid"
    assert verdict.condition_verdict({"sugars": "low", "fat": "high"}, RULES, d) == "limit"
    assert verdict.condition_verdict({"sugars": "low", "fat": "low"}, RULES, d) == "fine"


def test_missing_level_is_never_called_fine():
    d = "diabetes"
    # sugars unknown, and a sugars rule could give "avoid" -> we cannot say fine or limit
    assert verdict.condition_verdict({"fat": "low"}, RULES, d) == verdict.UNKNOWN
    assert verdict.condition_verdict({"fat": "high"}, RULES, d) == verdict.UNKNOWN
    # a known avoid is still avoid
    assert verdict.condition_verdict({"sugars": "high"}, RULES, d) == "avoid"
    # sugars known and fine, but unknown fat could still give "limit" -> not "fine"
    assert verdict.condition_verdict({"sugars": "low"}, RULES, d) == verdict.UNKNOWN


def test_other_conditions_rules_are_ignored():
    assert verdict.condition_verdict({"sugars": "low", "fat": "low"}, RULES, "diabetes") == "fine"


def test_allergen_verdict():
    assert verdict.allergen_verdict(False, False, False) == verdict.UNKNOWN
    assert verdict.allergen_verdict(True, True, True) == "contains"
    assert verdict.allergen_verdict(True, False, True) == "may contain"
    assert verdict.allergen_verdict(True, False, False) == "does not contain"


def test_two_constraint_needs_both_parts():
    ref = verdict.two_constraint_verdict("limit", "contains")
    assert ref == "limit | contains"
    assert verdict.verdicts_match("Limit | Contains", ref, "two_constraint")
    assert not verdict.verdicts_match("limit | does not contain", ref, "two_constraint")
    assert not verdict.verdicts_match("limit", ref, "two_constraint")


def test_normalize_llm_spellings():
    assert verdict.normalize("I do not know") == verdict.UNKNOWN
    assert verdict.normalize("I don’t know") == verdict.UNKNOWN
    assert verdict.normalize("  HIGH ") == "high"
    assert verdict.normalize("may_contain") == "may contain"
    assert verdict.verdicts_match("does not contain", "does not contain", "allergen")
    assert not verdict.verdicts_match("may contain", "contains", "allergen")
