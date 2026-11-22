from foodkg import levels, schema, verdict


def test_edge_id_is_deterministic():
    a = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:20012", "llm")
    b = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:20012", "llm")
    assert a == b and a.startswith("e_")


def test_edge_id_changes_with_source():
    a = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:20012", "llm")
    b = schema.edge_id("dish:arab:tabbouleh", "contains", "ing:20012", "manual")
    assert a != b


def test_level_boundaries():
    assert levels.level_of("sugars", 5.0) == "low"
    assert levels.level_of("sugars", 5.1) == "medium"
    assert levels.level_of("sugars", 22.5) == "medium"
    assert levels.level_of("sugars", 22.6) == "high"
    assert levels.sodium_to_salt(0.4) == 1.0


def test_worst_rule_wins():
    rules = [
        {"nutrient": "sugars", "level": "high", "relation": "avoid_for"},
        {"nutrient": "fat", "level": "high", "relation": "limit_for"},
    ]
    assert verdict.condition_verdict({"sugars": "high", "fat": "high"}, rules) == "avoid"
    assert verdict.condition_verdict({"sugars": "low", "fat": "high"}, rules) == "limit"
    assert verdict.condition_verdict({"sugars": "low", "fat": "low"}, rules) == "fine"


def test_allergen_verdict():
    assert verdict.allergen_verdict(False, False, False) == "I don't know"
    assert verdict.allergen_verdict(True, True, True) == "contains"
    assert verdict.allergen_verdict(True, False, True) == "may contain"
    assert verdict.allergen_verdict(True, False, False) == "does not contain"
