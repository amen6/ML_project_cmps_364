"""foodkg.graph.build on small frames (playbook J19 tests; no real data)."""

import pandas as pd
import pytest

from foodkg import schema
from foodkg.graph import build

SPLITS = {"train": ["tabbouleh"], "test": ["hummus"]}


def dishes():
    df = pd.DataFrame({"dish_slug": ["tabbouleh", "hummus"], "name_en": ["Tabbouleh", "Hummus"],
                       "name_ar": ["تبولة", "حمص"], "book_no": ["7", "3"],
                       "label_source": ["aub_calc", "lu"],
                       "ingredients_source": ["aub_book", "lu_table1"]})
    df["dish_id"] = [schema.dish_id(s) for s in df["dish_slug"]]
    return df


def nutrients():
    return pd.DataFrame({
        "dish_slug": ["hummus", "tabbouleh", "hummus"], "source": ["lu", "aub", "aub"],
        "source_ref": ["LU Tab.3", "AUB p.74", "AUB p.75"],
        "use": ["label", "label", "calculator_only"],
        "fat_g_100g": [9.6, 2.0, 40.0], "saturated_fat_g_100g": [1.2, float("nan"), 30.0],
        "sugars_g_100g": [0.3, float("nan"), 30.0], "sodium_mg_100g": [480.0, float("nan"), 5000.0],
        "water_g_100g": [float("nan"), 80.0, 60.0]})


def extracted():
    def ing(line, mention, sub=None):
        return {"mention": mention, "line_no": line, "grams": None, "optional": False,
                "sub_recipe_book_no": sub, "evidence": f"line {line}: {mention}"}
    return [
        {"recipe_id": "book:7", "dish_slug": "tabbouleh",
         "ingredients": [ing(1, "bulgur"), ing(2, "Basic stuffing", "61")]},
        {"recipe_id": "book:61", "dish_slug": "",
         "ingredients": [ing(1, "parsley"), ing(2, "olive oil")]},
        {"recipe_id": "book:3", "dish_slug": "hummus", "ingredients": [ing(1, "butter")]},
        {"recipe_id": "lu:hummus", "dish_slug": "hummus",
         "ingredients": [ing(1, "chickpeas"), ing(1, "tahini"), ing(1, "mystery")]},
    ]


def links():
    rows = [("book:7", 1, "bulgur", "900001", "0.9"), ("book:61", 1, "parsley", "900002", "1"),
            ("book:61", 2, "olive oil", "900003", "0.8"), ("book:3", 1, "butter", "900009", "1"),
            ("lu:hummus", 1, "chickpeas", "900004", "0.95")]
    return pd.DataFrame([{"recipe_id": r, "recipe_source": "", "dish_slug": "", "line_no": str(n),
                          "mention": m, "candidates": "[]", "ndb": ndb, "usda_description": "",
                          "link_score": s, "method": "exact"} for r, n, m, ndb, s in rows])


def usda_foods():
    return pd.DataFrame({"ndb": [900001, 900002, 900003, 900004, 11111],
                         "description": ["Bulgur", "Parsley", "Oil, olive", "Chickpeas", "Flour"],
                         "fat": [1.0, 0.8, 100.0, 6.0, 1.0],
                         "saturated_fat": [0.2, 0.1, 14.0, 0.6, float("nan")],
                         "sugars": [0.4, 0.9, 0.0, 10.7, 0.3],
                         "sodium_mg": [5.0, 56.0, 2.0, 24.0, 2.0]})


def allergen_map(ndbs=("900001", "900002", "900003", "900004")):
    allergen = {"900001": "gluten"}
    return pd.DataFrame({"ndb": list(ndbs), "usda_description": [""] * len(ndbs),
                         "allergen": [allergen.get(n, "none") for n in ndbs], "notes": ""})


def full_inputs(**kw):
    args = dict(dishes=dishes(), nutrients=nutrients(), splits=SPLITS, usda_foods=usda_foods(),
                fndds_dishes=pd.DataFrame({
                    "food_code": [58100100], "description": ["Burrito"],
                    "ingredient_ndbs": [[11111, 900004]], "fat_level": ["medium"],
                    "saturated_fat_level": ["low"], "sugars_level": [None],
                    "salt_level": ["high"]}),
                extracted=extracted(), usda_links=links(),
                calc_values=pd.DataFrame({"dish_slug": ["tabbouleh", "hummus"],
                                          "book_no": ["7", "3"],
                                          "use": ["label", "calculator_only"],
                                          "saturated_fat": ["0.3", "30"], "sugars": ["1.0", "30"],
                                          "salt": ["0.4", "9"]}),
                allergen_map=allergen_map(),
                rules=pd.DataFrame({"rule_id": ["r01"], "condition": ["diabetes"],
                                    "nutrient": ["sugars"], "level": ["high"],
                                    "relation": ["limit_for"]}))
    args.update(kw)
    return build.Inputs(**args)


def quiet(_):
    return None


def test_every_row_is_valid_and_every_end_is_a_node():
    nodes, edges, stats, skipped = build.build(full_inputs(), log=quiet)
    assert skipped == []
    assert all(schema.validate_edge(r) == [] for r in edges.to_dict("records"))
    assert set(edges["head"]) | set(edges["tail"]) <= set(nodes["node_id"])
    assert stats["nodes"]["level"] == 12 and stats["nodes"]["allergen"] == 14
    assert stats["nodes"]["cond"] == 5 and stats["unlinked_mentions"] == 2  # tahini, mystery


def test_no_calculator_only_value_becomes_an_edge():
    _, edges, _, _ = build.build(full_inputs(), log=quiet)
    hummus = edges[(edges["head"] == "dish:arab:hummus") & (edges["relation"] == "has_level")]
    # LU values only: fat 9.6 -> medium (the calculator_only book row says 40 g -> high)
    assert set(hummus["source"]) == {"lu"}
    assert "level:fat:medium" in set(hummus["tail"]) and "level:fat:high" not in set(hummus["tail"])
    assert set(hummus["split"]) == {"test"}
    tab = edges[(edges["head"] == "dish:arab:tabbouleh") & (edges["relation"] == "has_level")]
    assert dict(zip(tab["tail"], tab["source"], strict=True)) == {
        "level:fat:low": "aub", "level:saturated_fat:low": "calc", "level:sugars:low": "calc",
        "level:salt:medium": "calc"}


def test_test_dish_contains_only_its_lu_list():
    _, edges, _, _ = build.build(full_inputs(), log=quiet)
    c = edges[(edges["head"] == "dish:arab:hummus") & (edges["relation"] == "contains")]
    assert list(c["tail"]) == ["ing:900004"]  # never the book recipe's butter (900009)
    assert c.iloc[0]["source_ref"] == "lu:hummus line 1"
    assert (c.iloc[0]["source"], c.iloc[0]["status"]) == ("llm", "extracted")


def test_sub_recipe_line_is_expanded():
    _, edges, _, _ = build.build(full_inputs(), log=quiet)
    c = edges[(edges["head"] == "dish:arab:tabbouleh") & (edges["relation"] == "contains")]
    assert set(c["tail"]) == {"ing:900001", "ing:900002", "ing:900003"}
    refs = dict(zip(c["tail"], c["source_ref"], strict=True))
    assert refs["ing:900002"] == "book:61 line 1 via book:7 line 2"
    assert dict(zip(c["tail"], c["confidence"], strict=True))["ing:900003"] == 0.8


def test_partial_graph_with_fndds_only():
    inp = full_inputs(extracted=None, usda_links=None, calc_values=None,
                      allergen_map=allergen_map(()), rules=None)
    nodes, edges, stats, skipped = build.build(inp, log=quiet)
    assert len(skipped) == 4
    assert set(edges.loc[edges["relation"] == "contains", "source"]) == {"fndds"}
    assert set(stats["arab_dishes_without_contains"]) == {"tabbouleh", "hummus"}
    assert "dish:fndds:58100100" in set(nodes["node_id"])
    fn = edges[edges["head"] == "dish:fndds:58100100"]
    assert set(fn["split"]) == {""} and "level:salt:high" in set(fn["tail"])
    assert not (fn["tail"].str.startswith("level:sugars")).any()  # missing level -> no edge


def test_missing_allergen_row_stops_the_build():
    with pytest.raises(ValueError, match="allergen_map"):
        build.build(full_inputs(allergen_map=allergen_map(("900001",))), log=quiet)


def test_in_group_and_rules():
    _, edges, _, _ = build.build(full_inputs(), log=quiet)
    g = edges[edges["relation"] == "in_group"]
    assert list(zip(g["head"], g["tail"], strict=True)) == [("ing:900001", "allergen:gluten")]
    r = edges[edges["relation"] == "limit_for"]
    assert list(r["source_ref"]) == ["rules.csv r01"]
