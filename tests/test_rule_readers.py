"""foodkg.systems.rule_readers: the text rule reader, and v2's no-ranking option (toy graph)."""

import pandas as pd

from foodkg.graph.io import load_graph
from foodkg.systems import rule_readers as rr
from foodkg.systems import v2

RULES = [{"rule_id": "r1", "condition": "high_blood_pressure", "nutrient": "salt",
          "level": "medium", "relation": "limit_for"},
         {"rule_id": "r2", "condition": "high_blood_pressure", "nutrient": "salt",
          "level": "high", "relation": "avoid_for"}]
TABLE = {"passage_id": "p_tbl_hummus",
         "text": "Hummus has 9.6 g fat, 1.4 g saturated fat, 0.9 g sugars and 400 mg sodium "
                 "per 100 g."}
RECIPE = {"passage_id": "p_rec_hummus", "text": "Hummus: chickpeas, tahini, lemon, garlic."}
OTHER = {"passage_id": "p_tbl_kafta", "text": "Kafta has 20 g fat and 900 mg sodium per 100 g."}
HUMMUS = {"dish": "dish:arab:hummus", "nutrient": None, "condition": None, "allergen": None}


def test_table_levels_read_every_number_and_keep_saturated_apart():
    lv = rr.table_levels(TABLE["text"])
    assert lv == {"fat": "medium", "saturated_fat": "low", "sugars": "low", "salt": "medium"}
    assert rr.table_levels(OTHER["text"]) == {"fat": "high", "salt": "high"}  # no sugars


def test_text_reader_uses_only_the_linked_dish_passages():
    v, used = rr.text_verdict("level", {**HUMMUS, "nutrient": "fat"}, [OTHER, TABLE], RULES)
    assert (v, used) == ("medium", [2])
    v, _ = rr.text_verdict("suitability", {**HUMMUS, "condition": "cond:high_blood_pressure"},
                           [TABLE], RULES)
    assert v == "limit"
    v, _ = rr.text_verdict("allergen", {**HUMMUS, "allergen": "allergen:sesame"}, [RECIPE],
                           RULES)
    assert v == "contains"
    v, _ = rr.text_verdict("allergen", {**HUMMUS, "allergen": "allergen:milk"}, [RECIPE], RULES)
    assert v == "does not contain"


def test_text_reader_says_i_dont_know_without_the_passage():
    v, used = rr.text_verdict("two_constraint", {**HUMMUS, "condition": "cond:high_blood_pressure",
                                                 "allergen": "allergen:sesame"}, [OTHER], RULES)
    assert v == "I don't know | I don't know" and used == []


def test_twelve_allergen_groups_and_pine_nuts_are_not_tree_nuts():
    assert len(rr.TEXT_GROUP_WORDS) == 12
    assert not rr.has_group("Pine nuts, rice", "tree_nuts")
    assert rr.has_group("Celery, carrots", "celery") and rr.has_group("Shrimp", "crustaceans")


def test_graph_without_ranking_reads_every_candidate():
    g = load_graph("toy")
    aliases = pd.DataFrame([("dish:arab:tabbouleh", "tabbouleh", "en"),
                            ("allergen:gluten", "gluten", "en")],
                           columns=["node_id", "alias", "lang"])

    class Nothing:                     # a ranker that must not be called
        def rank(self, q, paths):
            raise AssertionError("no ranking expected")

    a = v2.answer({"question": "Does tabbouleh contain gluten?", "type": "allergen"}, g,
                  Nothing(), [], aliases, v2.Config(ranked=False), k=1)
    assert a["verdict"] == "contains" and len(a["facts"]) > 1


def test_without_ranking_only_the_cited_facts_are_saved():
    g = load_graph("toy")
    aliases = pd.DataFrame([("dish:arab:tabbouleh", "tabbouleh", "en"),
                            ("allergen:gluten", "gluten", "en")],
                           columns=["node_id", "alias", "lang"])
    line = v2.run_lines([{"qid": "x", "question": "Does tabbouleh contain gluten?",
                          "type": "allergen"}], g, None, [], aliases, v2.Config(ranked=False),
                        system="s", seed=0)[0]
    assert line["verdict"] == "contains"
    assert line["cited"] == list(range(1, len(line["facts"]) + 1)) and line["facts"]
