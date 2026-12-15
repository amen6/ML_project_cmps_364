"""foodkg.systems.v2 and foodkg.eval.valset on the toy graph (no model, no data)."""

import pandas as pd
import pytest

from foodkg.eval import valset
from foodkg.graph.io import load_graph
from foodkg.systems import v2

ALIASES = pd.DataFrame(
    [("dish:arab:tabbouleh", "tabbouleh", "en"), ("dish:arab:hummus", "hummus", "en"),
     ("dish:arab:hummus", "حمص", "ar"), ("allergen:sesame", "sesame", "en"),
     ("allergen:gluten", "gluten", "en"), ("cond:diabetes", "diabetes", "en")],
    columns=["node_id", "alias", "lang"])
RULES = [{"rule_id": "r1", "condition": "diabetes", "nutrient": "sugars", "level": "high",
          "relation": "avoid_for"}]


class LevelsFirst:
    """Puts level facts first, so with k = 1 an allergen part sees no ingredient."""
    def rank(self, question, paths):
        return sorted(((p, float(" has " in p["text"])) for p in paths), key=lambda x: -x[1])


class IngredientsFirst:
    def rank(self, question, paths):
        return sorted(((p, float(" contains " in p["text"])) for p in paths),
                      key=lambda x: -x[1])


@pytest.fixture
def graph():
    return load_graph("toy")


def ask(graph, text, qtype, cfg, ranker=None, k=1):
    ranker = ranker or LevelsFirst()
    return v2.answer({"question": text, "type": qtype}, graph, ranker, RULES, ALIASES, cfg, k)


def test_complete_facts_let_an_allergen_part_see_every_ingredient(graph):
    off, on = v2.Config(), v2.Config(complete_facts=True)
    assert ask(graph, "Does tabbouleh contain gluten?", "allergen", off)["verdict"] == \
        "I don't know"
    a = ask(graph, "Does tabbouleh contain gluten?", "allergen", on)
    assert a["verdict"] == "contains" and a["cited"] and "gluten" in a["reason"]
    assert ask(graph, "Does hummus contain gluten?", "allergen", on)["verdict"] == \
        "does not contain"


def test_complete_facts_let_a_condition_part_see_every_level(graph):
    q = "Is tabbouleh ok for diabetes?"
    assert ask(graph, q, "suitability", v2.Config(), IngredientsFirst())["verdict"] == \
        "I don't know"
    assert ask(graph, q, "suitability", v2.Config(complete_facts=True),
               IngredientsFirst())["verdict"] == "fine"


def test_nothing_linked_gives_i_dont_know_in_both_parts(graph):
    a = ask(graph, "Is zzzz ok for diabetes with a gluten allergy?", "two_constraint",
            v2.Config(complete_facts=True))
    assert a["verdict"] == "I don't know | I don't know" and a["facts"] == []


def test_run_lines_have_the_run_file_shape(graph):
    lines = v2.run_lines([{"qid": "x1", "question": "Does hummus contain sesame?",
                           "type": "allergen"}], graph, IngredientsFirst(), RULES, ALIASES,
                         v2.Config(), system="ours_v2", seed=0)
    line = lines[0]
    assert line["verdict"] == "contains" and line["parse_ok"]
    assert {"qid", "system", "seed", "verdict", "reason", "cited", "facts",
            "raw_output"} <= set(line)
    assert all(1 <= n <= len(line["facts"]) for n in line["cited"])


def test_arabic_variants_add_the_forms_with_and_without_the_article():
    a = pd.DataFrame([("dish:arab:x", "يخنة بامية", "ar"), ("dish:arab:x", "okra", "en")],
                     columns=["node_id", "alias", "lang"])
    out = set(v2.arabic_variants(a)["alias"])
    assert {"يخنة بامية", "يخنة البامية", "اليخنة البامية", "okra"} <= out


def test_validation_allergens_come_from_the_recipe_text_with_sub_recipes():
    recipes = pd.DataFrame([("1", "Flour", "2"), ("1", "Pine nuts", ""), ("2", "Butter", "")],
                           columns=["book_no", "ingredient_text", "sub_recipe_book_no"])
    text = valset.recipe_text(recipes, "1")
    assert valset.contains_group(text, "gluten") and valset.contains_group(text, "milk")
    assert not valset.contains_group(text, "tree_nuts")          # pine nuts are not (D11)


def test_a_fine_verdict_cites_the_levels_the_rules_look_at(graph):
    a = v2.answer({"question": "Is tabbouleh ok for diabetes?", "type": "suitability"}, graph,
                  IngredientsFirst(), RULES, ALIASES, v2.Config(complete_facts=True), 1)
    assert a["verdict"] == "fine"                     # the only diabetes rule: sugars high
    cited = [a["facts"][n - 1]["text"] for n in a["cited"]]
    assert cited and all("sugars" in t for t in cited)


def test_does_not_contain_cites_the_whole_ingredient_list(graph):
    a = ask(graph, "Does hummus contain gluten?", "allergen", v2.Config(complete_facts=True))
    assert a["verdict"] == "does not contain"
    texts = " ".join(a["facts"][n - 1]["text"] for n in a["cited"])
    assert "chickpeas" in texts and "tahini" in texts
