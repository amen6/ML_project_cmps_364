"""foodkg.extraction.usda_link with fake embeddings and a fake LLM: no GPU, no real data."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from foodkg import llm
from foodkg.extraction import usda_link

VOCAB = ["salt", "table", "lamb", "raw", "olive", "oil", "rice", "white", "cooked", "garlic"]


def fake_embed(texts):
    rows = []
    for t in texts:
        words = re.findall(r"[a-z]+", t.lower())
        v = np.array([float(w in words) for w in VOCAB]) + 1e-3
        rows.append(v / np.linalg.norm(v))
    return np.vstack(rows)


def foods():
    return pd.DataFrame({
        "ndb": [2047, 17224, 4053, 20044, 20045, 11215],
        "description": ["Salt, table", "Lamb, raw", "Oil, olive, salad or cooking",
                        "Rice, white, raw", "Rice, white, cooked", "Garlic, raw"],
    })


def records():
    return [{"recipe_id": "book:5", "recipe_source": "aub_book", "dish_slug": "x",
             "ingredients": [
                 {"mention": "salt, table", "line_no": 1, "evidence": "Salt",
                  "sub_recipe_book_no": None},
                 {"mention": "lamb", "line_no": 2, "evidence": "Lamb, cubed",
                  "sub_recipe_book_no": None},
                 {"mention": "Cooked rice (9)", "line_no": 3, "evidence": "Cooked rice (9)",
                  "sub_recipe_book_no": 9},
                 {"mention": "unobtainium", "line_no": 4, "evidence": "Unobtainium",
                  "sub_recipe_book_no": None}]}]


@pytest.fixture(autouse=True)
def no_real_llm():
    yield
    llm.set_fake(None)


def test_candidates_pool_fuzzy_and_embedding():
    linker = usda_link.Linker(foods(), embed=fake_embed)
    cands = linker.candidates("olive oil")
    assert cands[0][0] == 4053 and len(cands) == 6          # all 6 foods (up to 10 shown)
    assert all(0 <= s <= 1 for _, _, s in cands)
    assert [s for _, _, s in cands] == sorted((s for _, _, s in cands), reverse=True)


def test_exact_match_skips_the_llm():
    linker = usda_link.Linker(foods(), embed=fake_embed)
    llm.set_fake(lambda p: pytest.fail("the LLM must not be asked"))
    assert linker.choose("Salt, TABLE", "x: Salt", linker.candidates("salt")) == (2047, 1.0,
                                                                              "exact")


def test_run_links_with_the_llm_choice_and_skips_sub_recipes():
    linker = usda_link.Linker(foods(), embed=fake_embed)

    def model(p):
        if "Ingredient: lamb" in p:
            n = re.search(r"^(\d)\. Lamb, raw$", p, re.M).group(1)
            return json.dumps({"choice": int(n)})
        return json.dumps({"choice": 0})

    llm.set_fake(model)
    links = usda_link.run(records(), linker)
    assert list(links.columns) == list(usda_link.LINK_COLUMNS)
    assert list(links["line_no"]) == [1, 2, 4]          # the sub-recipe line is not linked
    salt, lamb, none = links.to_dict("records")
    assert (salt["ndb"], salt["method"], salt["link_score"]) == (2047, "exact", 1.0)
    assert lamb["ndb"] == 17224 and lamb["method"] == "fuzzy+embedding+llm"
    assert lamb["usda_description"] == "Lamb, raw" and 0 < lamb["link_score"] <= 1
    assert len(json.loads(lamb["candidates"])) == 6
    assert none["ndb"] == "" and none["usda_description"] == ""   # 0 = left unlinked


def test_spot_check_and_linked_foods():
    linker = usda_link.Linker(foods(), embed=fake_embed)
    llm.set_fake(lambda p: json.dumps({"choice": 1}))
    links = usda_link.run(records(), linker)
    table = usda_link.spot_check(links, records(), n=2, seed=0)
    assert len(table) == 2 and set(table["right_or_wrong"]) == {""}
    assert set(table["printed"]) <= {"Salt", "Lamb, cubed", "Unobtainium"}
    lf = usda_link.linked_foods(links)
    assert list(lf.columns) == ["ndb", "usda_description", "n_links"]
    assert lf["ndb"].is_unique and 2047 in set(lf["ndb"])


def test_excluded_groups_synonyms_and_spices():
    foods = pd.DataFrame({
        "ndb": [1, 2, 3, 4, 5, 6],
        "description": ["Babyfood, meat, lamb, strained", "Lamb, ground, raw", "Bulgur, dry",
                        "Peppers, sweet, red, raw", "Peppers, hot pickled, canned",
                        "Spices, pepper, black"],
        "food_category": ["Baby Foods", "Lamb, Veal, and Game Products",
                          "Cereal Grains and Pasta", "Vegetables and Vegetable Products",
                          "Vegetables and Vegetable Products", "Spices and Herbs"],
    })
    linker = usda_link.Linker(foods, embed=fake_embed)
    assert 1 not in linker.ndbs                            # baby food is never an ingredient
    assert linker.candidates("burghol")[0][1] == "Bulgur, dry"   # Arabic name searched too
    assert 6 in [n for n, _, _ in linker.candidates("pepper", k=2)]   # the spice keeps a place
    assert usda_link.norm("Potatoes, Raw") == "potato raw"
    assert usda_link.search_terms("flour")[-1].startswith("wheat flour")
