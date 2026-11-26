"""Guards on the hand-made data in data/manual/ (docs/DATA_CONTRACTS.md §1).

These files fix the scope, the split and the labels. A typo here silently changes results,
so every rule that keeps them consistent with each other is checked on every pull request.
"""

import csv
import json

import pytest

from foodkg import levels, schema
from foodkg.config import path

N_TEST_DISHES = 30  # the LU-measured dishes; fixed by the data plan (docs/DECISIONS.md, D2)


def read(name):
    with open(path(name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def dishes():
    return {r["dish_slug"]: r for r in read("arab_dishes")}


@pytest.fixture(scope="module")
def split():
    return json.loads(path("split").read_text(encoding="utf-8"))


def test_dish_list(dishes):
    rows = read("arab_dishes")
    assert len(rows) == len(dishes), "duplicated dish_slug in arab_dishes.csv"
    for slug, r in dishes.items():
        schema.dish_id(slug)  # raises on a bad slug
        assert r["label_source"] in ("lu", "aub_calc"), slug
        expected = "lu_table1" if r["label_source"] == "lu" else "aub_book"
        assert r["ingredients_source"] == expected, slug
        if r["label_source"] == "aub_calc":
            assert r["book_no"], f"training dish {slug} needs its book number"


def test_split_matches_the_dish_list(dishes, split):
    train, test = set(split["train"]), set(split["test"])
    assert not train & test, f"in both lists: {sorted(train & test)}"
    assert train | test == set(dishes), "split.json and arab_dishes.csv list different dishes"
    assert len(test) == N_TEST_DISHES
    assert test == {s for s, r in dishes.items() if r["label_source"] == "lu"}
    assert len(split["train"]) == len(train) and len(split["test"]) == len(test)


def test_book_decisions(dishes, split):
    rows = read("book_dishes")
    assert [int(r["book_no"]) for r in rows] == list(range(1, 105))
    allowed = {"train", "test_recipe", "excluded_scope", "excluded_duplicate"}
    train_slugs = []
    for r in rows:
        assert r["decision"] in allowed, r
        if r["decision"] in ("train", "test_recipe"):
            assert r["dish_slug"] in dishes, r
            assert dishes[r["dish_slug"]]["book_no"] == r["book_no"], r
        else:
            assert not r["dish_slug"], f"excluded book dish {r['book_no']} must have no slug"
        if r["decision"] == "train":
            train_slugs.append(r["dish_slug"])
        if r["decision"] == "test_recipe":
            assert r["dish_slug"] in split["test"], r
    assert sorted(train_slugs) == sorted(split["train"]), "train dishes = book rows 'train'"


def test_nutrient_rows(dishes, split):
    rows = read("arab_dish_nutrients")
    by_key = {}
    for r in rows:
        key = (r["dish_slug"], r["source"])
        assert key not in by_key, f"duplicated row {key}"
        by_key[key] = r
        assert r["dish_slug"] in dishes, r["dish_slug"]
        assert r["source"] in ("lu", "aub"), r
        for col in ("fat_g_100g", "saturated_fat_g_100g", "sugars_g_100g", "water_g_100g"):
            if r[col] != "":
                assert 0 <= float(r[col]) <= 100, (key, col)
        if r["sodium_mg_100g"] != "":
            assert 0 <= float(r["sodium_mg_100g"]) <= 40000, key
    for slug in split["test"]:
        lu = by_key.get((slug, "lu"))
        assert lu and lu["use"] == "label", f"test dish {slug} needs its LU row"
        for col in ("fat_g_100g", "saturated_fat_g_100g", "sugars_g_100g", "sodium_mg_100g"):
            assert lu[col] != "", f"{slug}: LU value {col} missing"
        aub = by_key.get((slug, "aub"))
        if dishes[slug]["book_no"]:
            # LEAKAGE guard: the book row of a test dish feeds only the calculator baseline
            assert aub and aub["use"] == "calculator_only", slug
        else:
            assert aub is None, slug
    for slug in split["train"]:
        aub = by_key.get((slug, "aub"))
        assert aub and aub["use"] == "label", f"training dish {slug} needs its book row"
        assert aub["fat_g_100g"] != "" and aub["water_g_100g"] != "", slug
        assert (slug, "lu") not in by_key, f"training dish {slug} has LU values (test dish?)"


def test_test_labels_use_the_sodium_column():
    rows = {r["dish_slug"]: r for r in read("arab_dish_nutrients") if r["source"] == "lu"}
    salt = levels.sodium_mg_to_salt_g(float(rows["falafel"]["sodium_mg_100g"]))
    assert levels.level_of("salt", salt) == "high"


def test_aliases(dishes):
    rows = read("aliases")
    owner = {}
    count = {}
    for r in rows:
        node, alias, lang = r["node_id"], r["alias"], r["lang"]
        assert lang in ("en", "ar", "translit"), r
        kind = schema.node_type(node)
        if kind == "dish":
            assert node.startswith("dish:arab:") and node.split(":", 2)[2] in dishes, node
        elif kind == "cond":
            assert node.split(":", 1)[1] in schema.CONDITIONS, node
        elif kind == "allergen":
            assert node.split(":", 1)[1] in schema.ALLERGENS, node
        key = alias.strip().casefold()
        assert key, r
        assert owner.setdefault(key, node) == node, f"alias {alias!r} points to two nodes"
        count[node] = count.get(node, 0) + 1
    for slug in dishes:
        assert count.get(f"dish:arab:{slug}", 0) >= 3, f"{slug} needs at least 3 aliases"


@pytest.mark.parametrize(
    "name, header",
    [
        ("allergen_map", ["ndb", "usda_description", "allergen", "notes"]),
        (
            "rules",
            ["rule_id", "condition", "nutrient", "level", "relation", "guideline", "quote", "url"],
        ),
        (
            "calc_link_overrides",
            ["dish_slug", "book_no", "line_no", "ingredient_text", "ndb", "reason", "checked_by"],
        ),
    ],
)
def test_templates_keep_their_columns(name, header):
    with open(path(name), encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == header


def test_filled_allergen_and_rule_rows_use_known_ids():
    for r in read("allergen_map"):
        schema.ing_id(r["ndb"])
        assert r["allergen"] == "none" or r["allergen"] in schema.ALLERGENS, r
    for r in read("rules"):
        assert r["condition"] in schema.CONDITIONS, r
        assert r["nutrient"] in levels.NUTRIENTS and r["level"] in levels.LEVELS, r
        assert r["relation"] in ("limit_for", "avoid_for"), r
        assert r["quote"].strip() and r["url"].startswith("http"), r


def test_arabic_names_come_from_the_book(dishes):
    """D21: every book row has its glossary name; training dishes use it as their name_ar."""
    for r in read("book_dishes"):
        assert r["name_ar"].strip(), f"book no. {r['book_no']} has no Arabic name"
        if r["decision"] == "train":
            assert dishes[r["dish_slug"]]["name_ar"] == r["name_ar"], r["dish_slug"]
