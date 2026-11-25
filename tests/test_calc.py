"""Tests for the recipe calculator (foodkg.data.calc): training labels and a baseline use it."""

import pytest

from foodkg.data.calc import Line, expand, fat_check, per_100g

# invented NDB numbers and values (toy foods)
OIL, WATER, RICE, SUGAR, SALT = 1, 2, 3, 4, 5
FOODS = {
    OIL: {"fat": 100.0, "saturated_fat": 14.0, "sugars": 0.0, "sodium_mg": 0.0, "water": 0.0},
    WATER: {"fat": 0.0, "saturated_fat": 0.0, "sugars": 0.0, "sodium_mg": 0.0, "water": 100.0},
    RICE: {"fat": 1.0, "saturated_fat": 0.2, "sugars": None, "sodium_mg": 5.0, "water": 10.0},
    SUGAR: {"fat": 0.0, "saturated_fat": 0.0, "sugars": 100.0, "sodium_mg": 0.0, "water": 0.0},
    SALT: {"fat": 0.0, "saturated_fat": 0.0, "sugars": 0.0, "sodium_mg": 38758.0, "water": 0.2},
}


def test_line_must_name_one_thing():
    with pytest.raises(ValueError):
        Line(10)
    with pytest.raises(ValueError):
        Line(10, ndb=OIL, sub_recipe="61")
    with pytest.raises(ValueError):
        Line(0, ndb=OIL)


def test_sub_recipes_are_expanded_in_proportion():
    recipes = {
        "61": [Line(300, ndb=RICE), Line(100, ndb=OIL)],  # a "basic stuffing"
        "72": [Line(600, ndb=WATER), Line(200, sub_recipe="61")],  # uses 200 g of it
    }
    assert expand("72", recipes) == {WATER: 600, RICE: 150, OIL: 50}


def test_recipe_loops_and_unknown_recipes_fail():
    loop = {"a": [Line(1, sub_recipe="b")], "b": [Line(1, sub_recipe="a")]}
    with pytest.raises(ValueError):
        expand("a", loop)
    with pytest.raises(KeyError):
        expand("missing", loop)


def test_no_water_correction_uses_the_raw_weight():
    out = per_100g({OIL: 50, WATER: 50}, FOODS)
    assert out["fat"] == pytest.approx(50.0)
    assert out["cooked_g"] == out["raw_g"] == 100


def test_cooking_water_loss_concentrates_the_dish():
    # 100 g rice (10 g water) + 200 g water: raw 300 g, water 210 g, dry matter 90 g.
    # The book says the cooked dish is 60% water: 90 / 0.4 = 225 g cooked.
    out = per_100g({RICE: 100, WATER: 200}, FOODS, cooked_water=60.0, max_missing_share=0.5)
    assert out["cooked_g"] == pytest.approx(225.0)
    assert out["fat"] == pytest.approx(1.0 / 225 * 100)


def test_missing_values_above_five_percent_give_no_value():
    # rice has no sugars value: 10% of the weight -> no sugars; 2% -> treated as 0
    assert per_100g({RICE: 10, WATER: 90}, FOODS)["sugars"] is None
    out = per_100g({RICE: 2, SUGAR: 10, WATER: 88}, FOODS)
    assert out["sugars"] == pytest.approx(10.0)
    assert out["fat"] is not None  # other nutrients are unaffected


def test_salt_comes_from_sodium():
    out = per_100g({SALT: 1, WATER: 99}, FOODS)
    assert out["sodium_mg"] == pytest.approx(387.58)
    assert out["salt"] == pytest.approx(0.96895)


def test_bad_inputs_fail_loudly():
    with pytest.raises(KeyError):
        per_100g({999: 10}, FOODS)
    with pytest.raises(ValueError):
        per_100g({OIL: 10}, FOODS, cooked_water=100)
    with pytest.raises(ValueError):
        per_100g({WATER: 10}, FOODS, cooked_water=50)  # no dry matter at all


def test_fat_check_tolerance():
    assert fat_check(5.0, 6.5) is True  # within 2 g
    assert fat_check(30.0, 36.0) is True  # within 25%
    assert fat_check(10.0, 19.7) is False  # e.g. a wrong tahini link
    assert fat_check(None, 5.0) is None
