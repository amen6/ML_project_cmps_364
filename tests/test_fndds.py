"""foodkg.data.fndds on a five-food FNDDS fixture written in code (no Drive, no real data).

Foods: a normal dish that uses another FNDDS food "as ingredient" plus a single-nutrient code
and an unknown code; that other food (a normal dish too); a beverage; a single-ingredient food;
an Arab-dish match.
"""

import pandas as pd
import pytest

from foodkg.data import fndds

RICE, CASSEROLE, COLA, APPLE, HUMMUS = 20000001, 20000002, 20000003, 20000004, 20000005
CFG = {"split_seed": 42, "fndds_val_fraction": 0.1, "fndds_test_fraction": 0.1,
       "fndds_min_ingredients": 2}


def _write(raw, name, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(raw / f"{name}.csv", index=False)


@pytest.fixture
def raw(tmp_path):
    raw = tmp_path / "FoodData_Central_survey_food_csv_2024-10-31"
    raw.mkdir()
    foods = [  # fdc_id, food_code, description, wweia
        (1, RICE, "Rice, white, cooked, with butter", 4002),
        (2, CASSEROLE, "Chicken and rice casserole", 3004),
        (3, COLA, "Soft drink, cola", 7202),
        (4, APPLE, "Apple, raw", 6002),
        (5, HUMMUS, "Hummus, plain", 2802),
    ]
    _write(raw, "food", [(f, "survey_fndds_food", d, "", "2024-10-31") for f, _, d, _ in foods],
           ["fdc_id", "data_type", "description", "food_category_id", "publication_date"])
    _write(raw, "survey_fndds_food",
           [(f, c, w, "2021-01-01", "2023-12-31") for f, c, _, w in foods],
           ["fdc_id", "food_code", "wweia_category_number", "start_date", "end_date"])
    inputs = [  # fdc_id, sr_code, gram_weight
        (1, 20044, 90.0), (1, 1001, 10.0),
        (2, 5062, 50.0), (2, RICE, 40.0), (2, 999328, 0.1), (2, 99999, 9.9),
        (3, 14400, 99.0), (3, 19335, 1.0),
        (4, 9003, 100.0),
        (5, 16057, 70.0), (5, 12698, 30.0),
    ]
    _write(raw, "input_food",
           [(i, f, "", i, g, c, "", "GM", 0, "NONE", g, 0) for i, (f, c, g) in enumerate(inputs)],
           ["id", "fdc_id", "fdc_of_input_food", "seq_num", "amount", "sr_code",
            "sr_description", "unit", "portion_code", "portion_description", "gram_weight",
            "retention_code"])
    _write(raw, "nutrient",
           [(1004, "Total lipid (fat)", "G", 204.0, 800), (1258, "Fatty acids, total saturated",
            "G", 606.0, 9700), (2000, "Total Sugars", "G", 269.0, 1510),
            (1093, "Sodium, Na", "MG", 307.0, 5800), (1008, "Energy", "KCAL", 208.0, 300)],
           ["id", "name", "unit_name", "nutrient_nbr", "rank"])
    values = {  # fdc_id: (fat, sat fat, sugars, sodium mg); None = not reported
        1: (2.0, 1.0, 0.1, 100.0),
        2: (5.0, 2.0, None, 700.0),
        3: (0.0, 0.0, 10.0, 4.0),
        4: (0.2, 0.0, 10.4, 1.0),
        5: (17.0, 2.0, 0.3, 380.0),
    }
    ids = (1004, 1258, 2000, 1093)
    rows = [(len(ids) * f + k, f, n, v) for f, vals in values.items()
            for k, (n, v) in enumerate(zip(ids, vals, strict=True)) if v is not None]
    _write(raw, "food_nutrient", rows, ["id", "fdc_id", "nutrient_id", "amount"])
    _write(raw, "wweia_food_category", [(4002, "Rice"), (7202, "Soft drinks")],
           ["wweia_food_category", "wweia_food_category_description"])
    return tmp_path


USDA = pd.DataFrame({"ndb": [20044, 1001, 5062, 14400, 19335, 9003, 16057, 12698, 999328]})
ALIASES = pd.DataFrame(
    [("dish:arab:hummus_bi_tahini", "Hummus", "translit"),
     ("dish:arab:hummus_bi_tahini", "حمص", "ar"),
     ("dish:arab:ruz_mfalfal", "Licorice rice", "en"),
     ("cond:diabetes", "Rice", "en")],  # not a dish alias: ignored
    columns=["node_id", "alias", "lang"])
DISHES = pd.DataFrame({"dish_slug": ["hummus_bi_tahini", "ruz_mfalfal"]})


def test_ingredient_lists_expand_and_drop(raw):
    t = fndds.read_tables(raw, log=lambda s: None)
    lists = fndds.ingredient_lists(t, set(USDA["ndb"]))
    assert lists[RICE] == ([1001, 20044], 0)
    # rice food expanded; 999328 (single nutrient, even with a usda row) and 99999 dropped
    assert lists[CASSEROLE] == ([1001, 5062, 20044], 2)
    assert lists[APPLE] == ([9003], 0)


def test_food_levels(raw):
    t = fndds.read_tables(raw, log=lambda s: None)
    lv = fndds.food_levels(t, log=lambda s: None).set_index("food_code")
    casserole = lv.loc[CASSEROLE]
    assert casserole[["fat_level", "saturated_fat_level", "salt_level"]].tolist() == [
        "medium", "medium", "high"]  # 700 mg sodium -> 1.75 g salt
    assert pd.isna(casserole["sugars_level"])  # not reported -> no level, never a guess
    assert lv.loc[RICE].tolist() == ["low", "low", "low", "low"]  # 100 mg sodium -> 0.25 g salt


def test_food_levels_when_nutrient_id_holds_the_number(raw):
    """The real FNDDS 2021-2023 CSV keys food_nutrient.nutrient_id by nutrient_nbr (204)."""
    file = next(raw.rglob("food_nutrient.csv"))
    fn = pd.read_csv(file)
    fn["nutrient_id"] = fn["nutrient_id"].map({1004: 204, 1258: 606, 2000: 269, 1093: 307})
    fn.to_csv(file, index=False)
    t = fndds.read_tables(raw, log=lambda s: None)
    lv = fndds.food_levels(t, log=lambda s: None).set_index("food_code")
    assert lv.loc[RICE].tolist() == ["low", "low", "low", "low"]
    assert lv.loc[CASSEROLE, "salt_level"] == "high"


def test_food_levels_unmatched_values_raise(raw):
    file = next(raw.rglob("food_nutrient.csv"))
    fn = pd.read_csv(file)
    fn.loc[fn["nutrient_id"] == 1004, "nutrient_id"] = 1008  # fat missing: neither key complete
    fn.to_csv(file, index=False)
    t = fndds.read_tables(raw, log=lambda s: None)
    with pytest.raises(ValueError):
        fndds.food_levels(t, log=lambda s: None)


def test_build_drops_and_columns(raw):
    dishes, excluded = fndds.build(raw, USDA, ALIASES, DISHES, CFG, log=lambda s: None)
    assert list(dishes.columns) == list(fndds.DISH_COLUMNS)
    assert list(excluded.columns) == list(fndds.EXCLUDED_COLUMNS)
    assert set(dishes["food_code"]) == {RICE, CASSEROLE}
    reasons = dict(zip(excluded["food_code"], excluded["reason"], strict=True))
    assert reasons == {COLA: "beverage", APPLE: "few_ingredients", HUMMUS: "arab_dish_match"}
    assert excluded.set_index("food_code").loc[HUMMUS, "detail"] == "Hummus"
    assert set(dishes["split"]) <= set(fndds.SPLITS)
    casserole = dishes.set_index("food_code").loc[CASSEROLE]
    assert list(casserole["ingredient_ndbs"]) == [1001, 5062, 20044]
    assert casserole["n_dropped_ingredients"] == 2


def test_no_gram_weights_or_nutrient_values(raw):
    """LEAKAGE rule 10: only ids and levels reach M1."""
    dishes, _ = fndds.build(raw, USDA, ALIASES, DISHES, CFG, log=lambda s: None)
    forbidden = {"gram_weight", "amount", "fat", "saturated_fat", "sugars", "sodium_mg", "salt"}
    assert not forbidden & set(dishes.columns)


def test_parquet_round_trip(raw, tmp_path):
    dishes, _ = fndds.build(raw, USDA, ALIASES, DISHES, CFG, log=lambda s: None)
    out = tmp_path / "fndds_dishes.parquet"
    dishes.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    as_lists = [list(x) for x in back["ingredient_ndbs"]]
    assert as_lists == [list(x) for x in dishes["ingredient_ndbs"]]
    assert back["sugars_level"].isna().sum() == 1


def test_alias_matcher_whole_words_any_case():
    match = fndds.alias_matcher(["Rice", "Hummus", "Lentil soup"])
    assert match("Rice, white, cooked") == "Rice"
    assert match("Licorice candy") is None
    assert match("HUMMUS, plain") == "Hummus"
    assert match("Lentil soup, home recipe") == "Lentil soup"
    assert match("Lentils, boiled") is None


def test_dish_aliases_rejects_unknown_dish():
    bad = pd.DataFrame([("dish:arab:nope", "Nope", "en")], columns=["node_id", "alias", "lang"])
    with pytest.raises(ValueError):
        fndds.dish_aliases(bad, DISHES)


def test_beverage_ranges():
    assert fndds.is_beverage(7202) and fndds.is_beverage(1902) and fndds.is_beverage(9602)
    assert not fndds.is_beverage(3004) and not fndds.is_beverage(9802)


def test_split_is_80_10_10_and_deterministic():
    codes = list(range(10_000_000, 10_000_100))
    a = fndds.split(codes, seed=42, val=0.1, test=0.1)
    assert a == fndds.split(list(reversed(codes)), seed=42, val=0.1, test=0.1)
    counts = pd.Series(a).value_counts()
    assert (counts["train"], counts["val"], counts["test"]) == (80, 10, 10)


def test_sample_train_keeps_val_and_test():
    df = pd.DataFrame({"food_code": range(10), "split": ["train"] * 6 + ["val"] * 2 + ["test"] * 2})
    out = fndds.sample_train(df, 3, seed=0)
    assert (out["split"] == "train").sum() == 3 and (out["split"] != "train").sum() == 4
