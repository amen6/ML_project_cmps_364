"""foodkg.data.usda: nutrient numbers, the SR Legacy / ARS / FNDDS readers, usda_foods."""

import math

import pandas as pd
import pytest

from foodkg.data import usda

NAN = float("nan")


def test_nutrient_nbr():
    assert usda.nutrient_nbr("204") == "204"
    assert usda.nutrient_nbr(204) == "204"
    assert usda.nutrient_nbr("204.0") == "204"
    assert usda.nutrient_nbr(204.0) == "204"
    assert usda.nutrient_nbr("269.3") == "269.3"  # never merged with 269
    assert usda.nutrient_nbr(" 307 ") == "307"
    assert usda.nutrient_nbr("") == "" and usda.nutrient_nbr(NAN) == ""


def sr_frame():
    return pd.DataFrame([
        # ndb, fdc_id, description, category, fat, sfa, sugars, sodium, water
        [11529, 170457, "Tomatoes, red, raw", "Vegetables", 0.2, 0.03, 2.6, 5.0, 94.5],
        [12698, 170189, "Seeds, sesame butter, tahini", "Nuts", 53.8, 7.5, NAN, 115.0, 3.1],
    ], columns=["ndb", "fdc_id", "description", "food_category", *usda.VALUE_COLUMNS])


def ars_frame():
    return pd.DataFrame([
        [12698, "Tahini", 54.0, 7.6, 0.5, 116.0, 3.0],          # fills the empty sugars
        [99999, "A Foundation food", 1.0, 0.2, NAN, 40.0, 80.0],  # only in ARS
    ], columns=["ndb", "description", *usda.VALUE_COLUMNS])


def test_build_usda_foods():
    out = usda.build_usda_foods(sr_frame(), ars_frame(), {11529, 12698, 99999, 55555})
    assert list(out.columns) == list(usda.USDA_FOODS_COLUMNS)
    assert out["ndb"].is_unique and len(out) == 3  # 55555 has no values anywhere: not added
    by = out.set_index("ndb")
    assert by.loc[11529, "value_source"] == "sr_legacy"
    assert by.loc[11529, "fat"] == 0.2
    tahini = by.loc[12698]
    assert tahini["value_source"] == "sr_legacy+fndds_fill"
    assert tahini["sugars"] == 0.5 and tahini["fat"] == 53.8  # filled; SR value kept
    new = by.loc[99999]
    assert new["value_source"] == "fndds_ingredient" and pd.isna(new["fdc_id"])
    assert math.isnan(new["sugars"])  # missing stays missing, never 0


def test_salt_from_sodium():
    out = usda.build_usda_foods(sr_frame(), ars_frame(), set()).set_index("ndb")
    assert out.loc[11529, "salt"] == pytest.approx(5.0 * 2.5 / 1000)
    assert len(out) == 2  # without FNDDS codes nothing is added


def test_ars_fill_only_when_sr_is_empty():
    sr = sr_frame()
    sr.loc[0, "sugars"] = NAN
    out = usda.build_usda_foods(sr, ars_frame(), set()).set_index("ndb")
    assert math.isnan(out.loc[11529, "sugars"])  # not in ARS: stays empty
    assert out.loc[11529, "value_source"] == "sr_legacy"


def write_sr_legacy(folder):
    sub = folder / "FoodData_Central_sr_legacy_food_csv_2018-04"
    sub.mkdir(parents=True)
    pd.DataFrame({"fdc_id": [1, 2], "data_type": "sr_legacy_food",
                  "description": ["Tomatoes, raw", "Tahini"], "food_category_id": [11, 12]}
                 ).to_csv(sub / "food.csv", index=False)
    pd.DataFrame({"fdc_id": [1, 2], "NDB_number": [11529, 12698]}).to_csv(
        sub / "sr_legacy_food.csv", index=False)
    pd.DataFrame({"id": [1004, 1258, 2000, 1093, 1051, 1235],
                  "name": ["Total lipid (fat)", "Fatty acids, total saturated",
                           "Sugars, total including NLEA", "Sodium, Na", "Water", "Sugars, NLEA"],
                  "unit_name": ["G", "G", "G", "MG", "G", "G"],
                  "nutrient_nbr": [204.0, 606.0, 269.0, 307.0, 255.0, 269.3]}
                 ).to_csv(sub / "nutrient.csv", index=False)
    pd.DataFrame({"fdc_id": [1, 1, 1, 2, 2, 2], "nutrient_id": [1004, 2000, 1235, 1004, 1093, 1051],
                  "amount": [0.2, 2.6, 9.9, 53.8, 115.0, 3.1]}
                 ).to_csv(sub / "food_nutrient.csv", index=False)
    pd.DataFrame({"id": [11, 12], "code": [1100, 1200], "description": ["Vegetables", "Nuts"]}
                 ).to_csv(sub / "food_category.csv", index=False)


def test_read_sr_legacy(tmp_path):
    write_sr_legacy(tmp_path)
    logs = []
    sr = usda.read_sr_legacy(tmp_path, log=logs.append).set_index("ndb")
    assert sr.loc[11529, "sugars"] == 2.6  # 269, not 269.3 (9.9)
    assert sr.loc[11529, "food_category"] == "Vegetables"
    assert math.isnan(sr.loc[11529, "sodium_mg"]) and sr.loc[12698, "sodium_mg"] == 115.0
    assert any(line.startswith("204 Total lipid (fat) G") for line in logs)


def test_read_ars_long_format_with_header_below_row_one(tmp_path):
    rows = [["2021-2023 FNDDS At A Glance", None, None, None, None],
            [None, None, None, None, None],
            ["Ingredient code", "Ingredient description", "Nutrient code",
             "Nutrient description", "Nutrient value"],
            [99999, "A Foundation food", 204, "Total Fat", 1.0],
            [99999, "A Foundation food", 307, "Sodium", 40.0],
            [99999, "A Foundation food", 208, "Energy", 50.0],
            [12698, "Tahini", 269, "Sugars, total", 0.5]]
    xlsx = tmp_path / "ingredient_nutrient_values.xlsx"
    pd.DataFrame(rows).to_excel(xlsx, header=False, index=False)
    logs = []
    ars = usda.read_ars_ingredient_values(xlsx, log=logs.append).set_index("ndb")
    assert ars.loc[99999, "fat"] == 1.0 and ars.loc[99999, "sodium_mg"] == 40.0
    assert math.isnan(ars.loc[99999, "sugars"]) and ars.loc[12698, "sugars"] == 0.5
    assert "energy_kcal" not in ars.columns
    assert any("'Nutrient value'" in line for line in logs)


def test_fndds_ingredient_codes(tmp_path):
    pd.DataFrame({"fdc_id": [1, 1, 2, 2], "sr_code": [11529, 58100100, 12698, None]}
                 ).to_csv(tmp_path / "input_food.csv", index=False)
    assert usda.fndds_ingredient_codes(tmp_path) == {11529, 12698}
