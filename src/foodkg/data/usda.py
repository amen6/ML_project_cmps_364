"""USDA FoodData Central constants for scripts 01 (usda_foods), 02 (FNDDS) and 03b (calculator).

Owner: Member 1. The functions that read the downloads go here too; scripts only wire them.

FoodData Central names a nutrient two ways: ``nutrient.nutrient_nbr`` is the old SR number and
is the same in SR Legacy, Foundation Foods and FNDDS; ``nutrient.id`` is FDC's own id (what
``food_nutrient.nutrient_id`` stores). Select by nutrient_nbr, then print the FDC name and unit
from nutrient.csv in the script log, so a person confirms them once (docs/VALIDATION.md).
"""

from __future__ import annotations

# our column in usda_foods.csv -> (SR nutrient number, FDC nutrient id, unit per 100 g)
NUTRIENTS = {
    "fat": ("204", 1004, "g"),  # Total lipid (fat)
    "saturated_fat": ("606", 1258, "g"),  # Fatty acids, total saturated
    "sugars": ("269", 2000, "g"),  # Sugars, total (incl. NLEA)
    "sodium_mg": ("307", 1093, "mg"),  # Sodium, Na
    "water": ("255", 1051, "g"),  # Water
    "energy_kcal": ("208", 1008, "kcal"),  # Energy (for checks only)
}

# FNDDS 2021-2023 counts from the USDA documentation, for sanity checks in script 02.
FNDDS_FOODS_AND_BEVERAGES = 5432
FNDDS_BEVERAGES = 605

# usda_foods.csv value_source column: where a row's values came from (docs/DATA_CONTRACTS.md).
VALUE_SOURCES = ("sr_legacy", "fndds_ingredient", "sr_legacy+fndds_fill")
