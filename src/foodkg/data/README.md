# foodkg.data: loaders for the sources, and the recipe calculator

Turns raw downloads and hand-made tables into clean Python objects. No modelling here.
Sources and licences: [docs/DATASETS.md](../../../docs/DATASETS.md).

| Module | State | Does | Owner | Used by |
|---|---|---|---|---|
| `usda.py` | **written and tested** (`tests/test_usda.py`): `nutrient_nbr`, `read_sr_legacy`, `read_ars_ingredient_values`, `fndds_ingredient_codes`, `build_usda_foods` | nutrient numbers (fat 204, saturated fat 606, sugars 269, sodium 307, water 255), FNDDS counts; read SR Legacy + the ARS FNDDS ingredient values → `usda_foods` keyed by NDB number (D3, D4) | 1 | 01, extraction (USDA linking), calculator, node features |
| `fndds.py` | **written and tested** (`tests/test_fndds.py`): `read_tables`, `ingredient_lists`, `food_levels`, `exclusions`, `split`, `sample_train`, `build` | read FNDDS 2021–2023 (`food`, `survey_fndds_food`, `input_food`, `food_nutrient`, `nutrient`, `wweia_food_category`); ingredients from `input_food.sr_code`, expanding FNDDS "as ingredient" codes with `calc.expand`; levels from the food's own values; drops and split (D16) | 2 | 02 |
| `calc.py` | **written and tested** (`tests/test_calc.py`, `tests/test_calc_values.py`) | the recipe calculator: `Line`, `expand` (sub-recipes), `per_100g` (dry-matter water correction, 5% missing rule, salt from sodium), `fat_check` (D9); the 03b wiring: `book_links` (usda_links + `calc_link_overrides`), `book_recipes` (no-grams lines skipped, unlinked lines = no values), `calc_values`, `fat_check_report` (J17) | 1 | 03b |
| `arab.py` | **written and tested** (`tests/test_arab.py`) | `dishes()`, `book()`, `split()`, `published()`, `label_values(calc_values)` (one row per dish: `fat, saturated_fat, sugars, salt` and `<nutrient>_source` by `label_source`: LU for test dishes, salt from sodium; book fat + `calc_values` label rows for training dishes; never a `calculator_only` row, and a `calc_values` label row for a test dish raises), `check_recipes(arab_recipes)` (list of problems, `[]` = ready) | 1 | almost everything |

## Watch out

- **Leakage:** FNDDS also has ingredient gram weights and each food's nutrient values. Keep
  only ingredient ids and the 4 levels in `fndds_dishes` (docs/LEAKAGE.md, rule 10). Drop
  FNDDS foods that are Arab dishes (rule 15).
- **Keys:** ingredients are NDB numbers (`input_food.sr_code`, `sr_legacy_food.NDB_number`,
  `foundation_food.NDB_number`), not FDC ids. Keep `fdc_id` as an extra column for links.
- **Nutrient ids:** select by `nutrient.nutrient_nbr` (`usda.NUTRIENTS`) and print the FDC
  name and unit once in the log; FDC's own ids differ between tables and years.
- Missing nutrient → no level (`levels.level_of` returns `None`). Never fill with 0.
- A test dish's book row (`use = calculator_only`) is never a label (rule 16):
  `arab.py` should refuse to return it as one.
- `arab.py` should refuse unknown condition or allergen names (use `schema.cond_id` /
  `schema.allergen_id`, which raise). The cross-file checks are already in
  `tests/test_manual_data.py`.

Tests: `tests/test_usda.py` and `tests/test_fndds.py` (small fixtures, no real data).
