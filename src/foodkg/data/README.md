# foodkg.data: loaders for the raw sources

Turns raw downloads and hand-made tables into clean Python objects. No modelling here.

| Planned module | Does | Owner | Used by |
|---|---|---|---|
| `usda.py` | read the SR Legacy CSVs (`usda_raw_dir`), keep fat, saturated fat, sugars, sodium per 100 g, compute salt; write/read `usda_foods` | 2 | 01, extraction (USDA linking), graph build, node features, calculator baseline |
| `recipe1m.py` | read the Recipe1M+ nutrition file; map ingredient descriptions to SR Legacy `fdc_id` by **exact** description match (log misses); turn `fsa_lights_per100g` into levels with `levels.FSA_LIGHT_TO_LEVEL` | 2 | 02 |
| `recipenlg.py` | stand-in loader until Recipe1M+ arrives (at most 1 day of work; never reported) | 2 | 02 |
| `arab.py` | load and check `arab_dishes.csv`, `arab_dish_nutrients.csv`, `allergen_map.csv`, `rules.csv`, `aliases.csv`; make and load `split.json` (random 70/30, seed 42) | 1 | almost everything |

## Watch out

- **Leakage:** Recipe1M+ also has per-ingredient weights and nutrient values. Keep only
  ingredient ids and the 4 levels (docs/LEAKAGE.md, rule 10).
- Spot-check 20 Recipe1M+ recipes: does `fsa_lights_per100g` agree with `levels.level_of` on
  their per-100 g values? Check the key names (`fat`, `saturates`, `sugars`, `salt`) and
  colours (`green`, `orange`, `red`) against the real file before relying on `levels.py`.
- Missing nutrient → no level (`levels.level_of` returns `None`). Never fill with 0.
- `arab.py` should refuse unknown condition or allergen names (use `schema.cond_id` /
  `schema.allergen_id`, which raise).

Tests to add: `tests/test_arab.py` (CSV checks, split is 70/30, deterministic with seed 42,
no dish in both lists), `tests/test_usda.py` on a 5-row fixture.
