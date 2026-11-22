# data/manual/: hand-made inputs

Small CSVs typed and checked by people. Each file already exists with **its header row only**:
fill it in, keep the columns exactly as they are, and commit through a PR. Full column
descriptions: [docs/DATA_CONTRACTS.md §1](../../docs/DATA_CONTRACTS.md#1-hand-made-inputs-repodatamanual).

| File | Owner | Due | Read by |
|---|---|---|---|
| `arab_dishes.csv` | 1 | Thu Nov 19 | everyone (it fixes the scope) |
| `arab_dish_nutrients.csv` | 1 (a second member checks every number) | week 1 | graph build, M1 labels, test writers |
| `allergen_map.csv` | 1 | Fri Nov 20 | graph build, M2 templates, demo |
| `aliases.csv` | 3 | week 1 | entity linking, M2 question generation |
| `rules.csv` | 4 (1 checks it) | Fri Nov 20 | graph build, `foodkg.verdict`, test writers |
| `split.json` | 1 | Thu Nov 19, **frozen at gate 1** | M1, M2 data generation, test writers |

## How to fill them in

- **UTF-8** (Arabic must survive). In Excel use *Save As → CSV UTF-8*; better, edit in a
  Google Sheet and download as CSV.
- **Empty cell = unknown or not reported. Never write 0 for "missing".**
- **Slugs** (`dish_slug`): lowercase, `a-z 0-9 _` only, e.g. `kibbeh_bil_saniyeh`. They become
  ids like `dish:arab:kibbeh_bil_saniyeh`, so never rename one after gate 1.
- **Ids** must come from `foodkg.schema`: conditions in `schema.CONDITIONS`, allergens in
  `schema.ALLERGENS`, nutrients in `levels.NUTRIENTS`, levels `low/medium/high`.
- **Nutrients** are per 100 g. If the book prints per portion, record `basis_in_source=per_portion`
  and `portion_g`, and enter the converted per-100 g value (value × 100 / portion_g).
  Sodium goes in **mg**; code converts it to salt in grams.

### Examples (one row each)

`arab_dishes.csv`
```
tabbouleh,Tabbouleh,تبولة,aub,AUB p. 112,aub_book,AUB p. 112,
```
`arab_dish_nutrients.csv`
```
tabbouleh,aub,AUB table 4 p. 80,per_portion,150,7.1,1.0,2.3,420,M1,M3,
```
`allergen_map.csv` (every ingredient appears; `none` if it has no allergen)
```
<fdc_id>,"Seeds, sesame butter, tahini, from roasted and toasted kernels",sesame,
<fdc_id>,"Parsley, fresh",none,
```
`aliases.csv`
```
dish:arab:tabbouleh,tabouli,translit
dish:arab:tabbouleh,تبولة,ar
cond:diabetes,diabetic,en
allergen:sesame,سمسم,ar
```
`rules.csv`
```
r01,diabetes,sugars,high,limit_for,WHO guideline on sugars intake,"<quote>",<url>
```
`split.json` (made by code: random 70/30 over `arab_dishes.csv` with seed 42)
```json
{"seed": 42, "method": "random 70/30 over arab_dishes.csv", "train": ["..."], "test": ["..."]}
```

## Checks

Member 1's `src/foodkg/data/arab.py` should load these files and fail loudly on unknown ids,
bad slugs, duplicated rows or a dish missing from the split. Add those checks to `tests/`.
