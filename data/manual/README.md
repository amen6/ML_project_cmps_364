# data/manual/: hand-made inputs

Small CSVs typed and checked by people. Full column descriptions:
[docs/DATA_CONTRACTS.md §1](../../docs/DATA_CONTRACTS.md#1-hand-made-inputs-repodatamanual).
Where the numbers come from: [docs/DATASETS.md](../../docs/DATASETS.md).
`tests/test_manual_data.py` checks that these files agree with each other on every PR.

| File | State (Nov 25) | Owner | Read by |
|---|---|---|---|
| `arab_dishes.csv` | **filled**: 101 dishes (30 test, 71 train) | 1 | everyone (it fixes the scope) |
| `book_dishes.csv` | **filled**: the AUB book's 104 dishes and the decision for each | 1 | calculator, graph build |
| `arab_dish_nutrients.csv` | **filled, needs checking**: 30 LU rows (Member 3 checks) + 91 book rows (Member 1 checks) | 1 | graph build, labels, calculator, test writers |
| `split.json` | **filled**: test = the 30 LU dishes; **frozen at gate 1** | 1 | M1, M2 data generation, test writers |
| `aliases.csv` | **starter set** (593 rows from the source names and the book's Arabic glossary) | 3 | entity linking, M2 question generation, FNDDS de-duplication |
| `allergen_map.csv` | **filled, checked by Jad**: 185 rows for the 179 USDA foods linked in `usda_links` (Dec 10); a packaged food gets a group only if its ingredient list or standard recipe always has it | 1 | graph build, M2 templates, demo |
| `rules.csv` | header only; fixed at gate 1 | 4 (1 checks it) | graph build, `foodkg.verdict`, test writers |
| `calc_link_overrides.csv` | **filled, checked by Jad**: 47 fixes in 28 book recipes from the fat check (J17, Dec 10); only clearly wrong links (cooked instead of raw, wrong food, unlinked) | 1 | the calculator only (never the graph) |

The filled files were drafted by Claude on Nov 25 from the LU papers and Jad's photos of the
AUB book (Arabic names of book dishes: the book's own glossary, Appendix III B, pp. 96–97, D21) ([docs/VALIDATION.md](../../docs/VALIDATION.md)). The `checked_by` column is empty
on purpose: **a member compares every number with its source and writes their initials**.

## How to fill them in

- **UTF-8** (Arabic must survive). In Excel use *Save As → CSV UTF-8*; better, edit in a
  Google Sheet and download as CSV.
- **Empty cell = unknown or not reported. Never write 0 for "missing".**
- **Slugs** (`dish_slug`): lowercase, `a-z 0-9 _` only, e.g. `kibbeh_bil_saniyeh`. They become
  ids like `dish:arab:kibbeh_bil_saniyeh`, so never rename one after gate 1.
- **Ids** must come from `foodkg.schema`: conditions in `schema.CONDITIONS`, allergens in
  `schema.ALLERGENS`, nutrients in `levels.NUTRIENTS`, levels `low/medium/high`; ingredients
  by **NDB number** (as in `usda_foods.csv`), not FDC id.
- **Nutrients** are per 100 g (both sources print per 100 g edible portion). Sodium goes in
  **mg**; code converts it to salt in grams. For LU rows, copy the **sodium** column, never the
  salt column (it is rounded down, D5).

## How to check `arab_dish_nutrients.csv` (before gate 1)

1. LU rows (`source = lu`): open F1000Research 9:1254 **Table 3** (total sugar, sodium) and
   Nutrients 13:2462 **Table 1** (fat, SFA) and compare each of the 4 numbers per dish. The two
   rows flagged in `notes` (musakaa batinjan, riz bi lahmeh) need extra care.
2. Book rows (`source = aub`): open the Section IVb photos and compare **water** and **fat**
   for each `book_no` in `source_ref`. Rows flagged in `notes` were in a curved part of the page.
3. Write your initials in `checked_by`; fix any number in the same PR and say which.

## Decisions written into these files

- **Which book dishes are in** (`book_dishes.csv`, D7): 71 training dishes; 20 rows are the
  book's recipe of a test dish (`test_recipe`: used only by the calculator baseline); 11 are out
  of scope (Western dishes, and the basic components 1, 61, 92, which other recipes still use
  as sub-recipes); 2 near-duplicates of test dishes are kept out of training: 50 (white bean
  stew, the same family as the test bean stew) and 22 (eggplant in oil; its recipe has no
  chickpeas, so it is not LU's musakaa and does not feed the calculator either). Settled Nov 25.
- **Book row `use`** (`arab_dish_nutrients.csv`): `label` for training dishes;
  `calculator_only` for a test dish's book row. A test fails if a test dish gets a `label` book
  row (LEAKAGE rule 16).
- **Allergens** (`allergen_map.csv`, D11): follow the Annex II wording. Pine nuts → `none`;
  butter, ghee, laban, labneh, kishk → `milk`; bulgur, freekeh, semolina, moghrabieh, flour,
  bread → `gluten`; tahini → `sesame`; fully refined soybean oil → `none`.

### Examples (one row each)

`arab_dishes.csv`
```
tabbouleh,Tabbouleh,تبولة,Tabboule,43,lu,lu_table1,book no. 43 is the same dish (calculator baseline only)
```
`arab_dish_nutrients.csv`
```
falafel,lu,"F1000Res 2020;9:1254 Tab.3 (sugar, sodium); Nutrients 2021;13:2462 Tab.1 (fat, SFA)",label,11.7,4.4,3.2,620.0,,claude,,printed salt (1.5 g) is rounded down ...
kafta,aub,AUB 1970 Sec. IVb no. 79,label,22.1,,,,61.1,claude,,
```
`allergen_map.csv` (every ingredient appears; `none` if it has no allergen)
```
12698,"Seeds, sesame butter, tahini, from roasted and toasted kernels",sesame,
11297,"Parsley, fresh",none,
```
(check the NDB numbers in `usda_foods.csv`; these two are examples.)

`aliases.csv`
```
dish:arab:tabbouleh,tabouli,en
dish:arab:tabbouleh,تبولة,ar
cond:diabetes,diabetic,en
allergen:sesame,سمسم,ar
```
`rules.csv`
```
r01,diabetes,sugars,high,avoid_for,WHO guideline on sugars intake (2015),"<one sentence>",https://www.ncbi.nlm.nih.gov/books/NBK285538/
```
`calc_link_overrides.csv`
```
tarator_bi_tahini,39,2,Tehineh,12698,LLM linked whole sesame seeds,M1
```
