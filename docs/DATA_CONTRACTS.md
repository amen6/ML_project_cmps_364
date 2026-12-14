# Data contracts: every file, its owner, its format, and who reads it

Four people build four parts that meet only through files. This page is the agreement on
what each file looks like. **If you produce a file, it must match this page. If you change
a format, update this page in the same pull request and tell the people who read it.**
Where each source comes from (URL, version, licence) is in [DATASETS.md](DATASETS.md).

Every file has a short **name** (in backticks below). Code never hard-codes a path; it asks
for the name:

```python
from foodkg.config import path
edges = path("edges")                         # absolute path, on Drive or local
out = path("run_file", system="ours", seed=0, mkdir=True)
```

The names and their locations are in [`configs/paths.yaml`](../configs/paths.yaml). A test
(`tests/test_config.py`) fails if a name there is missing from this page.

- `{repo}` = this git repository (small files we commit).
- `{data}` = the shared **Google** Drive folder `P12-data` (large, licensed or generated files;
  never in git). Google Drive because Colab mounts it directly ([COLAB.md](COLAB.md)); the book
  photos can stay in the team's OneDrive folder.

Contents: [Shared conventions](#shared-conventions) ·
[Hand-made inputs](#1-hand-made-inputs-repodatamanual) ·
[Test sets](#2-test-sets-repodatatest-frozen-at-gate1-data) ·
[Raw downloads](#3-raw-downloads-dataraw) · [Processed](#4-processed-files-dataprocessed) ·
[Graph](#5-the-knowledge-graph-datagraph) · [Checkpoints](#6-checkpoints-dataartifacts) ·
[M2 data](#7-m2-training-data-datam2_data) · [Results](#8-results-reporesults) ·
[In-memory objects](#9-objects-passed-between-modules) ·
[Hand-off calendar](#10-hand-off-calendar)

---

## Shared conventions

| Thing | Rule | Defined in |
|---|---|---|
| Arab dish id | `dish:arab:<slug>` (lowercase `a-z0-9_`, e.g. `dish:arab:kibbeh_bil_saniyeh`). The 101 slugs are fixed in `arab_dishes.csv` | `foodkg.schema.dish_id` |
| FNDDS dish id | `dish:fndds:<8-digit food code>`, e.g. `dish:fndds:58100100` | `foodkg.schema.dish_id(code, origin="fndds")` |
| Ingredient id | `ing:<ndb>`: the USDA **NDB number** (FNDDS calls it "ingredient code" / `sr_code`), e.g. `ing:11529` for raw tomatoes. Not the FDC id ([DECISIONS.md](DECISIONS.md) D3) | `foodkg.schema.ing_id` |
| Level id | `level:<nutrient>:<low/medium/high>`, nutrient in `fat, saturated_fat, sugars, salt` | `foodkg.schema.level_id` |
| Allergen id | `allergen:<name>`, one of the 14 EU Annex II groups in `schema.ALLERGENS` | `foodkg.schema.allergen_id` |
| Condition id | `cond:<name>`: `diabetes, high_blood_pressure, heart_disease, overweight, kidney_disease` | `foodkg.schema.cond_id` |
| Edge id | `e_` + 12 hex characters from `schema.edge_id(head, relation, tail, source)`. Never changes once gate 1 has passed | `foodkg.schema.edge_id` |
| Levels | per 100 g, UK traffic-light cutoffs for foods; salt (g) = sodium (mg) × 2.5 / 1000 | `foodkg.levels` |
| Verdicts | `low/medium/high`, `contains/may contain/does not contain`, `fine/limit/avoid`, two-constraint `"<suitability> \| <allergen>"`, and `I don't know` | `foodkg.verdict` |
| Missing value | **empty cell**, never `0`. `0` means "measured, zero" | everywhere |
| Text encoding | UTF-8 everywhere (Arabic must survive). CSV with a header row; JSONL = one JSON object per line | everywhere |
| Language codes | `en`, `ar`, `translit` (Arabic name in Latin letters, e.g. *mjaddara*) | everywhere |
| People codes | `M1` Jad, `M2` Jouni, `M3` Moussa, `M4` Amen, in every `typed_by`, `checked_by`, `entered_by`, `labeler` column | everywhere |

---

## 1. Hand-made inputs (`{repo}/data/manual/`)

Small, typed or checked by people, reviewed in pull requests. `tests/test_manual_data.py`
checks that they agree with each other. Details and examples:
[`data/manual/README.md`](../data/manual/README.md).

**Status on Nov 25:** `arab_dishes`, `book_dishes`, `arab_dish_nutrients`, `aliases` and
`split` are filled in (drafted by Claude from the sources, see [VALIDATION.md](VALIDATION.md)).
The `checked_by` column of `arab_dish_nutrients` is empty: **a member checks every number
against the source before gate 1**. `allergen_map`, `rules` and `calc_link_overrides` are
header-only templates.

### `arab_dishes`: `data/manual/arab_dishes.csv` (Member 1) — the 101 dishes
One row per Arab dish. This list fixes the scope.

| Column | Example | Notes |
|---|---|---|
| dish_slug | `tabbouleh` | becomes `dish:arab:tabbouleh`; never renamed after gate 1 |
| name_en | `Tabbouleh` | |
| name_ar | `تبولة` | Arabic script. Training dishes: the book's glossary name (D21); test dishes: the Lebanese name (the book's name is an alias) |
| lu_name | `Tabboule` | the name printed in the LU tables; empty for training dishes |
| book_no | `43` | AUB book Section IV number; empty if the dish is not in the book |
| label_source | `lu` | `lu` = test dish (lab-measured); `aub_calc` = training dish (book fat + calculated) |
| ingredients_source | `lu_table1` | `lu_table1` (test dishes) or `aub_book` (training dishes) |
| notes | | |

### `book_dishes`: `data/manual/book_dishes.csv` (Member 1) — the AUB book's 104 dishes
Why each book dish is in or out. The book is *Food Composition Tables for Use in the Middle
East* (AUB, 1970), Section IVa (recipes in grams) and IVb (composition per 100 g).

| Column | Example | Notes |
|---|---|---|
| book_no, book_code | `61`, `STUR` | as printed |
| name_en, name_translit | `Basic stuffing`, `Hashwat il mahashi` | as printed |
| name_ar | `حشوه المحاشي` | from the book's Arabic glossary (Appendix III B, pp. 96–97), as printed |
| section | `vegetables` | `cereals_pulses`, `vegetables`, `eggs_fish_meat_poultry`, `pastries_sweets` |
| decision | `excluded_scope` | `train` (71), `test_recipe` (20: same dish as an LU test dish; recipe used only by the calculator baseline), `excluded_scope` (11: Western dish or a basic component), `excluded_duplicate` (2: near-duplicates of a test dish, 22 and 50) |
| dish_slug | | the dish this row is (train / test_recipe); empty when excluded |
| reason | | one line |

Excluded basic components (61 stuffing, 92 pie dough, 1 white sauce) are still used **as
sub-recipes** when another recipe calls for them.

### `arab_dish_nutrients`: `data/manual/arab_dish_nutrients.csv` (Member 1) — published values
One row per (dish, source). Only published numbers: calculated values live in `calc_values`.

| Column | Example | Notes |
|---|---|---|
| dish_slug | `falafel` | |
| source | `lu` | `lu` (Lebanese University measurements) or `aub` (AUB book Section IVb) |
| source_ref | `F1000Res 2020;9:1254 Tab.3 ...` | table, page or row number |
| use | `label` | `label`, or `calculator_only` for the book row of a test dish (never a label) |
| fat_g_100g, saturated_fat_g_100g, sugars_g_100g | `11.7` | grams per 100 g. Empty = not reported |
| sodium_mg_100g | `620` | **milligrams** of sodium per 100 g; code turns it into salt (D5) |
| water_g_100g | `66.1` | book rows only: the cooked dish's water, for the calculator |
| entered_by / checked_by | `claude` / `M3` | the checker compares every number with the source |
| notes | | e.g. "printed salt is rounded down" |

Rows: 30 `lu` (the test dishes: fat, saturated fat, sugars, sodium), 71 `aub` with use
`label` (training dishes: fat, water), 20 `aub` with use `calculator_only` (the test dishes'
book recipes: fat, water). Both sources print values per 100 g edible portion.

### `allergen_map`: `data/manual/allergen_map.csv` (Member 1)
Every ingredient any Arab dish uses appears **at least once**, so "checked, no allergen" is
recorded, not guessed.

| Column | Example | Notes |
|---|---|---|
| ndb | `12698` | NDB number (as in `usda_foods`) |
| usda_description | `Seeds, sesame butter, tahini, ...` | for humans reading the file |
| allergen | `sesame` | one of `schema.ALLERGENS`, or `none` |
| notes | | |

One row per (ingredient, allergen) pair; an ingredient in two groups has two rows. Map by
the Annex II wording (D11): **pine nuts are `none`** (not one of the 8 Annex II nuts);
butter, ghee, laban, labneh, kishk are `milk`; bulgur, freekeh, semolina, moghrabieh are
`gluten`; refined soybean oil is `none`.

### `aliases`: `data/manual/aliases.csv` (Member 3)
At least 3 aliases per dish (English, Arabic, transliterations), plus conditions and allergens.
A starter set (593 rows, from the source names and the book's Arabic glossary) is in place;
Member 3 adds common spellings, conditions and allergens.

| Column | Example |
|---|---|
| node_id | `dish:arab:tabbouleh`, `cond:diabetes`, `allergen:sesame` |
| alias | `tabouli`, `تبولة`, `diabetic`, `سكري`, `sesame`, `سمسم` |
| lang | `en`, `ar` or `translit` |

No alias may point to two nodes (tested). Script 02 also uses the `en`/`translit` aliases to
drop FNDDS foods that are Arab dishes.

### `rules`: `data/manual/rules.csv` (Member 4; Member 1 checks it) — fixed at gate 1
A few dozen rules. The LLM drafts each rule from the guideline text with the quote it rests
on; a person checks every rule against the source ([DATASETS.md §5](DATASETS.md#5-dietary-guidelines-for-the-rule-table)).

| Column | Example |
|---|---|
| rule_id | `r01` |
| condition | `diabetes` |
| nutrient | `sugars` |
| level | `high` |
| relation | `limit_for` or `avoid_for` |
| guideline | `WHO sugars guideline 2015` |
| quote | the sentence the rule is written from |
| url | link to the guideline |

The verdict a rule set gives is computed **only** by `foodkg.verdict.condition_verdict`
(worst rule wins; "I don't know" when a needed level is missing). Decide the **medium-level
rules deliberately** (D14): with only high-level rules, almost every suitability answer about
the 30 test dishes would be "fine" (see [VALIDATION.md](VALIDATION.md#c-the-test-set-and-what-it-can-measure)).

### `calc_link_overrides`: `data/manual/calc_link_overrides.csv` (Member 1)
Human fixes to a book line's USDA link, used **only by the calculator** (labels and the
calculator baseline). They never change graph edges: the graph keeps the LLM's links,
mistakes included, because M1 is evaluated on finding them (D10, LEAKAGE rule 18).

| Column | Example |
|---|---|
| dish_slug, book_no, line_no | `tarator_bi_tahini`, `39`, `2` |
| ingredient_text | `Tehineh` |
| ndb | the correct NDB number |
| reason | `LLM linked sesame seeds, whole` |
| checked_by | `M1` |

### `split`: `data/manual/split.json` (Member 1; frozen at gate 1)
```json
{"method": "by source, not random: test = the 30 dishes with lab-measured values ...",
 "frozen_at": "tag gate1-data", "train": ["ardishawki_bi_zeit", "..."], "test": ["baba_ghanouj", "..."]}
```
Slugs, not full ids. **Test = the 30 LU-measured dishes; train = the 71 book dishes with
decision `train`.** The test dishes are the only dishes test questions ask about, and their
levels never reach any training run. See [LEAKAGE.md](LEAKAGE.md).

---

## 2. Test sets (`{repo}/data/test/`, frozen at `gate1-data`)

Written by people from the **sources** (LU tables, rule table, LU ingredient lists read by
hand), never from our graph. After the tag `gate1-data`, changes need the whole team's
agreement and a note in the report. Details: [`data/test/README.md`](../data/test/README.md).

### `test_questions`: `data/test/questions.jsonl` (Members 4 and 2; never Member 3) — test set 1
~200 lines: ~50 each of `level`, `allergen`, `suitability`, `two_constraint`; ~50 in Arabic.
```json
{"qid": "q001", "question": "Is falafel high in salt?", "lang": "en", "type": "level",
 "dish": "dish:arab:falafel", "nutrient": "salt", "condition": null, "allergen": null,
 "reference_verdict": "high", "reference_reason": "620 mg sodium = 1.55 g salt per 100 g",
 "reference_source": "F1000Res 2020;9:1254 Table 3", "gold_edge_ids": [], "missing": false}
```
- `gold_edge_ids` and `missing` are filled in phase 2 (Members 1 and 4). `missing: true` = the
  graph lacks the fact; the question still counts.
- Two-constraint: `"type": "two_constraint"`, both `condition` and `allergen` set,
  `"reference_verdict": "limit | contains"`.
- Allergen references are only `contains`, `does not contain` or `I don't know`.

### `consistency`: `data/test/consistency.jsonl` (Member 4)
30 base questions × 3 rewordings = 90 lines, LLM-written and checked by eye.
```json
{"qid": "c017_v2", "base_qid": "q017", "question": "...", "lang": "en"}
```
The reference is the base question's. Score: share of the 30 with the same verdict on all 3.

### `unanswerable`: `data/test/unanswerable.jsonl` (Member 4)
20 questions the graph cannot answer (a dish not in it, a nutrient no source gives). Same
fields as `questions.jsonl`, `"reference_verdict": "I don't know"`.

### `test_allergen_table`: `data/test/allergen_table.csv` (Member 2 writes it; Member 4 commits it)
The hand reading of every test dish's LU ingredient list ([VERDICT_GUIDE §4](VERDICT_GUIDE.md#4-allergen-questions)):
30 dishes × 12 groups (not sulphites, lupin) = 360 rows. Every allergen reference (and the
allergen part of every two-constraint reference) comes from it.

| Column | Example |
|---|---|
| dish_slug | `hummus_bi_tahini` |
| allergen | `sesame` (one of `schema.ALLERGENS`) |
| verdict | `contains`, `does not contain` or `I don't know` |
| evidence | the words of the LU list, e.g. `tahini` |
| notes | |

### `test2_questions`: `data/test2/questions.jsonl` (Member 1, D64) — test set 2
160 questions about the 30 test dishes, made by `scripts/14_make_test2.py` from combinations test
set 1 never asked and locked before v2 ran; same fields as `test_questions`, with
`gold_edge_ids` empty and `missing` null (accuracy only). See data/test2/README.md.

### `val_questions`: `data/val/questions.jsonl` (Member 1, D65) — v2 validation, not a test set
About 160 questions about the **training** dishes only, made by `scripts/15_v2.py --make-val`
(`foodkg.eval.valset`) to choose v2's switches: `qid, question, lang, type, dish, nutrient,
condition, allergen, reference_verdict`. References from the sources (book and calculator
levels, the rule table, the book recipe text read with the verdict guide's group words).

### `dev_questions`: `data/dev/questions.jsonl` (Member 4) — not a test set
20 questions about **training** dishes (5 per type, 5 in Arabic, `qid` `d01`–`d20`), same
fields as `test_questions`. Not secret: the skeleton, prompt tuning, system development and
demo examples use them. Never used for reported results ([data/dev/README.md](../data/dev/README.md)).

### `triples_labeled`: `data/test/triples_labeled.csv` (Member 1, phase 2) — test set 2
200 random LLM-extracted Arab `contains` triples (training and test dishes), labeled against
the recipe text and the evidence quote **after extraction is frozen**. Member 1 does not
train M1, so no one labels data for their own model.

| Column | Example |
|---|---|
| edge_id | `e_0992c9e25c62` |
| head / tail | `dish:arab:tabbouleh` / `ing:<ndb>` |
| mention / evidence | `bulgur wheat` / `... mint, bulgur wheat, lemon juice ...` |
| label | `correct` or `wrong` |
| error_type | `missed`, `wrong_usda_match`, `not_an_ingredient`, `other`, or empty |
| labeler / notes | `M4` (on behalf of Member 1, D40) / |
| label_2 / error_type_2 / labeler_2 | optional: the second, blind labels of 50 rows (`M3`); empty elsewhere. They give the agreement only: `label` is the one that counts |

### `blind_answers`: `data/test/blind_answers_member1.csv` (Member 1, phase 2)
Member 1 answers 40 test questions picked by Member 4 (the sheet "P12 blind 40": question
text only), from the sources, without seeing the references or our graph.
Columns: `qid, verdict, reason`. Member 4 reports the agreement and logs any reference fixed.

---

## 3. Raw downloads (`{data}/raw/`)

Never edited by hand. Download steps, versions and licences: [DATASETS.md](DATASETS.md).

| Name | What | Owner |
|---|---|---|
| `raw_dir` | the folder itself | Member 2 |
| `usda_raw_dir` | FoodData Central **SR Legacy** CSV (April 2018), unzipped | Member 1, Thu Nov 26 |
| `fndds_raw_dir` | FoodData Central **FNDDS 2021–2023** CSV (Oct 2024 release), unzipped | Member 2, Thu Nov 26 |
| `fndds_ingredient_values` | ARS FNDDS 2021–2023 "Ingredient Nutrient Values" spreadsheet, saved as `ingredient_nutrient_values.xlsx` | Member 2, Thu Nov 26 |
| `book_photos_dir` | photos of the AUB book: recipes (Section IVa, pp. 45–73, 29 photos), composition (IVb, pp. 74–77), Arabic glossary (Appendix III B, pp. 96–97). Kept in the team's OneDrive folder `P12-data`; a copy here is optional (no script reads them) | Member 1 |
| `arab_recipes` | typed recipes, one row per ingredient line (columns below) | Member 1 owns, everyone types |

`arab_recipes` (`raw/arab_recipes.csv`; typed or vision-LLM-transcribed in a shared Google
Sheet, a second person checks every line against the photo, then exported):

| Column | Example | Notes |
|---|---|---|
| dish_slug | `kousa_mihshi` | empty for sub-recipes (book 1, 61, 92) |
| book_no | `72` | book recipes; empty for LU lists |
| recipe_source | `aub_book` | `aub_book` or `lu_table1` |
| recipe_ref | `AUB 1970 Sec. IVa no. 72` | |
| line_no | `3` | book: one line per printed ingredient line; LU: always `1` |
| grams | `500` | book lines: the printed grams; LU: empty |
| ingredient_text | `Basic stuffing` | as printed. LU: the whole Table 1 text of the dish |
| sub_recipe_book_no | `61` | when the line is another book recipe |
| typed_by, checked_by | | |

It stays on Drive rather than in git because it is the book's text (R10).

**How to transcribe your quarter (Thu Nov 26 – Fri Nov 27).** Quarters by photo are in
[ROLES.md](ROLES.md#everyone). In the `Book Pages` folder, `OCR text/`
has a rough OCR of every recipe photo and `recipe_photo_index.csv` says which recipes each
photo holds. Skip the 10 recipes we don't use: 2, 3, 4, 5, 15, 22, 28, 32, 50, 97.
1. Give Claude (in the P12 project) one photo and its OCR text with this prompt:
   *"Transcribe every recipe on this page into CSV rows with the columns
   `book_no,line_no,grams,ingredient_text,sub_recipe_book_no`. One row per ingredient line, in
   printed order, numbered from 1 within each recipe. Copy the ingredient text exactly as
   printed. `grams` is the number in the 'Amt. in Grams' column. If the line is another recipe
   of the book (e.g. 'Basic stuffing', 'White sauce', 'Ajeen'), put that recipe's number in
   `sub_recipe_book_no`. Skip the method and the yield. Put '?' for any number you cannot
   read. The OCR text may be wrong; the photo wins."*
2. Paste the rows into the shared sheet; fill `dish_slug` (from `book_dishes.csv`),
   `recipe_source = aub_book`, `recipe_ref = AUB 1970 Sec. IVa no. <n>` and `typed_by`.
3. **Check every line and every number against the photo yourself** before you hand over.
   Then the checker (ROLES.md) compares again and fills `checked_by`. No `?` may remain.

**LU list conventions** (so the extraction prompt and the test writers read lists the same
way): every listed item is an ingredient, including stated accompaniments ("served with a
tahini-lemon-garlic sauce" gives tahini, lemon juice, garlic); "A and/or B" gives both;
"optional X" gives X with `optional: true`; "salt and pepper" gives salt and black pepper;
a dish with parts (shishbarak: dough, stuffing, stew) lists all parts; an unspecified part
("basic vegetable stuffing") stays as one mention the linker may leave unlinked.

---

## 4. Processed files (`{data}/processed/`)

### `usda_foods`: `processed/usda_foods.csv` (Member 1, script 01, Thu Nov 26)
One row per NDB number. Member 1's USDA linking, the calculator and node features read it.

| Column | Notes |
|---|---|
| ndb, fdc_id | NDB number (the key) and the FDC id (for links to the FDC website) |
| description, food_category | USDA's |
| fat, saturated_fat, sugars, water | g per 100 g; empty = not reported |
| sodium_mg, salt | sodium in mg, salt in g (= sodium × 2.5 / 1000) |
| value_source | `sr_legacy`, `fndds_ingredient` or `sr_legacy+fndds_fill` (D4) |

### `fndds_dishes`: `processed/fndds_dishes.parquet` (Member 2, script 02)
One row per kept FNDDS food: `food_code, fdc_id, description, wweia_category,
ingredient_ndbs (list of int), n_dropped_ingredients, fat_level, saturated_fat_level,
sugars_level, salt_level, split` (`train`/`val`/`test`, 80/10/10 with `split_seed`).
**Never** add ingredient gram weights or the food's nutrient values: they would let M1
compute the label (LEAKAGE rule 10).

### `fndds_excluded`: `processed/fndds_excluded.csv` (Member 2, script 02)
`food_code, description, reason, detail`; reason is `beverage`, `few_ingredients` or
`arab_dish_match` (the alias that matched). The `arab_dish_match` rows are reviewed by
Members 1 and 2 once and pasted in the PR (LEAKAGE rule 15).

### `arab_extracted`: `processed/arab_extracted.jsonl` (Member 1, script 03)
One line per recipe: the 94 book recipes (71 training dishes, the 20 test dishes' book
recipes for the calculator only, and the sub-recipes 1, 61, 92) and the 30 LU lists. Each
has a `recipe_id`: `book:<book_no>` or `lu:<dish_slug>`; `dish_slug` is empty for sub-recipes.
```json
{"recipe_id": "lu:tabbouleh", "recipe_source": "lu_table1", "dish_slug": "tabbouleh",
 "recipe_ref": "F1000Res 2020;9:1254 Table 1", "prompt_version": "v2",
 "ingredients": [{"mention": "bulgur wheat", "line_no": 1, "grams": null, "optional": false,
                  "sub_recipe_book_no": null, "evidence": "... mint, bulgur wheat, lemon juice ..."}]}
```
Frozen after gate 1: no fixing triples by hand (M1 is evaluated on catching these errors).

### `usda_links`: `processed/usda_links.csv` (Member 1, script 03)
`recipe_id, recipe_source, dish_slug, line_no, mention, candidates (JSON list of 5 NDB
numbers), ndb, usda_description, link_score, method` (`exact`, `fuzzy+embedding+llm`). Empty
`ndb` = left unlinked; sub-recipe lines are not linked (the calculator expands them).
The graph uses a training dish's `book:` links and a test dish's `lu:` links only (rule 17).

### `calc_values`: `processed/calc_values.csv` (Member 1, script 03b)
One row per book recipe used: `dish_slug, book_no, use (label / calculator_only), raw_g,
cooked_g, fat, saturated_fat, sugars, sodium_mg, salt, fat_book, fat_check, n_lines,
missing_note` (values per 100 g of the cooked dish; method in `foodkg/data/calc.py`, D9).

### `passages`: `processed/passages.jsonl` (Member 1, phase 2) — text RAG input
One passage per recipe, per table row (written as a sentence), per rule (its guideline
sentence), plus the 4 level-cutoff sentences (`foodkg.levels.cutoff_sentences()`).
```json
{"passage_id": "p_tbl_falafel", "kind": "table_row", "dish": "dish:arab:falafel",
 "text": "Falafel has 11.7 g fat, 4.4 g saturated fat, 3.2 g sugars and 620 mg sodium per 100 g.",
 "source": "lu", "source_ref": "F1000Res 2020;9:1254 Table 3; Nutrients 2021;13:2462 Table 1"}
```
`kind` is `recipe`, `table_row`, `rule` or `cutoff`. Test dishes ARE included (the graph
includes their facts too), so text RAG and graph RAG see the same information. Table-row
passages use the same values as the graph's labels (LU for test dishes; book fat and
calculated values for training dishes), never the `calculator_only` rows.

---

## 5. The knowledge graph (`{data}/graph/`)

### `nodes`: `graph/nodes.csv` (Member 1, script 04)
Columns `foodkg.schema.NODE_COLUMNS`: `node_id, type, name, name_ar`.
Example: [`tests/fixtures/toy_graph/nodes.csv`](../tests/fixtures/toy_graph/nodes.csv).

### `edges`: `graph/edges.csv` (Member 1, script 04) — graph v0
Columns `foodkg.schema.EDGE_COLUMNS`. Every row passes `schema.validate_edge`.
Example: [`tests/fixtures/toy_graph/edges.csv`](../tests/fixtures/toy_graph/edges.csv).

| Column | Meaning |
|---|---|
| edge_id | `schema.edge_id(head, relation, tail, source)` |
| head, relation, tail | see the relation table below |
| source | `lu, aub, calc, fndds, usda, llm, manual, m1` |
| source_ref | table/row, book number, food code, NDB number, `rules.csv r07`, or `m1 seed0` |
| confidence | 1.0 for tables/manual/calculated; LLM link score or M1 score otherwise |
| status | `extracted` (LLM, unchecked), `verified` (LU, AUB, calculator, FNDDS, USDA, manual), `predicted` (M1), `removed` (M1 repair) |
| evidence | the quote, for LLM edges |
| split | `train` / `test` for edges of Arab dishes; empty otherwise (FNDDS edges included) |

| Relation | Head → tail | Source (`schema.RELATION_SOURCES`) | In M1's graph? |
|---|---|---|---|
| `contains` | dish → ingredient | `fndds` (FNDDS lists), `llm` (Arab extraction), `m1` (repair) | yes (and the link-prediction target) |
| `has_level` | ingredient → level | `usda` | yes |
| `in_group` | ingredient → allergen | `manual` | yes |
| `has_level` | dish → level | test dishes `lu`; training dishes `aub` (fat) and `calc` (the other 3); FNDDS `fndds`; `m1` (predicted-levels ablation) | **no: it is the label M1 predicts** |
| `limit_for`, `avoid_for` | level → condition | `manual` (rules.csv) | no: for answering only |
| `may_contain` | dish → ingredient | `m1` | no: shown as predicted |

`foodkg.schema.in_gnn_graph(head, relation)` encodes the last column; use it, don't re-type it.

### `graph_stats`: `results/graph/graph_stats.json` (Member 1, script 04) — committed
`{"nodes": {"dish": 4611, ...}, "edges": {"contains": {"llm": {"extracted": 980}, "fndds": {...}}, ...},
"unlinked_mentions": 37, "arab_dishes_without_contains": []}`. Script 12 turns it into the
graph-statistics table.

### `node_features`: `graph/node_features.pt` (Member 2, script 05)
`torch.save({"node_ids": [...], "x": FloatTensor[N, 384], "usda": FloatTensor[N, 4],
"encoder": "intfloat/multilingual-e5-small"})`. `usda` is log1p-scaled per-100 g fat,
saturated fat, sugars, salt from `usda_foods`, zeros for non-ingredients.

### `m1_triple_scores`: `graph/m1_triple_scores.csv` (Member 2, script 07)
`edge_id, fold, score`: one row per LLM-extracted Arab `contains` triple, scored by the CV
model that did **not** train on it.

### `m1_level_predictions`: `graph/m1_level_predictions.csv` (Member 2, script 07)
`dish, nutrient, predicted_level, p_low, p_medium, p_high, model` where `model` is
`main_seed0` (all 101 Arab dishes; used by the system and its "predicted levels" ablation)
or `cv_fold<k>` (the 71 training dishes, each from the fold that hid it; RQ1 CV numbers only).

### `edges_repaired`: `graph/edges_repaired.csv` (Member 2, script 07)
Same columns as `edges`. Rows are never deleted: bad triples get `status=removed`; M1's
replacement and `may_contain` edges are added with `source=m1, status=predicted`.
Systems answer from rows whose status is not `removed`.

---

## 6. Checkpoints (`{data}/artifacts/`)

| Name | What | Notes |
|---|---|---|
| `m1_dir` | `artifacts/m1/seed{seed}/` | the main M1 model (FNDDS train + 71 Arab training dishes) |
| `m1_model` | `.../model.pt` | `{"state_dict", "config", "epoch", "optimizer"}` so `--resume` works |
| `m1_node_embeddings` | `.../node_embeddings.pt` | `{"node_ids": [...], "emb": FloatTensor[N, hidden]}`; **the only M1 embeddings M2 may use** |
| `m1_cv_dir` | `artifacts/m1/cv/fold{fold}/` | the 5 CV runs (out-of-fold triple scores, CV levels); never feed them to M2 |
| `m2_dir` | `artifacts/m2/seed{seed}/` | |
| `m2_encoder` | `.../encoder/` | sentence-transformers `save()` folder (stage 1) |
| `m2_fusion` | `.../fusion.pt` | stage 2 MLP state dict + config |
| `text_rag_index` | `artifacts/text_rag/index.pt` | `{"passage_ids", "emb"}` from the **untrained** encoder |
| `llm_cache` | `llm_cache/` | `foodkg.llm` disk cache; keyed by model, prompt and settings |

---

## 7. M2 training data (`{data}/m2_data/`)

### `m2_train`, `m2_val`: `m2_data/m2_train.jsonl`, `m2_data/m2_val.jsonl` (Member 3, script 08)
Generated from **training dishes only** (`split.json` train list; 10% of them held for `m2_val`).
```json
{"qid": "g00042", "question": "هل الكفتة مناسبة لمرضى السكري؟", "lang": "ar",
 "type": "suitability", "template_id": "suit_03", "dish": "dish:arab:kafta",
 "condition": "cond:diabetes", "allergen": null, "verdict": "fine",
 "gold_paths": [["e_...", "e_..."]], "candidate_paths": null}
```
`gold_paths` is a list of paths, each a list of edge ids. `candidate_paths` may be stored or
recomputed with `foodkg.graph.paths` (Member 3's choice; say which in `m2/README.md`).

---

## 8. Results (`{repo}/results/`)

Small text files, committed, so every number in the report can be traced to a file.

### `run_file`: `results/runs/{system}_seed{seed}.jsonl` (Member 4, script 11)
`system` is one of `llm_only, text_rag, graph_rag_untrained, ours, ours_before_repair,
ours_m2_stage1_only, ours_predicted_levels, oracle_gold_paths` (suffix `_consistency` or
`_unanswerable` for those test sets, `_dev` for the dev questions). One line per question:
```json
{"qid": "q001", "system": "ours", "seed": 0, "verdict": "high",
 "reason": "Falafel has salt: high [1].", "cited": [1],
 "facts": [{"n": 1, "edge_ids": ["e_..."], "text": "Falafel has salt: high.", "predicted": false}],
 "raw_output": "{...}", "parse_ok": true}
```

### `retrieval_run`: `results/runs/retrieval_{variant}_seed{seed}.jsonl` (Member 3, script 10)
`variant` in `bm25, untrained, stage1, stage2`. One line per question:
`{"qid", "variant", "seed", "ranked": [{"edge_ids": [...], "score": 0.83}], "gold_paths": [...]}`
(top 20 kept, Recall@5 uses the top 5).

### `retrieval_misses`: `results/runs/retrieval_misses.csv` (Member 3, script 10 `--misses`, S16)
20 misses of `stage1` and `stage2` (seed 0) on the test questions, one row each:
`qid, variant, seed, type, lang, gold_rank, reason, confirmed_reason, notes`. `gold_rank`: rank of
the last gold path in the kept top 20, empty if one is not there. `reason` (code, the first that
applies): `linking failed`, `gold not among the candidates`, `ranked 6-20`, `ranked below 20`.
`confirmed_reason` is written by a person: one of these or `graph lacks the fact`. Script 12 counts
`confirmed_reason` (`rq2_misses`).

### `m1_levels_json`, `m1_links_json`, `m1_errors_json`: `results/m1/*.json` (Member 2)
One JSON object per (model, setting, seed, eval set), e.g.
`{"model": "rgcn", "with_fndds": true, "seed": 0, "eval": "arab_test", "accuracy": {"fat": 0.87, ...}, "macro_f1": {"fat": 0.61, ...}, "n_labels": {"fat": 30, ...}, "class_counts": {"fat": {"low": 4, "medium": 26, "high": 0}, ...}}`.
`eval` is `arab_test`, `arab_cv`, `fndds_test` or `calculator` (D8). Links: MRR, Hits@10
(filtered). Errors: AUC on corruptions, AUC on `triples_labeled`, caught/fixed counts.

### `tables_dir`: `results/tables/` (Member 4, script 12)
One `.md` and one `.csv` per report table. Regenerated from a clean session at gate 3.

### `figures_dir`: `results/figures/` (each figure's owner)
Report figures as PNG (under 300 KB each), made by code from result files, e.g.
`m1_macro_f1.png` (Member 2). Never a photo.

### `ratings`: `results/ratings/traceability_ratings.csv` (Member 4)
`item_id, rater, supported (yes/no/partly), notes`. `item_id` maps back to (system, qid)
only through `ratings_key` (`{data}/ratings/ratings_key.csv`: `item_id, system, qid`, kept
on Drive by Member 4), so raters do not see system names.

### `examples`: `results/examples.md` (Member 1, phase 3)
Three worked examples with their cited paths; one is a failure with its cause.

---

## 9. Objects passed between modules

These are Python objects, not files, but two members meet at them.

**Path** (Member 3's `graph/paths.py` produces; rankers, prompt, scoring consume):
```python
{"path_id": "p_<12 hex>",                   # hash of the joined edge ids
 "edge_ids": ["e_...", "e_..."],             # in order from the linked entity
 "text": "Tabbouleh contains bulgur. Bulgur is in the gluten group.",
 "predicted": False}                         # True if any edge is M1-predicted
```

**Answer** (the answer step returns it; every system writes it):
```python
{"verdict": "contains", "reason": "...", "cited": [1, 3]}
```
The not-medical-advice notice is added by code (demo, report), never by the LLM.

**Recipe line** (`foodkg.data.calc.Line`; script 03b builds them from `arab_recipes` +
`usda_links` + `calc_link_overrides`): `Line(grams=500, sub_recipe="61")` or
`Line(grams=120, ndb=11529)`.

---

## 10. Hand-off calendar

Owners and branches: [ROLES.md](ROLES.md). Gates at 8 pm. What to do when one is late:
[COORDINATION.md §4](COORDINATION.md#4-every-hand-off-and-what-to-do-if-it-is-late).

| When | What | From → to |
|---|---|---|
| Thu Nov 26 | `foodkg.llm` wrapper that returns valid JSON | 4 → everyone |
| Thu Nov 26 | `usda_foods`; FNDDS and ARS downloads | 1, 2 → 1 |
| Thu Nov 26 | LU and book numbers checked (`checked_by`); dish list and split frozen | 3, 1 → everyone |
| Fri Nov 27 | `arab_recipes` (94 book recipes + the 30 LU lists), checked | everyone → 1 |
| Fri Nov 27 | `rules` (to check); `fndds_dishes` + `fndds_excluded` reviewed | 4 → 1; 2 → 1 |
| Sat Nov 28 | linking, path listing and the answer step on the toy graph (skeleton) | 3 → 4 |
| Sat Nov 28, 6 pm | `dev_questions` | 4 → 3, 1 |
| Sat Nov 28 | `calc_values` labels; `allergen_map` | 1 → 2, 4 |
| **Gate 1, Sun Nov 29** | `nodes`, `edges` (graph v0); test sets frozen; skeleton runs | 1 → 2, 3, 4 |
| Mon Nov 30 | `triples_labeled` | 1 → 2 |
| Tue Dec 1 | first `m1_node_embeddings`, `m1_level_predictions`; `passages`; `graph.paths.gold_paths` | 2 → 3, 4; 1 → 4; 3 → 4 |
| Wed Dec 2 | first `edges_repaired` (5-fold runs); stage-1 retriever; `gold_edge_ids` | 2 → 4; 3 → 4; 4 + 1 |
| **Gate 2, Thu Dec 3** | all four systems on the full test set; first results table | 4 → everyone |
| Fri Dec 4 | final M1 outputs (seed 0): embeddings, `edges_repaired`, `m1_level_predictions` | 2 → 3, 4 |
| Sun Dec 6 | final M2 checkpoints (seeds 0–2) in `configs/m2.yaml`; every `m1_*.json` | 3 → 4; 2 → 4 |
| Mon Dec 7 | final runs of every system; 50 blinded answers per system for the ratings | 4 → everyone |
| **Gate 3, Tue Dec 8** | ratings in; every table regenerated from a clean session by the captain (tag `gate3-results`) | everyone; 2 checks 4 |
