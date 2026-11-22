# Data contracts: every file, its owner, its format, and who reads it

Four people build four parts that meet only through files. This page is the agreement on
what each file looks like. **If you produce a file, it must match this page. If you change
a format, update this page in the same pull request and tell the people who read it.**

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
- `{data}` = the shared Drive folder `P12-data` (large, licensed or generated files; never in git).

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
| Dish id | `dish:arab:<slug>` (slug: lowercase `a-z0-9_`, e.g. `dish:arab:kibbeh_bil_saniyeh`) or `dish:r1m:<recipe id>` | `foodkg.schema.dish_id` |
| Ingredient id | `ing:<fdc_id>`: the USDA FoodData Central id of the **SR Legacy** food | `foodkg.schema.ing_id` |
| Level id | `level:<nutrient>:<low/medium/high>`, nutrient in `fat, saturated_fat, sugars, salt` | `foodkg.schema.level_id` |
| Allergen id | `allergen:<name>`, one of the 14 EU groups in `schema.ALLERGENS` | `foodkg.schema.allergen_id` |
| Condition id | `cond:<name>`: `diabetes, high_blood_pressure, heart_disease, overweight, kidney_disease` | `foodkg.schema.cond_id` |
| Edge id | `e_` + 12 hex characters from `schema.edge_id(head, relation, tail, source)`. Never changes once gate 1 has passed | `foodkg.schema.edge_id` |
| Levels | per 100 g, UK traffic-light cutoffs; salt = sodium × 2.5 | `foodkg.levels` |
| Verdicts | `low/medium/high`, `contains/may contain/does not contain`, `fine/limit/avoid`, two-constraint `"<suitability> \| <allergen>"`, and `I don't know` | `foodkg.verdict` |
| Missing value | **empty cell**, never `0`. `0` means "measured, zero" | everywhere |
| Text encoding | UTF-8 everywhere (Arabic must survive). CSV with a header row; JSONL = one JSON object per line | everywhere |
| Language codes | `en`, `ar`, `translit` (Arabic name in Latin letters, e.g. *mjaddara*) | everywhere |

---

## 1. Hand-made inputs (`{repo}/data/manual/`)

Small, typed by people, reviewed in pull requests. Header-only templates are already in the
folder. Details and examples: [`data/manual/README.md`](../data/manual/README.md).

### `arab_dishes`: `data/manual/arab_dishes.csv` (Member 1, Thu Nov 19)
One row per Arab dish (~100). This list fixes the scope.

| Column | Example | Notes |
|---|---|---|
| dish_slug | `tabbouleh` | becomes `dish:arab:tabbouleh` |
| name_en | `Tabbouleh` | |
| name_ar | `تبولة` | |
| source | `aub` | where its nutrient values come from: `aub` or `fao` |
| source_ref | `AUB p. 112` | page or table id |
| recipe_source | `aub_book` | `aub_book` first; another cookbook or site only if the book lacks it |
| recipe_ref | `AUB p. 112` | page or URL |
| notes | | |

### `arab_dish_nutrients`: `data/manual/arab_dish_nutrients.csv` (Member 1, week 1)
One row per dish and source. A second member checks every number against the photo.

| Column | Example | Notes |
|---|---|---|
| dish_slug | `tabbouleh` | |
| source / source_ref | `aub` / `AUB table 4, p. 80` | |
| basis_in_source | `per_portion` | `per_100g` or `per_portion`: how the book prints it |
| portion_g | `150` | needed only when the basis is per portion |
| fat_g_100g, saturated_fat_g_100g, sugars_g_100g | `7.1` | grams **per 100 g**, after conversion. Empty = not reported |
| sodium_mg_100g | `420` | **milligrams** of sodium per 100 g; code turns it into salt in grams |
| entered_by / checked_by | `M1` / `M3` | the checker compares against the photo |

### `allergen_map`: `data/manual/allergen_map.csv` (Member 1, Fri Nov 20)
Every ingredient any Arab dish uses appears **at least once**, so "checked, no allergen" is
recorded, not guessed.

| Column | Example | Notes |
|---|---|---|
| fdc_id | `<fdc id of tahini>` | SR Legacy id |
| usda_description | `Seeds, sesame butter, tahini, ...` | for humans reading the file |
| allergen | `sesame` | one of `schema.ALLERGENS`, or `none` |
| notes | | |

One row per (ingredient, allergen) pair; an ingredient in two groups has two rows.

### `aliases`: `data/manual/aliases.csv` (Member 3, week 1)
At least 3 aliases per dish (English, Arabic, transliterations), plus conditions and allergens.

| Column | Example |
|---|---|
| node_id | `dish:arab:tabbouleh`, `cond:diabetes`, `allergen:sesame` |
| alias | `tabouli`, `تبولة`, `diabetic`, `سكري`, `sesame`, `سمسم` |
| lang | `en`, `ar` or `translit` |

### `rules`: `data/manual/rules.csv` (Member 4, Fri Nov 20; Member 1 checks it)
A few dozen rules from WHO, diabetes and heart-health guidelines. Every rule carries its quote.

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
(worst rule wins; "I don't know" when a needed level is missing).

### `split`: `data/manual/split.json` (Member 1, Thu Nov 19; frozen at gate 1)
```json
{"seed": 42, "method": "random 70/30 over arab_dishes.csv",
 "train": ["tabbouleh", "..."], "test": ["kibbeh", "..."]}
```
Slugs, not full ids. The 30% `test` dishes are the only dishes test questions ask about,
and they never appear in any training data. See [LEAKAGE.md](LEAKAGE.md).

---

## 2. Test sets (`{repo}/data/test/`, frozen at `gate1-data`)

Written by people from the **sources** (tables, rule table, recipe text read by hand),
never from our graph. After the tag `gate1-data`, changes need the whole team's agreement
and a note in the report. Details: [`data/test/README.md`](../data/test/README.md).

### `test_questions`: `data/test/questions.jsonl` (Member 4) — test set 1
~200 lines: ~50 each of `level`, `allergen`, `suitability`, `two_constraint`; ~50 in Arabic.
```json
{"qid": "q001", "question": "Is tabbouleh high in fat?", "lang": "en", "type": "level",
 "dish": "dish:arab:tabbouleh", "nutrient": "fat", "condition": null, "allergen": null,
 "reference_verdict": "medium", "reference_reason": "7.1 g fat per 100 g (AUB p. 112)",
 "reference_source": "AUB p. 112", "gold_edge_ids": [], "missing": false}
```
- `gold_edge_ids` and `missing` are filled in week 2 (Members 1 and 4). `missing: true` = the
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
20 questions the graph cannot answer (a dish not in it, a nutrient the tables lack). Same
fields as `questions.jsonl`, `"reference_verdict": "I don't know"`.

### `triples_labeled`: `data/test/triples_labeled.csv` (Member 1, week 2) — test set 2
200 random LLM-extracted `contains` triples, labeled against the recipe text and the
evidence quote **after extraction is frozen**. Member 1 does not train M1, so no one
labels data for their own model.

| Column | Example |
|---|---|
| edge_id | `e_0992c9e25c62` |
| head / tail | `dish:arab:tabbouleh` / `ing:<fdc_id>` |
| mention / evidence | `fine bulgur` / `1/2 cup fine bulgur` |
| label | `correct` or `wrong` |
| error_type | `missed`, `wrong_usda_match`, `not_an_ingredient`, `other`, or empty |
| labeler / notes | `M1` / |

### `blind_answers`: `data/test/blind_answers_member1.csv` (Member 1, week 2)
Member 1 answers 40 test questions picked by Member 4, without seeing the references.
Columns: `qid, verdict, reason`. Member 4 reports the agreement and logs any reference fixed.

---

## 3. Raw downloads (`{data}/raw/`)

Never edited by hand. Licensed data (Recipe1M+, RecipeNLG) and book photos stay here,
never in git.

| Name | What | Owner |
|---|---|---|
| `raw_dir` | the folder itself | Member 2 |
| `usda_raw_dir` | USDA FoodData Central **SR Legacy** CSV download, unzipped | Member 2, day 0 |
| `recipe1m_raw_dir` | Recipe1M+ files incl. the nutrition file with `fsa_lights_per100g` | Member 2 |
| `recipenlg_raw_dir` | RecipeNLG (stand-in only, until Recipe1M+ access arrives) | Member 2 |
| `book_photos_dir` | photos of the AUB/FAO table and recipe pages | Member 1 |
| `arab_recipes` | typed Arab recipes, one row per dish (columns below) | everyone types, Member 1 owns |

`arab_recipes` (`raw/arab_recipes.csv`, typed in a shared Google Sheet then exported):
`dish_slug, recipe_source, recipe_ref, language, ingredients_text, method_text, typed_by`.
Kept on Drive rather than in git because it is the book's text.

---

## 4. Processed files (`{data}/processed/`)

### `usda_foods`: `processed/usda_foods.csv` (Member 2, script 01, early week 1)
One row per SR Legacy food: `fdc_id, description, food_category, fat, saturated_fat, sugars,
sodium_mg, salt` (grams per 100 g, except `sodium_mg`). Member 1's USDA linking reads it.

### `r1m_dishes`: `processed/r1m_dishes.parquet` (Member 2, script 02)
One row per Recipe1M+ recipe: `recipe_id, title, fdc_ids (list of int), n_unmatched,
fat_level, saturated_fat_level, sugars_level, salt_level`.
**Never** add per-ingredient weights or nutrient values: they would let M1 compute the label.

### `arab_extracted`: `processed/arab_extracted.jsonl` (Member 1, script 03)
One line per recipe:
```json
{"dish_slug": "tabbouleh", "recipe_ref": "AUB p. 112", "prompt_version": "v2",
 "ingredients": [{"mention": "fine bulgur", "quantity": 0.5, "unit": "cup",
                  "grams": null, "evidence": "1/2 cup fine bulgur"}]}
```
Frozen after week 1: no fixing triples by hand (M1 is evaluated on catching these errors).

### `usda_links`: `processed/usda_links.csv` (Member 1, script 03)
`dish_slug, mention, candidates (JSON list of 5 fdc_ids), fdc_id, usda_description,
link_score, method` (`exact`, `fuzzy+embedding+llm`).

### `passages`: `processed/passages.jsonl` (Member 1, week 2) — text RAG input
One passage per recipe, per table row (written as a sentence), per rule (its guideline
sentence), plus the 4 level-cutoff sentences (`foodkg.levels.cutoff_sentences()`).
```json
{"passage_id": "p_tbl_tabbouleh", "kind": "table_row", "dish": "dish:arab:tabbouleh",
 "text": "Tabbouleh has 7.1 g fat, 1.0 g saturated fat ... per 100 g.",
 "source": "aub", "source_ref": "AUB p. 112"}
```
`kind` is `recipe`, `table_row`, `rule` or `cutoff`. Test dishes ARE included (the graph
includes their facts too), so text RAG and graph RAG see the same information.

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
| source | `recipe1m, aub, fao, usda, llm, manual, m1` |
| source_ref | page, recipe id, USDA id, `rules.csv r07`, or `m1 seed0` |
| confidence | 1.0 for tables/manual; LLM link score or M1 score otherwise |
| status | `extracted` (LLM, unchecked), `verified` (table, USDA, manual, Recipe1M+), `predicted` (M1), `removed` (M1 repair) |
| evidence | the quote, for LLM edges |
| split | `train` / `test` for edges of Arab dishes; empty otherwise |

| Relation | Head → tail | Source | In M1's graph? |
|---|---|---|---|
| `contains` | dish → ingredient | `recipe1m`, `llm` | yes (and the link-prediction target) |
| `has_level` | ingredient → level | `usda` | yes |
| `in_group` | ingredient → allergen | `manual` | yes |
| `has_level` | dish → level | `recipe1m`, `aub`, `fao` | **no: it is the label M1 predicts** |
| `limit_for`, `avoid_for` | level → condition | `manual` (rules.csv) | no: for answering only |
| `may_contain` | dish → ingredient | `m1` | no: shown as predicted |

`foodkg.schema.in_gnn_graph(head, relation)` encodes the last column; use it, don't re-type it.

### `node_features`: `graph/node_features.pt` (Member 2, script 05)
`torch.save({"node_ids": [...], "x": FloatTensor[N, 384], "usda": FloatTensor[N, 4],
"encoder": "intfloat/multilingual-e5-small"})`. `usda` is log1p-scaled, zeros for non-ingredients.

### `m1_triple_scores`: `graph/m1_triple_scores.csv` (Member 2, script 07)
`edge_id, fold, score`: one row per LLM-extracted `contains` triple, scored by the CV model
that did **not** train on it.

### `m1_level_predictions`: `graph/m1_level_predictions.csv` (Member 2, script 07)
`dish, nutrient, predicted_level, p_low, p_medium, p_high, model` where `model` is
`main_seed0` (used by the system and its "predicted levels" ablation) or `cv_fold<k>` (used
only for the cross-validated RQ1 numbers).

### `edges_repaired`: `graph/edges_repaired.csv` (Member 2, script 07)
Same columns as `edges`. Rows are never deleted: bad triples get `status=removed`; M1's
replacement and `may_contain` edges are added with `source=m1, status=predicted`.
Systems answer from rows whose status is not `removed`.

---

## 6. Checkpoints (`{data}/artifacts/`)

| Name | What | Notes |
|---|---|---|
| `m1_dir` | `artifacts/m1/seed{seed}/` | the main 70/30 M1 model |
| `m1_model` | `.../model.pt` | `{"state_dict", "config", "epoch", "optimizer"}` so `--resume` works |
| `m1_node_embeddings` | `.../node_embeddings.pt` | `{"node_ids": [...], "emb": FloatTensor[N, hidden]}`; **the only M1 embeddings M2 may use** |
| `m1_cv_dir` | `artifacts/m1/cv/fold{fold}/` | the 5 CV runs; they saw test-dish levels in 4 of 5 folds, so never feed them to M2 |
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
{"qid": "g00042", "question": "هل التبولة مناسبة لمرضى السكري؟", "lang": "ar",
 "type": "suitability", "template_id": "suit_03", "dish": "dish:arab:tabbouleh",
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
`_unanswerable` for those test sets). One line per question:
```json
{"qid": "q001", "system": "ours", "seed": 0, "verdict": "medium",
 "reason": "Tabbouleh has medium fat [1].", "cited": [1],
 "facts": [{"n": 1, "edge_ids": ["e_..."], "text": "Tabbouleh has fat: medium.", "predicted": false}],
 "raw_output": "{...}", "parse_ok": true}
```

### `retrieval_run`: `results/runs/retrieval_{variant}_seed{seed}.jsonl` (Member 3, script 10)
`variant` in `bm25, untrained, stage1, stage2`. One line per question:
`{"qid", "variant", "seed", "ranked": [{"edge_ids": [...], "score": 0.83}], "gold_paths": [...]}`
(top 20 kept, Recall@5 uses the top 5).

### `m1_levels_json`, `m1_links_json`, `m1_errors_json`: `results/m1/*.json` (Member 2)
One JSON object per (model, setting, seed), e.g.
`{"model": "rgcn", "with_recipe1m": true, "seed": 0, "eval": "heldout", "macro_f1": {"fat": 0.61, ...}, "n_labels": {"fat": 30, ...}}`.
Links: MRR, Hits@10 (filtered). Errors: AUC on corruptions, AUC on `triples_labeled`, caught/fixed counts.

### `tables_dir`: `results/tables/` (Member 4, script 12)
One `.md` and one `.csv` per report table. Regenerated from a clean session at gate 3.

### `ratings`: `results/ratings/traceability_ratings.csv` (Member 4)
`item_id, rater, supported (yes/no/partly), notes`. `item_id` maps back to (system, qid)
only through a key file kept by Member 4, so raters do not see system names.

### `examples`: `results/examples.md` (Member 1, week 3)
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

---

## 10. Hand-off calendar

| When | What | From → to |
|---|---|---|
| Day 0 | `foodkg.llm` wrapper that returns valid JSON | 3 → everyone |
| Early week 1 | `usda_foods` | 2 → 1 |
| Thu Nov 19 | `arab_dishes`, `split` (test list) | 1 → 4, 3 |
| Thu Nov 19 | nutrient counts per dish (chat) | 1 → everyone |
| Fri Nov 20 | `rules` (to check) | 4 → 1 |
| Mon Nov 23 | walking skeleton (10 dishes end to end) | 3 + 4 → everyone |
| Gate 1, Tue Nov 24 | `edges`, `nodes` (graph v0); test sets frozen | 1 → 2, 3 |
| Week 2 | grams per ingredient (`arab_extracted`) | 1 → 2 |
| Week 2 | `triples_labeled`, `passages` | 1 → 2, 3 |
| Week 2 | 40 blind questions | 4 → 1 |
| Fri Nov 27 | first `m1_node_embeddings` | 2 → 3 |
| Gate 2, Tue Dec 1 | first `edges_repaired`, `m1_level_predictions`; retriever + answer step | 2, 3 → 4 |
| Gate 3, Tue Dec 8 | final repaired graph, predicted levels (seed 0); final M2 checkpoints in `configs/m2.yaml` | 2, 3 → 4 |
