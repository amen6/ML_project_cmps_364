# Final validation before building (Wed Nov 25, 2026)

**Verdict: ready to build.** Every data source exists, is open (or, for the book, in our
hands), and gives what the plan needs. The plan's logic holds: no dish is in both splits, no
label can reach a model that is tested on it, and every model still has its baseline. The
validation found **one real weakness** (the 30 test dishes are mostly one class per nutrient)
and **five details** that would have caused silent errors; all are fixed in this commit
(decisions D1–D18 in [DECISIONS.md](DECISIONS.md)). What still needs a person before gate 1
is listed in [section E](#e-what-a-person-still-has-to-do-before-gate-1).

Method: each claim below was checked against the primary page (publisher, USDA, WHO, EU),
the book photos, or by recomputing it. "OK" = confirmed as planned; "Fixed" = the plan or
repo was changed; "Check" = needs a person (section E).

---

## A. Sources

| # | Claim the plan relies on | Evidence | Status |
|---|---|---|---|
| A1 | LU measured total sugar and salt for 30 dishes, means over 5 governorates | F1000Research 2020, 9:1254, Table 3 (30 rows: sugar g, salt g, sodium mg); methods AOAC titrations | OK |
| A2 | LU measured fat and saturated fat for the same 30 dishes | Nutrients 2021;13:2462, Table 1 "total fatty acid mean values in 100 g of edible portions", all 30 dish names match F1000's list | OK (note D6: "fat" = total fatty acids) |
| A3 | LU values are reusable | F1000Research: CC BY 4.0; MDPI Nutrients: CC BY; LU/WHO report: CC BY 4.0 (OSF 10.17605/OSF.IO/KU563) | OK |
| A4 | The printed LU salt column can be used as is | Sodium (mg) = salt × 400 exactly, but the salt column is rounded **down** to one decimal (e.g. Bulgur 468 mg → 1.17 g printed as 1.1) | **Fixed** (D5): use sodium × 2.5. Falafel and malfouf mihshi become **high** salt |
| A5 | LU gives ingredient lists for the test dishes | F1000 Table 1: one list per dish, taken from the literature; no proportions | OK (lists, no grams; conventions in DATA_CONTRACTS §3) |
| A6 | The AUB book gives recipes in grams and per-100 g composition for composite dishes | Photos: Section IVa "Amt. in Grams" (salt in grams too); Section IVb "Composition of recipes, 100 g edible portion", 104 dishes | OK |
| A7 | Among our 4 nutrients, the book gives only fat | IVb columns: water, protein, fat, energy, Ca, Fe, retinol, thiamine, riboflavin, niacin, lysine, S.A.A. | OK (sugars, sat. fat, salt are calculated, D9) |
| A8 | The book's dish values are calculated, not measured | 2nd-edition introduction: computer-aided calculations for recipes and composite dishes | OK (so "train on calculated, test on measured" is accurate) |
| A9 | Book fat and water read correctly | All 104 rows read from the photos; about two thirds cross-checked against the printed energy (protein×4 + fat×9 + carbohydrate×4 ≈ kcal), all agreeing. Oddities noted in the file (row 37 handwritten "3.6"; row 62 protein misprint, not used; rows in curved parts of the page) | OK, **Check** (a person ticks `checked_by`) |
| A10 | FNDDS 2021–2023 is downloadable, open, with fat, saturated fat, total sugars, sodium per 100 g | FDC download page lists "FNDDS 2021-2023 (CSV)"; FNDDS fact sheet lists all four among 65 nutrients; FDC data are CC0 | OK |
| A11 | FNDDS gives each food's ingredients as USDA foods | FDC data dictionary: `input_food.sr_code` (SR/NDB code of the ingredient, survey foods only) and `gram_weight`; FNDDS doc: 1,549 SR Legacy + 163 Foundation Foods ingredient codes; recipe file covers 5,431 food codes | OK (ingredient ids → NDB numbers, D3) |
| A12 | FNDDS size | FNDDS doc: 5,432 items = 4,827 foods + 605 beverages | OK (drop beverages, D16) |
| A13 | FNDDS has codes that are not plain foods | FNDDS doc: "as ingredient" FNDDS codes (37 codes used in 710 foods), single-nutrient codes (58 foods), lower-sodium codes | **Fixed** (D16): expand recursively, drop single-nutrient codes |
| A14 | SR Legacy is final and open | FDC: April 2018 final release, 7,793 foods, CC0; sugars missing for some foods | OK (fill rule D4) |
| A15 | UK cutoffs in `levels.py` are right | UK FoP guide (2016) and NHS: fat 3/17.5, saturates 1.5/5, sugars 5/22.5, salt 0.3/1.5 g per 100 g; "high" means more than | OK (unchanged) |
| A16 | Every condition has a citable guideline | WHO sugars 2015, WHO sodium 2012, WHO SFA/TFA 2023, WHO total fat 2023, ADA Standards of Care 2026 §5, AHA 2021, KDIGO 2024 (sodium < 2 g/day in CKD) | OK (DATASETS §5) |
| A17 | 14 EU allergen groups | Reg. 1169/2011 Annex II | OK; **Fixed** (D11): the "tree nuts" comment wrongly listed pine nuts |
| A18 | Models are usable | Qwen2.5-7B-Instruct: Apache-2.0, Arabic supported; multilingual-e5-small: MIT, 384-d, needs `query: `/`passage: ` | OK |
| A19 | Recipe1M+ is still the plan's large set | Access never granted | **Fixed** (D1): FNDDS |

## B. Plan logic

| # | Check | Result | Status |
|---|---|---|---|
| B1 | Which book dishes are the same as LU test dishes | 20 matches by name and main ingredients (book 12, 14, 21, 23, 29, 30, 35, 43, 51, 52, 54, 63, 68, 70, 72, 78, 84, 88, 90, 95). Bean stew: LU uses white haricot beans → book 51 (navy beans), not 50 (lima) | OK |
| B2 | Near-duplicates that could leak a test dish into training | Book 50 is a white bean stew like the test bean stew; book 22 ("eggplant in oil") is close to LU's eggplant musakaa, but its recipe (read on Nov 25) has no chickpeas | **Fixed** (D7): both kept out of training; neither feeds the calculator |
| B3 | Out-of-scope book entries | 11: four Western pasta dishes, macaroni salad, Harvard beets, "foreign" slaw and cake, and three basic components (white sauce 1, stuffing 61, dough 92), which stay usable as sub-recipes | OK (D7) |
| B4 | Final dish set | 71 training + 30 test = **101 Arab dishes**; test share 29.7% (the plan's 70/30) | OK |
| B5 | Split is consistent everywhere | `tests/test_manual_data.py` checks dish list ↔ split ↔ book decisions ↔ nutrient rows ↔ aliases | OK (tested on every PR) |
| B6 | A test dish's book values can never become labels | Their book rows are `use = calculator_only`; a test fails if a test dish has a `label` book row; `schema.RELATION_SOURCES` blocks a dish level from the wrong source | OK |
| B7 | Training labels can be computed for all 4 nutrients | fat printed; the other 3 from grams × USDA with the book's water for the cooked weight (dry matter is conserved); 5% missing-value rule; fat check against the book | OK (D9; implemented and tested in `foodkg/data/calc.py`) |
| B8 | The calculator fixes do not hide extraction errors from M1 | Calculator-only link overrides never touch graph edges | OK (D10, LEAKAGE rule 18) |
| B9 | FNDDS cannot leak a test dish | Any FNDDS food whose description contains an alias of any Arab dish is dropped and logged | OK (D16, rule 15) |
| B10 | CV runs and M2 | CV folds now split only the 71 training dishes, so no M1 run ever sees a test dish's level; M2 still takes the main model's embeddings only | OK (D15) |
| B11 | Ingredient ids join all sources | NDB number is in FNDDS (`sr_code`), SR Legacy and Foundation Foods; FDC ids are not in FNDDS ingredient rows | **Fixed** (D3: `ing:<ndb>`) |
| B12 | Every trained model keeps its baseline | M1: most-frequent, MLP, DistMult alone, Arab-only, calculator; M2: BM25, untrained encoder, stage 1 only | OK (unchanged) |
| B13 | Timeline | Original gate 1 (Tue Nov 24) passed before the data plan was final; submission is Mon Dec 14 | **Fixed** (D13): gates Sun Nov 29, Thu Dec 3, Tue Dec 8 |

## C. The test set and what it can measure

Levels of the 30 test dishes (UK cutoffs, salt from sodium):

| Nutrient | low | medium | high | Majority class gets |
|---|---|---|---|---|
| fat | 4 | 26 | 0 | 87% |
| saturated fat | 6 | 24 | 0 | 80% |
| sugars | 30 | 0 | 0 | 100% |
| salt | 0 | 27 | 3 | 90% |

A model that always answers the most common level scores **89% accuracy** (107 of 120
labels). Savoury Lebanese dishes really are mostly "medium", so this is a property of the
domain, not an error, but it means accuracy alone would make every model look good. Only 13
labels are minority classes (4 low fat, 6 low saturated fat, 3 high salt), and none is "high"
fat or saturated fat. Consequences, all adopted (D8, D14):

1. Every level table reports **macro-F1 and accuracy next to the most-frequent baseline**;
   sugars on the Arab test set is reported as single-class (accuracy only).
2. Two more level evaluations give statistical power: **5-fold CV over the 71 training dishes**
   (more varied: fat is 10 low / 51 medium / 10 high there; labels are calculated, so it is a
   secondary result) and the **10% FNDDS hold-out** (hundreds of foods, all classes). The
   30 measured dishes stay the main RQ1 result.
3. Test questions: include all 13 minority-class (dish, nutrient) pairs among the level
   questions, and aim for no verdict above 60% within a question type (`eval.yaml`).
4. Suitability verdicts depend on the rule table: if rules fire only on "high", nearly every
   test-dish suitability answer is "fine". Member 4 decides the medium-level rules on
   purpose before gate 1, quoting the guideline for each.

Two findings worth a sentence in the report: the 1970 book's *calculated* fat level matches
the 2020 *measured* level for **16 of the 20** shared dishes (hummus, fattoush, batata mihshi
and shawarma differ; the book's hummus has 19.7 g fat, the lab's 6.4 g); and the calculator
baseline will show how much of the gap comes from recipes changing over 50 years.

## D. Fit to the instructor's project description

| The description asks | We do |
|---|---|
| a food and health knowledge graph | 5 node types, 6 relations; 101 Arab dishes plus FNDDS foods |
| LLMs extract entities and relations from recipes, food composition tables and dietary guidelines | LLM extraction of ingredients from book recipes and LU lists (script 03); a vision LLM transcribes the book and LU tables, a person checks every number; the LLM drafts each rule from guideline text with its quote |
| a focus on dishes from the Arab world | Lebanese and Levantine dishes, Arabic names and questions |
| methods to detect and correct extraction errors | M1's out-of-fold triple scores, repair and `may_contain`; tested on corruptions and 200 hand-labeled triples |
| QA in which an LLM retrieves and reasons over graph paths, traceable to explicit facts | M2 ranks candidate paths, the LLM answers from the top 5 and cites edge ids; automatic + human traceability check |
| compare with a plain LLM and standard text retrieval: accuracy, consistency, explanations | LLM only, text RAG, untrained graph RAG, ours; accuracy, consistency (30 × 3 rewordings), traceability |
| may explore personalisation (conditions, allergies, culture) | 5 conditions, 14 allergen groups, Arabic questions |

The deep learning content the course needs is the two trained models with baselines,
ablations, three seeds and confidence intervals: unchanged by the data switch.

## E. What a person still has to do before gate 1

Done since the first version of this page: dish 22 settled (no chickpeas, D7); every Arabic
dish name taken from the book's glossary (D21); the submission date (Mon Dec 14) and the
calendar (D13, D26); the work split and the owners (D19, D22); a playbook per person
(docs/members/), the git and coordination guides, and AGENTS.md for AI agents.

| Item | Who | Why |
|---|---|---|
| Check every number in `arab_dish_nutrients.csv` against its source and fill `checked_by` (LU rows: Moussa; book rows: Jad) | Moussa, Jad | numbers were read by Claude; the plan requires a human check |
| Verify the two flagged LU rows (musakaa and riz bi lahmeh have identical fat/SFA in our lookup) | Moussa | possible copy error |
| Transcribe and check the 94 book recipes (a quarter each) | everyone | the calculator labels and the Arab graph need them |
| Create the Google Drive `P12-data` folder and share it (D20) | Jad | Colab cannot mount OneDrive |
| Hide the test files in every clone (`tools/hide_test_set.sh`, D25) | Jad, Moussa | LEAKAGE rule 20 |
| Ask the instructor what is handed in, and confirm the data switch and the deep learning scope (O1, O2) | Jad | |
| Repository settings (merge commits on, auto-delete off, D23) and `tools/setup_github.sh` once | Amen | see `docs/GITHUB_SETUP.md` |
