# Datasets: every source we use, where it comes from, and what we take from it

Checked against the primary pages on **Wed Nov 25, 2026** (evidence and findings in
[VALIDATION.md](VALIDATION.md)). File formats are in [DATA_CONTRACTS.md](DATA_CONTRACTS.md);
decisions behind this list are D1–D18 in [DECISIONS.md](DECISIONS.md).

| # | Source | Role in the project | Licence | Size we use |
|---|---|---|---|---|
| 1 | Lebanese University (LU) lab measurements, Hoteit et al. | **gold labels of the 30 test dishes** + their ingredient lists | CC BY 4.0 | 30 dishes × 4 nutrients |
| 2 | AUB book *Food Composition Tables for Use in the Middle East* (1970) | **training Arab dishes**: recipes in grams, fat and water per 100 g | © AUB; we store numbers and ingredient names only | 104 dishes, 71 used for training |
| 3 | USDA FNDDS 2021–2023 | **M1's large labeled set** (replaces Recipe1M+) | public domain (CC0) | up to 4,827 foods |
| 4 | USDA SR Legacy (+ FNDDS ingredient values) | ingredient vocabulary and per-100 g values | public domain (CC0) | 7,793 foods |
| 5 | Dietary guidelines (WHO, ADA, AHA, KDIGO) and the UK label criteria | the rule table and the level cutoffs | quoted with citation | a few dozen rules |
| 6 | EU Regulation 1169/2011, Annex II | the 14 allergen groups | EU law | 14 groups |
| 7 | Models: Qwen2.5-7B-Instruct, multilingual-e5-small | answer LLM; M2 encoder and node features | Apache-2.0; MIT | — |

Plain-language version of the plan: **train on calculated labels, test on measured ones.**
M1 learns from thousands of USDA foods whose levels USDA calculated from recipes, plus 71 Arab
dishes whose levels we calculate from the AUB book's recipes; it is then tested on 30 Arab
dishes that a lab actually measured.

---

## 1. Lebanese University measurements (test dishes)

Samples of 30 traditional dishes bought from central kitchens in five governorates (Beirut,
Mount Lebanon, Bekaa, Tripoli, Saida; 500 g per sample) and analysed in a lab. Three open
publications from the same programme (Lebanese University with WHO):

| Publication | What we take | Link |
|---|---|---|
| Hoteit M, Zoghbi E, Al Iskandarani M, et al. *Nutritional value of the Middle Eastern diet: analysis of total sugar, salt, and iron in Lebanese traditional dishes.* F1000Research 2020, 9:1254 (version 1, CC BY 4.0). doi:10.12688/f1000research.26278.1 | **Table 3**: mean total sugar (g) and **sodium (mg)** per 100 g for the 30 dishes. **Table 1**: each dish's ingredient list (from the literature; the kitchens did not give proportions) | https://f1000research.com/articles/9-1254 |
| Hoteit M, Zoghbi E, Rady A, Shankiti I, Al-Jawaldeh A. *Fatty Acids Quality in Middle Eastern Traditional Dishes, Arabic Sweets and Market Foods Frequently Consumed in Lebanon.* Nutrients 2021;13(7):2462 (CC BY). doi:10.3390/nu13072462 | **Table 1**: mean fat (total fatty acids) and saturated fat (g per 100 g edible portion) for the same 30 dishes | https://www.mdpi.com/2072-6643/13/7/2462 |
| Lebanese University / WHO. *Food Composition Data: Traditional Dishes, Arabic Sweets and Market Foods* (2021, CC BY 4.0). doi:10.17605/OSF.IO/KU563 | cross-check only: Table 8 (mean sugar, salt), Table 12 (mean fat, saturated fat); Tables 1–5 and 9 give per-governorate values | https://ul.edu.lb/files/ann/20211215-ULFPH-RePa-Version-Eng.pdf |

**Methods (as the papers describe them).** Total sugar: alcohol extraction, sucrose
inversion, Fehling titration (AOAC 906.03 / 930.36 / 975.15). Salt: ashing, chloride by silver
nitrate titration, NaCl = chloride × 1.65; sodium derived from it. Fat: Röse–Gottlieb /
Soxhlet extraction and gas chromatography of the fatty acids.

**How we use the numbers** (all in `data/manual/arab_dish_nutrients.csv`, source `lu`):
- Salt = **sodium (mg) × 2.5 / 1000**, not the printed salt column, which is rounded down
  to one decimal (D5). It matters: falafel (620 mg) and malfouf mihshi (625.6 mg) are 1.55 and
  1.56 g salt (high), while the printed column says 1.5 (medium).
- Fat = Table 1 "Fat", which the paper treats as total fatty acids. Total fatty acids are a
  little lower than total fat (roughly 90–95% of it); no test dish is close enough to a fat
  cutoff for this to change its level (D6).
- The 30 dish names are spelled differently in the two papers ("Tabboule" / "Tabboula");
  `arab_dishes.csv` (`lu_name`) and `aliases.csv` keep both spellings.

**Known limits** (write them in the report): one mean per dish over five kitchens; the
ingredient lists are generic recipes, not the kitchens' own; the samples are restaurant food,
not home cooking; the Arabic-sweets data in the same programme measured fat only, so we do not
use it (D8 notes why the test set is not extended).

## 2. The AUB book (training dishes)

P. L. Pellett and S. Shadarevian, *Food Composition: Tables for Use in the Middle East*,
2nd edition, American University of Beirut, 1970 (first edition: AUB Publication No. 20, 1963).
Borrowed from the AUB library; photographed by Jad (photos on Drive, `book_photos_dir`).

- **Section IVa, Recipes:** 104 composite dishes, each ingredient **in grams** ("Amt. in
  Grams"), some lines naming another recipe (e.g. "Basic stuffing", "White sauce").
- **Section IVb, Composition of Recipes, 100 g edible portion:** water, protein, fat, energy,
  calcium, iron, vitamins, lysine, sulphur amino acids. Among our four nutrients **only fat**.
- The second edition's introduction says the composite-dish values were produced by
  computer-aided calculation from the recipes: the book's fat is itself a *calculated* value.

**How we use it:** `book_dishes.csv` lists all 104 dishes with a decision (71 training, 20
recipes of test dishes, 11 out of scope, 2 possible duplicates of test dishes). For the 71
training dishes, fat = the book's fat (source `aub`); saturated fat, sugars and salt = our
calculator on the book's grams with USDA values and the book's water for the cooked weight
(source `calc`, `foodkg/data/calc.py`, D9). The 20 test-dish recipes feed only the calculator
baseline. Water and fat of all 104 rows were read from the photos on Nov 25; about two thirds of the
rows were also cross-checked against the printed energy (protein × 4 + fat × 9 + carbohydrate
× 4 ≈ printed kcal), and all of those agree. A member still checks every number (`checked_by`).

**Copyright:** the book is copyrighted. We keep numbers, dish names and ingredient names with
grams (facts), never photos or the method text, in git; the typed recipes stay on Drive (R10).

## 3. USDA FNDDS 2021–2023 (M1's large labeled set)

The USDA Food and Nutrient Database for Dietary Studies, used to process What We Eat in
America, NHANES August 2021–August 2023. **5,432 foods and beverages (4,827 foods, 605
beverages)**; every food has values per 100 g for 65 nutrients, including total fat,
saturated fatty acids, total sugars and sodium, and a recipe: a list of ingredient codes with
gram weights. Ingredient codes are NDB numbers of SR Legacy foods (1,549) and Foundation Foods
(163), plus FNDDS codes used only in recipes (expanded recursively), single-nutrient codes
(dropped) and lower-sodium codes.

| What | Where |
|---|---|
| Download (CSV, Oct 2024 release of FNDDS 2021–2023) | https://fdc.nal.usda.gov/download-datasets → "FNDDS 2021-2023 (CSV)" |
| Field definitions (`input_food.sr_code` = ingredient code, `gram_weight` = grams; `survey_fndds_food.food_code`) | https://fdc.nal.usda.gov/portal-data/external/dataDictionary |
| Documentation (counts, ingredient codes, recipe calculation) | https://www.ars.usda.gov/ARSUserFiles/80400530/pdf/fndds/2021_2023_FNDDS_Doc.pdf |
| ARS release page (Excel files incl. "Ingredient Nutrient Values") | https://www.ars.usda.gov/fsrg/fndds |
| Citation | U.S. Department of Agriculture, Agricultural Research Service. FoodData Central. fdc.nal.usda.gov (cite with the access date) |

**Licence:** FoodData Central data are public domain, published under CC0 1.0; USDA asks
users to cite FoodData Central as the source.

**How we use it (script 02):** levels from the food's own values through `levels.level_of`;
ingredients from `input_food.sr_code`; drop beverages (the cutoffs we use are for foods),
foods with fewer than 2 ingredients after expansion, and any food that *is* an Arab dish
(alias match, LEAKAGE rule 15); split 80/10/10 into train / validation / a held-out test.
M1 sees only which ingredients a food has, never the grams or the food's values (rule 10).

**Why it replaces Recipe1M+ (D1):** it gives the same thing M1 needs (dishes as ingredient
lists, each ingredient a USDA food, levels per 100 g computed from a recipe), is free to
download today, and is better documented. It is smaller (thousands of foods, not 50,637
recipes), which is plenty for a 2-layer GNN and trains in minutes on a T4.

## 4. USDA SR Legacy (ingredient values)

The final release of the USDA National Nutrient Database for Standard Reference (April 2018,
7,793 foods, never updated again), part of FoodData Central (CC0). Each food has an FDC id and
an NDB number. Download: https://fdc.nal.usda.gov/download-datasets → "SR Legacy April 2018 (CSV)".

**How we use it (script 01):** `usda_foods.csv`, one row per NDB number, values per 100 g.
SR Legacy first; ingredient codes that FNDDS uses but SR Legacy lacks, and SR cells left
empty (often sugars), are filled from FNDDS's own ingredient values (D4). Used for USDA
linking (any of the 7,793 foods), node features, ingredient levels and the calculator.

Select nutrients by their SR number (`foodkg/data/usda.py`): fat 204, saturated fat 606,
total sugars 269, sodium 307, water 255.

## 5. Dietary guidelines for the rule table

The rule table (`rules.csv`) maps a level to a verdict for a condition. The LLM drafts each
rule from the guideline text and keeps the sentence it used as `quote`; a person checks it.

| Condition | Guideline (what it says, in short) | Link |
|---|---|---|
| all | UK front-of-pack criteria per 100 g of food (our level cutoffs) | https://assets.publishing.service.gov.uk/media/5a80cd03ed915d74e33fc7c5/FoP_Nutrition_labelling_UK_guidance.pdf |
| all | NHS: red = high, have these foods less often and in small amounts; amber = OK most of the time | https://www.nhs.uk/live-well/eat-well/food-guidelines-and-food-labels/how-to-read-food-labels/ |
| diabetes, overweight | WHO sugars guideline (2015): free sugars below 10% of energy, ideally below 5% | https://www.ncbi.nlm.nih.gov/books/NBK285538/ |
| diabetes | ADA Standards of Care in Diabetes 2026, section 5 (nutrition therapy) | https://pmc.ncbi.nlm.nih.gov/articles/PMC12690188 |
| high blood pressure | WHO sodium guideline (2012): below 2 g sodium (5 g salt) a day | https://www.ncbi.nlm.nih.gov/books/NBK133290 |
| heart disease | WHO saturated and trans fatty acid guideline (2023): saturated fat at most 10% of energy | https://www.who.int/publications/i/item/9789240073630 |
| heart disease | AHA 2021 Dietary Guidance: little or no salt, minimize added sugars, liquid plant oils over tropical oils | https://pubmed.ncbi.nlm.nih.gov/34724806/ |
| overweight | WHO total fat guideline (2023): total fat at most 30% of energy | https://www.ncbi.nlm.nih.gov/books/NBK594749 |
| kidney disease | KDIGO 2024 CKD guideline: sodium below 2 g a day | https://kdigo.org/wp-content/uploads/2024/03/KDIGO-2024-CKD-Guideline.pdf |
| all (summary) | WHO healthy diet fact sheet | https://www.who.int/news-room/fact-sheets/detail/healthy-diet |

Guidelines speak per day, our levels per 100 g: the rule table is our documented bridge
between them, not a medical claim. Keep each `quote` short (one sentence).

## 6. Allergen groups

The 14 groups of Regulation (EU) No 1169/2011, Annex II:
https://www.legislation.gov.uk/eur/2011/1169/annex/II (also listed by the UK Food Standards
Agency). "Nuts" there means exactly eight nuts (almond, hazelnut, walnut, cashew, pecan,
Brazil nut, pistachio, macadamia): **pine nuts, common in Arab dishes, are not in the group**
(D11). Sulphites and lupin cannot be seen in ingredient lists, so no test question asks
about them (D12).

## 7. Models

| Model | Use | Licence | Notes |
|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | the answer LLM, extraction, drafting | Apache-2.0 | 4-bit on a free Colab T4; supports Arabic |
| `intfloat/multilingual-e5-small` | M2's encoder; node name features | MIT | 384 dimensions; inputs start with `query: ` / `passage: `; 100 languages incl. Arabic |

## 8. Sources we dropped, and why

| Source | Why not |
|---|---|
| Recipe1M+ (50,637 recipes with nutrition labels) | access requests went unanswered; FNDDS gives the same kind of labels openly (D1). If access ever arrives, it is an optional extra after gate 3, never needed for the grade |
| RecipeNLG | no nutrient labels |
| FAO food composition tables | no composite-dish values for our four nutrients beyond what the AUB book and LU give |
| Gulf (Bahrain, Saudi) dish tables | not reliably accessible; LU gives measured values for the dishes we test |
| LU Arabic-sweets data | fat and saturated fat only (no sugars, no salt) and no ingredient lists; would add partial labels late in the project (D8) |
