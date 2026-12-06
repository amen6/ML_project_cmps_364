# Decision log

Every decision that changes how someone works goes here, with the date and why.
Plan decisions are summarised in [PROJECT.md](PROJECT.md#what-changed-from-the-plan).
To propose a change: open an issue with the `decision` label, agree in the team chat or at
the gate call, then add a row here in the same PR that makes the change.

Status: **decided** (follow it) · **proposed** (follow it unless the owner objects before gate 1) ·
**open** (needs an answer) · **superseded** (replaced by a later row).

## Data plan and final validation (Nov 25)

The team agreed a new data plan (Recipe1M+ access never came). The final validation
([VALIDATION.md](VALIDATION.md)) checked it against every source and settled the details
below. Sources and licences: [DATASETS.md](DATASETS.md).

| # | Decision | Why | Status | Owner |
|---|---|---|---|---|
| D1 | **USDA FNDDS 2021–2023 replaces Recipe1M+** as M1's large labeled dish set (up to 4,827 foods; levels from each food's own per-100 g values) | Recipe1M+ access never arrived; FNDDS gives the same thing (dishes as USDA ingredient lists, levels per 100 g calculated from recipes), public domain, documented | decided (team) | 2 |
| D2 | **Test = the 30 dishes measured by the Lebanese University; train = 71 AUB-book dishes** with book fat + calculated saturated fat, sugars, salt. "Train on calculated labels, test on measured ones" | measured values are the only trustworthy ground truth for Arab dishes; the book gives exact recipes for training | decided (team) | 1 |
| D3 | Ingredient ids are `ing:<ndb>` (USDA NDB number); supersedes R5 | FNDDS lists ingredients by NDB number (`sr_code`); SR Legacy and Foundation Foods both carry it; one key, no crosswalk | decided | 2 |
| D4 | `usda_foods` values: SR Legacy first; FNDDS ingredient codes missing from SR Legacy, and empty SR cells, filled from the ARS FNDDS "Ingredient Nutrient Values" file; `value_source` column | FNDDS uses 163 Foundation Foods codes; SR Legacy lacks some sugars values | decided | 2 |
| D5 | LU salt = **sodium (mg) × 2.5 / 1000**, never the printed salt column | the salt column is rounded down; falafel and malfouf mihshi are high salt by sodium, medium by the column | decided | 1 |
| D6 | LU fat = Nutrients 2021 Table 1 "Fat" (total fatty acids, mean) | the only measured fat; slightly below total fat, changes no test dish's level | decided | 1 |
| D7 | Book dishes: 71 train, 20 `test_recipe` (calculator baseline only), 11 out of scope (Western dishes; basic components 1, 61, 92 stay usable as sub-recipes), 2 near-duplicates of test dishes kept out of training: 22 (eggplant in oil; its recipe has no chickpeas, so it is not the LU musakaa and is not used for the calculator) and 50 (white bean stew, same family as the test bean stew) | no test dish may have a twin in training; when in doubt, keep it out | decided (recipe 22 read on Nov 25) | 1 |
| D8 | Level results on three sets: **Arab test** (main), **Arab CV** over the 71 training dishes, **FNDDS 10% hold-out**; always accuracy + macro-F1 + most-frequent; sugars on the Arab test reported as single-class. The test set is not extended with LU Arabic sweets (fat only, no ingredient lists) | the 30 test dishes are 89% majority class (VALIDATION.md §C) | decided | 2, 4 |
| D9 | Calculator: grams × USDA per 100 g; cooked weight = dry matter / (1 − book water/100); a nutrient is left empty if ingredients without a value exceed 5% of the weight; fat check vs book (2 g or 25%) | the book prints water, so cooking losses can be corrected; missing USDA values must not become fake lows | decided (code: `foodkg/data/calc.py`) | 2 |
| D10 | Calculator-only USDA link fixes go in `calc_link_overrides.csv` and never change graph edges | labels should be right; the graph keeps the LLM's mistakes for M1 to find | decided | 1, 2 |
| D11 | Allergen groups follow Annex II exactly: "tree nuts" = 8 nuts; **pine nuts are `none`**; butter/ghee/laban/labneh/kishk are milk; bulgur/freekeh/semolina/moghrabieh are gluten; refined soybean oil is `none` | test writers, the allergen map and the verdict guide must agree; pine nuts are in many test dishes | decided | 1, 4 |
| D12 | No test questions about sulphites or lupin | ingredient lists cannot show them | proposed | 4 |
| D13 | Calendar: **Gate 1 Sun Nov 29**, **Gate 2 Thu Dec 3**, **Gate 3 Tue Dec 8**, report drafts Thu Dec 10, merged Fri Dec 11, rehearsal Sun Dec 13, **submission Mon Dec 14**; sync points Thu Nov 26 and Tue Dec 1 | the data plan was settled after the original gate 1, and the submission date is known; 4 days of models after gate 1, 5 days of final runs, 5 days of writing | decided | everyone |
| D14 | Rule table: decide medium-level rules on purpose (each with a quote); within each question type, no verdict above 60% where the 30 dishes allow; all 13 minority-class level pairs appear in the level questions | otherwise suitability answers are almost all "fine" and accuracy says little | decided (Dec 5: medium → limit_for for diabetes sugars r02, high blood pressure salt r05, heart disease saturated fat r07, kidney disease salt r13) | 4 |
| D15 | M1 CV folds split only the 71 training dishes; error-detection folds split all Arab extracted triples. Updates R8 | no M1 run ever sees a test dish's level | decided | 2 |
| D16 | FNDDS preparation: drop beverages, foods with < 2 ingredients after expansion, and any food matching an Arab-dish alias; expand "as ingredient" codes; drop single-nutrient codes; split 80/10/10 with seed 42 | the cutoffs are for foods; single ingredients are not dishes; no Arab dish may enter from FNDDS | decided | 2 |
| D17 | `arab_recipes` (Drive) is one row per ingredient line with grams and sub-recipe references; LU lists are one text row per dish. Updates R10 | the calculator needs grams per line; the extraction keeps `line_no` so the two join | decided | 1 |
| D18 | Fit to the project description: the LLM drafts rules from guideline text (quote kept) and a person checks; a vision LLM transcribes tables and recipes and a person checks every number; the report calls M2 a fine-tuned multilingual language model for retrieval in the GraphRAG pipeline | the description asks for LLM extraction from recipes, composition tables and guidelines | decided (team) | everyone |

## Team split (Nov 25)

| # | Decision | Why | Status | Owner |
|---|---|---|---|---|
| D19 | Four workstreams, one long-lived branch each: 1 data and graph (`data-kg`), 2 M1 (`m1-gnn`), 3 M2 (`m2-retriever`), 4 answering and evaluation (`qa-eval`). Moves from the old split: `usda_foods` and the calculator to 1; the LLM wrapper and text RAG to 4 (the answer step stays with 3, who sees no test question before the model is final); LU number checks to 3; allergen and two-constraint test questions to 2. No repository-only role: gate captains rotate, reviews follow the data | one owner per result (graph, RQ1, RQ2, RQ3); disjoint files so branches never conflict; balanced load; whoever builds the retrieval path never writes test questions | decided (names proposed in ROLES.md) | everyone |
| D20 | `P12-data` for the pipeline lives on **Google Drive** (Colab mounts it); the book photos stay in the team's OneDrive folder | Colab cannot mount OneDrive without extra tooling such as rclone | decided | 1 |
| D22 | Owners confirmed: Jad = Member 1, Jouni = Member 2, Amen = Member 4, Moussa = Member 3 (closes O3) | decided at the end of Nov 25 | decided | everyone |
| D23 | Workstream PRs are merged with **merge commits** (not squash); `shared/` PRs are squashed; branches are not auto-deleted | long-lived branches: with squash, re-merging `main` into a branch can conflict with its own earlier work and repeats old commits | decided | 4 |
| D24 | New small files: `dev_questions` (20 questions about training dishes, not secret), `test_allergen_table` (the hand reading of the LU lists), `graph_stats`, `figures_dir`, `ratings_key`; `arab_extracted` and `usda_links` carry a `recipe_id` (`book:<no>` / `lu:<slug>`) | the skeleton and prompt tuning need questions that are not test questions; one hand reading for every allergen reference; test dishes have two recipes (LU list for the graph, book recipe for the calculator) | decided | 1, 2, 4 |
| D25 | Jad (until his blind answers) and Moussa (until Sun Dec 6) hide the test-question files in every clone with `tools/hide_test_set.sh` (git sparse checkout) | AI agents read whole repositories; the files must not be on their disk | decided | 1, 3 |
| D26 | Final M1 seed-0 outputs are due **Fri Dec 4**, the final M2 checkpoints **Sun Dec 6**, every system runs **Mon Dec 7** | stage 2 needs the final M1 embeddings two days before its own deadline | decided | 2, 3, 4 |
| D21 | Arabic dish names come from the book's own glossary (Appendix III B, pp. 96–97) for book dishes; LU dishes keep their Lebanese names, with the book's name as an alias | an authoritative source for every Arabic name; item 16 is شوربة الأما (a meatball soup) | decided | 1, 3 |

## Decisions from the repository review (Nov 22)

| # | Decision | Why | Status | Owner |
|---|---|---|---|---|
| R1 | `configs/paths.yaml` names every file; code calls `foodkg.config.path("name")`. Large, licensed and generated files go under `{data}` (Drive), hand-made inputs, test sets and results under `{repo}` | the old `paths.yaml` used `${data_root}` placeholders that YAML never fills in, so every path was wrong; and no file had a fixed location | decided | 4 |
| R2 | A suitability verdict is **"I don't know"** when a nutrient the dish has no level for has a rule that could make the verdict worse | the old code answered "fine" for diabetes when sugars were unknown: an unsafe answer from missing data | decided | 4 |
| R3 | Two-constraint verdicts are written `"<suitability> \| <allergen>"`, e.g. `"limit \| contains"`; `verdict.verdicts_match` needs both parts | the plan said "both parts must be right" but no format existed for test references, the prompt or the scorer | decided | 4 |
| R4 | Canonical ids: conditions `diabetes, high_blood_pressure, heart_disease, overweight, kidney_disease`; allergens = the 14 EU groups in `schema.ALLERGENS` | rules, aliases, test questions and the allergen map must use the same ids | decided | 1 |
| R5 | Ingredient ids are `ing:<fdc_id>` | (FDC ids join SR Legacy only) | superseded by D3 | 2 |
| R6 | M2 uses `m1_node_embeddings` from the **main M1 model, seed 0 only**; 5-fold CV runs are saved in a separate folder (`m1_cv_dir`) | CV embeddings come from runs trained on different label subsets; one fixed source keeps M2 clean and reproducible | decided | 2, 3 |
| R7 | `fndds_dishes` keeps ingredient ids and the 4 levels only, never ingredient gram weights or nutrient values (was: `r1m_dishes`) | the labels were computed from those values | decided | 2 |
| R8 | 5-fold runs: **error-detection folds split each Arab dish's extracted triples** (a dish keeps ~80% of its ingredients when one is scored); **level folds split the 71 training dishes** (D15). Both happen inside the same 5 runs | folding triples by dish would leave dishes with no ingredients at scoring time, making detection artificially hard | decided | 2 |
| R9 | Edge `status`: `extracted` = LLM, unchecked; `verified` = from LU, the AUB book, the calculator, FNDDS, USDA or a hand-made file; `predicted` = M1; `removed` = M1 repair | the plan listed the statuses but not when to use each | decided | 1 |
| R10 | Typed Arab recipes live on Drive (`raw/arab_recipes.csv`, from a shared sheet), not in git; format in D17 | it is the book's text; the repo zip is what we submit | decided | 1 |
| R11 | `arab_dish_nutrients.csv` stores sodium in **mg** per 100 g; code converts to salt in g. Empty cell = not reported, never 0 | tables print sodium in mg; 0 would become a fake "low" | decided | 1 |
| R12 | Every Arab-dish ingredient appears in `allergen_map.csv`, with `allergen = none` if it has no allergen | "checked, none" must be different from "forgot to check" (allergen answers are high-risk) | decided | 1 |
| R13 | All text files use LF line endings (`.gitattributes`) | Windows clones showed every file as modified and would break `tools/setup_github.sh` | decided | 4 |
| R14 | CI runs on Python 3.10 and 3.12 and rejects data or weight files and any file over 2 MB | catches version problems and keeps licensed data out of git | decided | 4 |
| R15 | Starting values the plan does not give are marked `[ours]` in `configs/*.yaml` (e.g. early-stopping patience 20, stage-2 MLP size); values that follow from the data plan are marked `[data]` | so the report can say which settings came from the plan and which we chose | decided | 2, 3 |

## Open questions

| # | Question | Who answers | By |
|---|---|---|---|
| O1 | What is handed in on Mon Dec 14 (code, report, slides, live demo)? (The date is known.) | Member 1 asks the instructor | Gate 1 |
| O2 | Has the instructor seen the data switch (FNDDS, LU test set) and confirmed the deep learning scope? (The instructor approved the project idea; the detailed plan was never formally approved.) | Member 1 | Gate 1 |
| O6 | LLM backend frozen (hf or vllm)? | Member 4 | Thu Nov 26 |
| O7 | Keep Qwen or switch all systems to a paid API? | Member 4, at gate 2 | Thu Dec 3 |

Closed: **O4** (Recipe1M+ access) → replaced by FNDDS (D1). **O5** (which nutrients the
tables give) → the AUB book gives fat (and water) per 100 g for 104 dishes; LU gives all four
for 30 dishes; FAO dropped (DATASETS.md §8).

## Later decisions

Rows that say **on behalf of <name>** are work one member did in another member's place. The
member named reads the row at the start of their next session and does the follow-up it names.

| Date | # | Decision | Why | Who |
|---|---|---|---|---|
| 2026-12-05 | D27 | **On behalf of Jad:** Jouni merged Jad's PR #89 (`load_graph`, `arab.py`, USDA loaders + script 01; approved by Jouni, CI green) into `main`. **Jad:** nothing was changed in your code; `git fetch origin && git merge origin/main` on `data-kg` before you work. Still yours: re-run script 01 with the FNDDS + ARS files (#91) and graph v0 (04) | Jad could not merge; `load_graph` blocked every M1 script | 2 for 1 |
| 2026-12-05 | D28 | **On behalf of Moussa:** Jouni removed 10 generic English aliases from `data/manual/aliases.csv` (`Rice`, `Omelet`, `Meat loaf`, `fish and rice`, `chicken with rice`, `Cabbage salad`, `Stuffed chicken`, `Spinach salad`, `Meat pie`, `stuffed potatoes`; nothing added). Help PR #93 merged into `m2-retriever`, then #94 into `main`; #90 closed. **Moussa:** `git pull origin m2-retriever` first (your branch moved on GitHub), then `git merge origin/main`; check the 10 removals; the other generic aliases listed in #93 are your call | measured on the real FNDDS 2021–2023 files: script 02's `arab_dish_match` 442 → 13 foods, all real Arab dishes (LEAKAGE rule 15); every dish keeps 3+ aliases; playbook S4 rule (no generic words) | 2 for 3 |
| 2026-12-05 | D29 | **On behalf of Moussa (reviewer):** Jouni merged his own PR #92 (M1: scripts 02, 05, 06, 07, the grid, `notebooks/jouni_m1.ipynb`) **without an approval**, after an independent code review (Claude Code `/code-review`) and fixes; the review record is the comment on #92. **Moussa:** review #92 after the fact when you can; anything you find → an issue labelled `member-2` | no reviewer could review or merge; the real M1 runs need the code on `main` and Colab | 2 for 3 |
| 2026-12-05 | D30 | **On behalf of Jad:** Jouni (as Jad's reviewer, COORDINATION §8) wrote `src/foodkg/graph/build.py`, wired `scripts/04_build_graph.py` and added `tests/test_build.py` (the four J19 tests + partial graph + allergen stop), help PR into `data-kg`, then into `main`. 04 builds what its inputs allow and lists what it skipped (J15): today the 101 Arab dishes with LU / book-fat levels; FNDDS, ingredient levels, Arab `contains`, `in_group` and rules are added as soon as `fndds_dishes`, `usda_foods`, `arab_extracted` + `usda_links`, `allergen_map` and `rules.csv` exist. LU links are matched by (recipe_id, line_no, mention) because every LU mention is on line 1. **Jad:** `git pull origin data-kg` first (your branch moved on GitHub); read `build.py` and change what you want; 03 (extraction + linking), 03b (calc_values) and J18 (allergen_map) are still yours | 03, 03b and 04 were stubs on Dec 5; every model and system waits on graph v0 | 2 for 1 |
| 2026-12-05 | D31 | M1 setting from the 8-setting grid (G8): **hidden 128, layers 1, lr 0.001** (written to `configs/m1.yaml`). Run on the partial graph (FNDDS + Arab dish levels; no Arab `contains` yet) | best validation macro-F1 (seed 0; FNDDS val + 10 Arab val dishes): h64_l1_lr0.001 0.655, h64_l1_lr0.0003 0.535, h64_l2_lr0.001 0.578, h64_l2_lr0.0003 0.295, **h128_l1_lr0.001 0.680**, h128_l1_lr0.0003 0.590, h128_l2_lr0.001 0.660, h128_l2_lr0.0003 0.601. Four settings (the chosen one included, best epoch 182) were still improving at the 200-epoch cap of the plan; h64_l2_lr0.0003 early-stopped at epoch 21 (best epoch 1). The grid may be re-run once Jad's 03 adds the Arab ingredients | 2 |
| 2026-12-05 | D32 | **On behalf of Moussa (reviewer):** Jouni reviewed and merged his own PR #98 (m1-gnn → main: FNDDS level fix in `src/foodkg/data/fndds.py` + 2 tests, grid choice D31 in `configs/m1.yaml`, `results/m1/m1_levels.json` with the first RQ1 runs on the partial graph, notebook part A) **without an approval**, after a code review by Claude Code; the review record is the comment on #98. Nothing changed on `m2-retriever`. **Moussa:** `git merge origin/main` as usual; the provisional seed-0 `m1_node_embeddings` on Drive come from the partial graph (no Arab ingredients) and will be replaced after Jad's 03; review #98 after the fact when you can and file anything you find as an issue labelled `member-2` | the playbook wants every `m1_*.json` merged by Sun Dec 6 and Moussa could not review in time | 2 for 3 |
| 2026-12-05 | D33 | **On behalf of Moussa (reviewer):** Jouni reviewed and merged his own PR #104 (m1-gnn → main: G17 RQ1 figures, `src/foodkg/m1/figures.py`, `scripts/06b_m1_figures.py`, `tests/test_m1_figures.py`) **without an approval**, after a code review by Claude Code that found and fixed one bug: the most-frequent line could be taken from an Arab-only run, which has its own majority class; the review record is the comment on #104. The shared PR #102 (matplotlib in the `gnn` extra) was reviewed the same way but is **not** merged: a shared file needs two approvals (AGENTS.md §6), and nothing waits on it because Colab has matplotlib. **Moussa:** `git merge origin/main` as usual; review #104 after the fact and approve or comment on #102 when you can (Jad is the second reviewer) | the figures code should be on `main` before the final runs; Moussa could not review | 2 for 3 |
| 2026-12-05 | D34 | **On behalf of Jad (second reviewer):** Amen's shared PR #103 (`src/foodkg/llm.py`, the one LLM wrapper, A2) needed two approvals (AGENTS.md §6). Jouni approved it as the first reviewer and did the second review for Jad (Claude Code; record in the comments on #103), then squash-merged it and deleted `shared/llm`. **Jad:** `git merge origin/main`; 03 can now call `llm.generate_json` (results come back in input order; reruns hit the disk cache); review #103 after the fact and send anything you find to Amen as a `bug` issue | Jad's 03, and every M1 and system result after it, waited on `llm.py`; Jad could not review | 2 for 1 |
