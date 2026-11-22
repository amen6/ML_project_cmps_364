# Decision log

Every decision that changes how someone works goes here, with the date and why.
Plan decisions are summarised in [PROJECT.md](PROJECT.md#what-changed-from-the-original-description-nov-11--plan-nov-18).
To propose a change: open an issue with the `decision` label, agree in the team chat or at
the gate call, then add a row here in the same PR that makes the change.

Status: **decided** (follow it) · **proposed** (follow it unless the owner objects before gate 1) ·
**open** (needs an answer).

## Decisions from the repository review (Nov 22)

The first skeleton matched the plan well. The review fixed two bugs and settled details the
plan left open, because two members would otherwise make different choices.

| # | Decision | Why | Status | Owner |
|---|---|---|---|---|
| R1 | `configs/paths.yaml` names every file; code calls `foodkg.config.path("name")`. Large, licensed and generated files go under `{data}` (Drive), hand-made inputs, test sets and results under `{repo}` | the old `paths.yaml` used `${data_root}` placeholders that YAML never fills in, so every path was wrong; and no file had a fixed location | decided | 4 |
| R2 | A suitability verdict is **"I don't know"** when a nutrient the dish has no level for has a rule that could make the verdict worse | the old code answered "fine" for diabetes when sugars were unknown: an unsafe answer from missing data | decided | 4 |
| R3 | Two-constraint verdicts are written `"<suitability> \| <allergen>"`, e.g. `"limit \| contains"`; `verdict.verdicts_match` needs both parts | the plan said "both parts must be right" but no format existed for test references, the prompt or the scorer | decided | 4 |
| R4 | Canonical ids: conditions `diabetes, high_blood_pressure, heart_disease, overweight, kidney_disease`; allergens = the 14 EU groups in `schema.ALLERGENS` | rules, aliases, test questions and the allergen map must use the same ids | decided | 1 |
| R5 | Ingredient ids are `ing:<fdc_id>`, the FoodData Central id of the SR Legacy food (not the old 5-digit NDB number) | the SR Legacy CSVs are keyed by `fdc_id`; one key avoids a join and mismatches between Members 1 and 2 | proposed (Member 2 confirms when preparing USDA) | 2 |
| R6 | M2 uses `m1_node_embeddings` from the **main 70/30 M1 model, seed 0 only**; 5-fold CV runs are saved in a separate folder (`m1_cv_dir`) | CV runs trained on test-dish levels in 4 of 5 folds, so their embeddings would leak test labels into M2 | decided | 2, 3 |
| R7 | `r1m_dishes` keeps ingredient ids and the 4 levels only, never per-ingredient weights or nutrient values | the Recipe1M+ labels were computed from those values | decided | 2 |
| R8 | 5-fold runs: **error-detection folds split each Arab dish's extracted triples** (a dish keeps ~80% of its ingredients when one is scored); **level folds split dishes**. Both happen inside the same 5 runs | folding triples by dish would leave dishes with no ingredients at scoring time, making detection artificially hard | proposed | 2 |
| R9 | Edge `status`: `extracted` = LLM, unchecked; `verified` = from a table, USDA, Recipe1M+ or a hand-made file; `predicted` = M1; `removed` = M1 repair | the plan listed the statuses but not when to use each | decided | 1 |
| R10 | Typed Arab recipes live on Drive (`raw/arab_recipes.csv`, from a shared sheet), not in git | it is the book's text; the repo zip is what we submit | proposed | 1 |
| R11 | `arab_dish_nutrients.csv` stores sodium in **mg** per 100 g; code converts to salt in g. Empty cell = not reported, never 0 | tables print sodium in mg; 0 would become a fake "low" | decided | 1 |
| R12 | Every Arab-dish ingredient appears in `allergen_map.csv`, with `allergen = none` if it has no allergen | "checked, none" must be different from "forgot to check" (allergen answers are high-risk) | decided | 1 |
| R13 | All text files use LF line endings (`.gitattributes`) | Windows clones showed every file as modified and would break `tools/setup_github.sh` | decided | 4 |
| R14 | CI runs on Python 3.10 and 3.12 and rejects data or weight files and any file over 2 MB | catches version problems and keeps licensed data out of git | decided | 4 |
| R15 | Starting values the plan does not give are marked `[ours]` in `configs/*.yaml` (e.g. early-stopping patience 20, stage-2 MLP size) | so the report can say which settings came from the plan and which we chose | decided | 2, 3 |

## Open questions (from the plan, still unanswered)

| # | Question | Who answers | By |
|---|---|---|---|
| O1 | Exact submission date, and what is handed in (code, report, slides, live demo)? | Member 4 asks the instructor | Gate 1 |
| O2 | Has the instructor confirmed the deep learning scope? | Member 4 | Gate 1 |
| O3 | Who is Member 1, 2, 3 and 4? (fill in docs/ROLES.md and README) | team | now |
| O4 | Recipe1M+ access: requested? granted? If not by gate 1, it is the gate's first decision | Member 1 | Gate 1 |
| O5 | Which nutrients do the AUB/FAO tables report, for how many dishes, per 100 g or per portion? | Member 1 | Thu Nov 19 |
| O6 | LLM backend frozen (hf or vllm)? | Member 3 | Day 0 |
| O7 | Keep Qwen or switch all systems to a paid API? | Member 4, at gate 2 | Tue Dec 1 |

## Later decisions

| Date | # | Decision | Why | Who |
|---|---|---|---|---|
| | | | | |
