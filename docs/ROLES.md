# Roles: who owns what, and what each person does each week

From the team work plan. Names are not assigned yet: when they are, write them in the
table below (one pull request) and in the README.

| Member | Name | Part | Reviews (and is backup for) |
|---|---|---|---|
| 1 | _TBD_ | Data, graph, demo | Member 2 |
| 2 | _TBD_ | M1, the GNN | Member 3 |
| 3 | _TBD_ | M2, LLM wrapper, answer step | Member 4 |
| 4 | _TBD_ | Evaluation, test sets, repository | Member 1 |

**Review chain 1 → 2 → 3 → 4 → 1:** you review your partner's PRs within 24 hours, and in
week 2 you run their scripts once from a fresh Colab session so you could take over if they
get sick.

**Ownership rule:** only edit files you own. Found a bug elsewhere? Open a "Bug" issue with
the command that reproduces it. Shared files (`schema.py`, `levels.py`, `verdict.py`,
`config.py`, `configs/paths.yaml`, `docs/`) change only through a PR everyone can see.

---

## File ownership

| Path | Owner |
|---|---|
| `data/manual/arab_dishes.csv`, `arab_dish_nutrients.csv`, `allergen_map.csv`, `split.json` | 1 |
| `data/manual/aliases.csv` | 3 |
| `data/manual/rules.csv` | 4 (1 checks it) |
| `data/test/` (questions, consistency, unanswerable) | 4 |
| `data/test/triples_labeled.csv`, `blind_answers_member1.csv` | 1 |
| `src/foodkg/schema.py`, `levels.py` | 1 |
| `src/foodkg/verdict.py`, `config.py` | 4 |
| `src/foodkg/data/arab.py`, `src/foodkg/extraction/`, `src/foodkg/graph/build.py` | 1 |
| `src/foodkg/data/usda.py`, `recipe1m.py`, `recipenlg.py`, `src/foodkg/graph/to_pyg.py`, `src/foodkg/m1/` | 2 |
| `src/foodkg/llm.py`, `src/foodkg/graph/paths.py`, `src/foodkg/m2/`, `src/foodkg/qa/`, `src/foodkg/text_rag/` | 3 |
| `src/foodkg/systems/`, `src/foodkg/eval/` | 4 |
| `scripts/03`, `04` | 1 |
| `scripts/01`, `02`, `05`, `06`, `07` | 2 |
| `scripts/08`, `09`, `10` | 3 |
| `scripts/00`, `11`, `12`, `configs/eval.yaml`, `.github/`, `tools/`, repository admin | 4 |
| `configs/m1.yaml` | 2 |
| `configs/m2.yaml`, `configs/llm.yaml` | 3 |
| `demo/` | 1 |
| `results/` | the member whose script writes the file (see DATA_CONTRACTS.md) |
| `report/` | each section's owner (below) |

---

## Member 1: Data

Turns the AUB and FAO tables and the Arab recipes into the knowledge graph everyone else
builds on, then builds the demo.

**Day 0 (Nov 18–19)**
- [ ] Create the Drive folder `P12-data`, share it with the other three as Editors.
- [ ] Request Recipe1M+ access with a university email; borrow the AUB tables book.

**Week 1 (Nov 18–24): Arab data and graph v0**
- [ ] Thu: list the ~100 dishes in `arab_dishes.csv`; make `split.json` (random 70/30, seed 42); send the 30% test list to Member 4 the same day.
- [ ] Photograph table and recipe pages (→ `raw/book_photos`), transcribe with OCR or a vision model; a second member checks every number against the photo.
- [ ] Enter fat, saturated fat, sugars, sodium per 100 g into `arab_dish_nutrients.csv` (convert from per portion).
- [ ] Thu evening: post how many dishes have each nutrient (decides which nutrients RQ1 and the test questions cover).
- [ ] Note whether recipes give grams or household measures (the calculator baseline needs grams).
- [ ] Extraction prompt (ingredient, quantity, unit, evidence quote, as JSON): try on 5 recipes, fix, run `03_extract_arab.py` on all.
- [ ] USDA linking: top 5 SR Legacy foods by rapidfuzz + embedding similarity; the LLM picks one; save `fdc_id` and `link_score`.
- [ ] `allergen_map.csv` for every ingredient an Arab dish uses; check Member 4's `rules.csv` by Friday.
- [ ] `04_build_graph.py` writes `nodes.csv` and `edges.csv`, every row passes `schema.validate_edge`, pytest passes → **graph v0**.

**Week 2 (Nov 25–Dec 1): labels and references**
- [ ] Extraction is frozen: no fixing triples by hand.
- [ ] Label 200 random extracted `contains` triples → `triples_labeled.csv`.
- [ ] With Member 4, link each test question to its `gold_edge_ids`; mark `missing` if the graph lacks the fact.
- [ ] Write `passages.jsonl` for text RAG.
- [ ] Answer the 40 test questions Member 4 picks, without seeing the references.

**Week 3 (Dec 2–8): demo and examples**
- [ ] Gradio demo (`demo/app.py`): question box (EN/AR), condition and allergy dropdowns; shows verdict, answer, table of cited facts with sources and a "predicted" badge, the not-medical-advice notice.
- [ ] Three worked examples (one failure, with its cause) in `results/examples.md`.
- [ ] 2-minute backup video of the demo.

**Week 4:** report sections 3 (data and graph), 8 (examples and error analysis), 9 (limitations); slides 4–5; live demo on slide 12.

**Hands off:** test dish list → 4 (Thu Nov 19) · dish list → 3 (Thu Nov 19) · nutrient counts → everyone (Thu Nov 19) · graph v0 → 2, 3 (gate 1) · grams per ingredient → 2 · 200 labeled triples → 2 · `passages.jsonl` → 3.

---

## Member 2: M1, the GNN

Builds and evaluates M1, which predicts dish nutrient levels and finds, removes and adds
ingredient facts.

**Day 0:** download RecipeNLG and USDA SR Legacy into `P12-data/raw/`.

**Week 1: large recipe set and first training**
- [ ] `01_prepare_usda.py` → `usda_foods.csv` **early** (Member 1's linking reads it).
- [ ] `02_prepare_recipes.py` → `r1m_dishes.parquet`: levels from `fsa_lights_per100g` (spot-check 20 against `levels.py`); ingredient descriptions → SR Legacy ids by exact match, log misses. RecipeNLG stand-in until access arrives: at most 1 day, never reported.
- [ ] `05_node_features.py`: e5-small embeddings for every node.
- [ ] `graph/to_pyg.py`: PyG graph with reverse edges and train/val/test masks; dish levels are labels, never edges.
- [ ] Baselines first (most-frequent, MLP), report macro-F1; then the R-GCN on Recipe1M+ alone until the loss falls, checkpoints on Drive, `--resume` works.

**Week 2: M1 on the joint graph**
- [ ] Train on Recipe1M+ + Arab training dishes; tune on validation only with the fixed 8-setting grid; USDA values as ingredient features (MLP gets them too); Arab dishes ~20% of the level loss.
- [ ] Link prediction: hide 20% of Arab `contains` edges with their reverses; MRR and Hits@10 vs DistMult alone.
- [ ] Error detection: inject corruptions, score with 5 folds → `m1_triple_scores.csv`; AUC on corruptions, then on Member 1's 200 labeled triples. In the same 5 runs, hide one fold of Arab dish levels for cross-validated level predictions.
- [ ] `07_detect_repair.py` → `edges_repaired.csv`, `may_contain` edges, `m1_level_predictions.csv`.
- [ ] USDA calculator baseline with Member 1's grams.
- [ ] **Fri Nov 27:** first `node_embeddings.pt` (main 70/30 model) to Member 3.

**Week 3: final runs**
- [ ] Final M1 and baselines, seeds 0, 1, 2, with and without Recipe1M+ → `m1_levels.json`, `m1_links.json`, `m1_errors.json`.
- [ ] Final repaired graph and predicted levels from seed 0.
- [ ] Count real errors caught and fixed; report CV levels and M1 vs the calculator.

**Week 4:** report section 4 (M1) and RQ1 in section 7; slides 6–7.

**Hands off:** `usda_foods.csv` → 1 (early week 1) · embeddings → 3 (Fri Nov 27) · repaired graph and predicted levels → 3, 4 (first at gate 2, final at gate 3). Also helps Member 1 with graph loading.

---

## Member 3: M2, LLM wrapper and answer step

Builds everything between a question and its answer: entity linking, path listing, the M2
retriever, the shared LLM wrapper and the answer step.

**Day 0**
- [ ] Qwen2.5-7B in 4-bit running on a T4 with batched Hugging Face generation.
- [ ] `llm.py` with the disk cache; show one prompt returning valid JSON.
- [ ] Try vLLM with the AWQ checkpoint in a separate session. Freeze the backend that day (`configs/llm.yaml`).

**Week 1: question side, on a toy graph**
- [ ] `aliases.csv`: ≥ 3 aliases per dish (English, Arabic, transliterations), plus conditions and allergens.
- [ ] `qa/link.py`: Arabic normalisation (unify alef forms, drop tatweel and diacritics, treat ة and ه alike); exact alias match first, then rapidfuzz ≥ 90; test on 20 tricky names.
- [ ] `graph/paths.py`: every schema path of up to 3 hops (≤ 300 per question), each written as a sentence that keeps its edge ids. Build it on the toy graph (`tests/fixtures/toy_graph/`), then on graph v0.
- [ ] `m2/gen_questions.py`: ~50 templates, each reworded 20× EN and 20× AR, names filled in by code, gold paths from `foodkg.verdict`.
- [ ] `qa/prompt.py` and `qa/answer.py`: numbered facts in, JSON verdict out; test on 5 hand-made fact sets.
- [ ] With Member 4: the **walking skeleton by Mon Nov 23**.

**Week 2: retriever v1**
- [ ] `08_gen_m2_data.py`: templates filled with training dishes only → `m2_train.jsonl`, `m2_val.jsonl`.
- [ ] Stage 1: fine-tune e5-small with MultipleNegativesRankingLoss; Recall@5 on validation ("query: "/"passage: " prefixes, 1–3 hard negatives, batch 32, lr 2e-5, 1–2 epochs).
- [ ] BM25 and untrained-encoder rankers behind the same interface as M2.
- [ ] `text_rag/index.py`: embed `passages.jsonl`, return the top 5.
- [ ] `qa/retrieve.py`: question → entities → candidates → top 5, ranker as a parameter.

**Week 3: final retriever**
- [ ] Stage 2: freeze the encoder; score = cosine + 2-layer MLP over [question vector; mean M1 embedding of the path's entities]; softmax cross-entropy over each question's candidates.
- [ ] Stages 1 and 2 with seeds 0, 1, 2.
- [ ] `10_eval_retrieval.py`: Recall@5 for keyword, untrained, stage 1, stage 1 + 2.
- [ ] Final checkpoint paths in `configs/m2.yaml`; tell Member 4.

**Week 4:** report sections 2 (related work) and 5 (M2 and answer step) and RQ2 in section 7; slides 8–9.

**Hands off:** `llm.py` → everyone (day 0) · skeleton with 4 (Mon Nov 23) · retriever and answer step → 4 (gate 2) · final checkpoints → 4 (gate 3).

---

## Member 4: Evaluation and repository

Owns the test sets, the rule table, the baseline systems and every number in the report,
and keeps the repository running.

**Day 0**
- [ ] Private repository, Project board, the 3 Google Sheets (test questions, triple labels, traceability ratings), report draft. (Repo done: see `docs/GITHUB_SETUP.md`.)
- [ ] Skeleton pushed: folders, `pyproject.toml`, requirements, `.gitignore`, configs, stub scripts 00–12, README. (Done.)
- [ ] Send the plan to the instructor; ask them to confirm the deep learning scope.

**Week 1: rules and test sets, frozen at gate 1**
- [ ] `rules.csv` (a few dozen rules, each with its guideline quote and link) and a one-page verdict guide, by Friday.
- [ ] 200 test questions: ~50 each of level, allergen, suitability, two-constraint, ~50 in Arabic; test-split dishes only; only nutrients the tables report; allergen references from the recipe text read by hand; no reference from the graph.
- [ ] 30 consistency questions × 3 rewordings (checked by eye) and 20 unanswerable questions.
- [ ] Sheet → JSONL converter (checked by pytest); `systems/llm_only.py` working on 10 questions.
- [ ] With Member 3: the walking skeleton by Mon Nov 23.
- [ ] **Gate 1:** tag `gate1-data`. Test files and split are frozen.

**Week 2: full pipeline**
- [ ] Link gold paths with Member 1. Report agreement on Member 1's 40 blind answers; log any reference you fix.
- [ ] `systems/text_rag.py`, `systems/graph_rag.py`, `11_run_systems.py` with `--system`, `--graph`, `--levels`, `--seed`.
- [ ] `eval/score.py`, `eval/bootstrap.py`, `12_make_tables.py`.
- [ ] Optional: an AUB nutrition faculty member reviews 20 references.
- [ ] **Gate 2:** all four systems answer the full test set live. LLM decision: > 5% parse failures or weak answers → paid API with a spending cap, for all systems.

**Week 3: all runs and results**
- [ ] Four systems (ours with 3 seeds), 3 ablations, the consistency set, the 20 unanswerable questions, the oracle run.
- [ ] Export 50 shuffled answers per system, system names hidden, to the ratings sheet.
- [ ] Automatic traceability check; unsafe-answer rate with the allergen split; error breakdown of our wrong answers.
- [ ] Every table with CIs and McNemar's test (ours seed 0 as the main run).
- [ ] **Gate 3:** regenerate every table from a clean session; tag `gate3-results`.

**Week 4:** abstract, introduction, section 6 (experimental setup), RQ3 and ablations; merge the draft Sat Dec 12; slides 1–3, 10–11, 13–14; clean the repo, tag `v1.0`, submit.

**Hands off:** rules → 1 to check (Fri Nov 20) · 40 blind questions → 1 (week 2) · gate runs and next week's issues → everyone (each Tuesday).

---

## Everyone

- Type a quarter of the Arab recipes (Thu Nov 19 – Fri Nov 20) into the shared sheet.
- Post a 3-line update (done / next / blocked) in the team chat by 10 PM daily.
- Open at least one small PR a day; run `ruff check src tests scripts demo && pytest -q` before each.
- Join the 45-minute gate call on Tue Nov 24, Dec 1 and Dec 8.
- Week 3: rate 55 traceability answers (50 first ratings + 5 second ratings).
- Week 4: draft your sections by Fri Dec 11, review another member's section Sat Dec 12, rehearse Sun Dec 13 and Mon Dec 14.
- Never fix a bug in someone else's file: open an issue with the command that reproduces it.
