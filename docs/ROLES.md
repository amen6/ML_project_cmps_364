# Roles: who owns what, and what each person does each week

From the team work plan, updated for the data plan of Nov 25 ([DECISIONS.md](DECISIONS.md)).
The team is **Jad, Amen, Jouni and Moussa**. Who is Member 1–4 is decided at the kickoff
(open question O3): write the names in the table below and in the README (one pull request).

| Member | Name | Part | Reviews (and is backup for) |
|---|---|---|---|
| 1 | _TBD_ | Data, graph, demo | Member 2 |
| 2 | _TBD_ | USDA/FNDDS data, calculator, M1 (the GNN) | Member 3 |
| 3 | _TBD_ | M2, LLM wrapper, answer step | Member 4 |
| 4 | _TBD_ | Evaluation, test sets, rules, repository | Member 1 |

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
| `data/manual/arab_dishes.csv`, `book_dishes.csv`, `arab_dish_nutrients.csv`, `allergen_map.csv`, `calc_link_overrides.csv`, `split.json` | 1 |
| `data/manual/aliases.csv` | 3 |
| `data/manual/rules.csv` | 4 (1 checks it) |
| `data/test/` (questions, consistency, unanswerable) | 4 |
| `data/test/triples_labeled.csv`, `blind_answers_member1.csv` | 1 |
| `src/foodkg/schema.py`, `levels.py` | 1 |
| `src/foodkg/verdict.py`, `config.py` | 4 |
| `src/foodkg/data/arab.py`, `src/foodkg/extraction/`, `src/foodkg/graph/build.py` | 1 |
| `src/foodkg/data/usda.py`, `fndds.py`, `calc.py`, `src/foodkg/graph/to_pyg.py`, `src/foodkg/m1/` | 2 |
| `src/foodkg/llm.py`, `src/foodkg/graph/paths.py`, `src/foodkg/m2/`, `src/foodkg/qa/`, `src/foodkg/text_rag/` | 3 |
| `src/foodkg/systems/`, `src/foodkg/eval/` | 4 |
| `scripts/03`, `04` | 1 |
| `scripts/01`, `02`, `03b`, `05`, `06`, `07` | 2 |
| `scripts/08`, `09`, `10` | 3 |
| `scripts/00`, `11`, `12`, `configs/eval.yaml`, `.github/`, `tools/`, repository admin | 4 |
| `configs/m1.yaml` | 2 |
| `configs/m2.yaml`, `configs/llm.yaml` | 3 |
| `demo/` | 1 |
| `results/` | the member whose script writes the file (see DATA_CONTRACTS.md) |
| `report/` | each section's owner (below) |

---

## Member 1: Data

Turns the AUB book and the Lebanese University tables into the knowledge graph everyone else
builds on, then builds the demo.

**Day 0 (Wed Nov 25 – Thu Nov 26)**
- [ ] Create the Drive folder `P12-data`, share it with the other three as Editors; upload the book photos to `raw/book_photos/`.
- [ ] Check every number in `arab_dish_nutrients.csv` against its source (LU rows: F1000 Table 3 and Nutrients Table 1 online; AUB rows: the photos) and fill `checked_by`; a second member checks half of them. Resolve the two flagged LU rows.
- [ ] Read book recipe 22 and settle it (D7); post "dish list and split frozen" in the team chat.
- [ ] Shared sheet for `arab_recipes` (columns in DATA_CONTRACTS §3): paste the 30 LU Table 1 lists; split the 94 book recipes to type (71 training, 20 test recipes, sub-recipes 1, 61, 92) between the four members.

**Week 1 (to gate 1, Sat Nov 28): graph v0**
- [ ] Fri: book recipes transcribed (vision LLM from the photos, grams per line) and checked line by line → export `raw/arab_recipes.csv`.
- [ ] Extraction prompt (mention, line_no, grams, optional, evidence quote, as JSON): try on 5 recipes, fix, run `03_extract_arab.py` on all 101 dishes.
- [ ] USDA linking: top 5 `usda_foods` rows by rapidfuzz + embedding similarity; the LLM picks one; save `ndb` and `link_score`.
- [ ] `allergen_map.csv` for every ingredient an Arab dish uses (Annex II wording, D11); check Member 4's `rules.csv`.
- [ ] With Member 2: review the FNDDS `arab_dish_match` list (LEAKAGE rule 15).
- [ ] Fat-check list from script 03b: fix calculator links in `calc_link_overrides.csv` or note why the book differs.
- [ ] `04_build_graph.py` writes `nodes.csv` and `edges.csv`, every row passes `schema.validate_edge`, pytest passes → **graph v0**.

**Week 2 (to gate 2, Tue Dec 1): labels and references**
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

**Hands off:** checked numbers + frozen dish list → everyone (Thu Nov 26) · `arab_recipes` → 2 (Fri Nov 27) · graph v0 → 2, 3 (gate 1) · 200 labeled triples → 2 · `passages.jsonl` → 3.

---

## Member 2: USDA data, calculator and M1, the GNN

Prepares the USDA data and the calculated labels, then builds and evaluates M1, which
predicts dish nutrient levels and finds, removes and adds ingredient facts.

**Day 0 (Wed Nov 25):** download SR Legacy (April 2018 CSV), FNDDS 2021–2023 (CSV) and the
ARS "Ingredient Nutrient Values" file into `P12-data/raw/` ([DATASETS.md](DATASETS.md)).

**Week 1 (to gate 1, Sat Nov 28): data and first training**
- [ ] `01_prepare_usda.py` → `usda_foods.csv` **Thu Nov 26** (Member 1's linking reads it).
- [ ] `02_prepare_recipes.py` → `fndds_dishes.parquet` + `fndds_excluded.csv` (Fri Nov 27): levels from each food's values, ingredients by NDB number, drops and split as in D16; post the level counts per split.
- [ ] `03b_calc_values.py` → `calc_values.csv` (the calculation is written and tested in `foodkg/data/calc.py`): labels for the 71 training dishes by gate 1; fat-check list to Member 1.
- [ ] `05_node_features.py`: e5-small embeddings for every node + USDA values for ingredients.
- [ ] `graph/to_pyg.py`: PyG graph with reverse edges; masks for FNDDS train/val/test, Arab train/val; test-dish levels hidden; dish levels are labels, never edges.
- [ ] Baselines first (most-frequent, MLP) on FNDDS; then the R-GCN on FNDDS alone until the loss falls; checkpoints on Drive, `--resume` works.

**Week 2 (to gate 2, Tue Dec 1): M1 on the joint graph**
- [ ] Train on FNDDS + the 71 Arab training dishes; tune on validation only with the fixed 8-setting grid; USDA values as ingredient features (the MLP gets them too); Arab dishes ~20% of the level loss.
- [ ] Link prediction: hide 20% of Arab `contains` edges with their reverses; MRR and Hits@10 vs DistMult alone.
- [ ] Error detection: inject corruptions, score with 5 folds → `m1_triple_scores.csv`; AUC on corruptions, then on Member 1's 200 labeled triples. In the same 5 runs, CV levels over the 71 training dishes (D15).
- [ ] `07_detect_repair.py` → `edges_repaired.csv`, `may_contain` edges, `m1_level_predictions.csv`.
- [ ] Calculator baseline on the 20 test dishes with a book recipe (from `calc_values`).
- [ ] **Sun Nov 29:** first `node_embeddings.pt` (main model, seed 0) to Member 3.

**Week 3: final runs**
- [ ] Final M1 and baselines, seeds 0, 1, 2, with and without FNDDS, on all three level sets → `m1_levels.json`, `m1_links.json`, `m1_errors.json` (accuracy + macro-F1 + most-frequent, D8).
- [ ] Final repaired graph and predicted levels from seed 0.
- [ ] Count real errors caught and fixed; compare M1 with the calculator.

**Week 4:** report section 4 (M1) and RQ1 in section 7; slides 6–7.

**Hands off:** `usda_foods.csv` → 1 (Thu Nov 26) · `fndds_excluded` → 1 (Fri Nov 27) · `calc_values` → 1 (gate 1) · embeddings → 3 (Sun Nov 29) · repaired graph and predicted levels → 3, 4 (first at gate 2, final at gate 3).

---

## Member 3: M2, LLM wrapper and answer step

Builds everything between a question and its answer: entity linking, path listing, the M2
retriever, the shared LLM wrapper and the answer step.

**Day 0 (by Thu Nov 26)**
- [ ] Qwen2.5-7B in 4-bit running on a T4 with batched Hugging Face generation.
- [ ] `llm.py` with the disk cache; show one prompt returning valid JSON (others need it for extraction and rules).
- [ ] Try vLLM with the AWQ checkpoint in a separate session. Freeze the backend that day (`configs/llm.yaml`, O6).

**Week 1 (to gate 1): question side, on a toy graph**
- [ ] `aliases.csv`: a starter set (545 rows from the source names) is in place; add common spellings and Arabic variants (≥ 3 per dish is tested).
- [ ] `qa/link.py`: Arabic normalisation (unify alef forms, drop tatweel and diacritics, treat ة and ه alike); exact alias match first, then rapidfuzz ≥ 90; test on 20 tricky names.
- [ ] `graph/paths.py`: every schema path of up to 3 hops (≤ 300 per question), each written as a sentence that keeps its edge ids. Build it on the toy graph (`tests/fixtures/toy_graph/`), then on graph v0.
- [ ] `m2/gen_questions.py`: ~50 templates, each reworded 20× EN and 20× AR, names filled in by code, gold paths from `foodkg.verdict`.
- [ ] `qa/prompt.py` and `qa/answer.py`: numbered facts in, JSON verdict out; test on 5 hand-made fact sets.
- [ ] With Member 4: the **walking skeleton by Sat Nov 28**.

**Week 2 (to gate 2): retriever v1**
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

**Hands off:** `llm.py` → everyone (Thu Nov 26) · skeleton with 4 (Sat Nov 28) · retriever and answer step → 4 (gate 2) · final checkpoints → 4 (gate 3).

---

## Member 4: Evaluation, rules and repository

Owns the test sets, the rule table, the baseline systems and every number in the report,
and keeps the repository running.

**Day 0 (Wed Nov 25 – Thu Nov 26)**
- [ ] Confirm the gate dates with the team (D13). Email the instructor: the data switch (FNDDS, LU test set), the deep learning scope, the submission date and what is handed in (O1, O2).
- [ ] Close the obsolete GitHub issues and re-run `tools/setup_github.sh` ([GITHUB_SETUP.md](GITHUB_SETUP.md)).
- [ ] The 3 Google Sheets (test questions, triple labels, traceability ratings) and the report draft.

**Week 1 (to gate 1, Sat Nov 28): rules and test sets**
- [ ] `rules.csv`: the LLM drafts each rule from the guideline text ([DATASETS.md §5](DATASETS.md#5-dietary-guidelines-for-the-rule-table)) with its quote; you check every rule; decide the medium-level rules on purpose (D14). Member 1 checks the table by Fri Nov 27.
- [ ] One-page verdict guide: levels from LU values (salt from sodium, D5), Annex II allergen wording (pine nuts are not nuts, D11), LU list conventions, no sulphite or lupin questions (D12).
- [ ] 200 test questions: ~50 each of level, allergen, suitability, two-constraint, ~50 in Arabic; test dishes only; all 13 minority-class level pairs included; no verdict above 60% in a type where possible; references from the sources, never from the graph.
- [ ] 30 consistency questions × 3 rewordings (checked by eye) and 20 unanswerable questions.
- [ ] Sheet → JSONL converter (checked by pytest); `systems/llm_only.py` working on 10 questions.
- [ ] With Member 3: the walking skeleton by Sat Nov 28.
- [ ] **Gate 1:** tag `gate1-data`. Test files and split are frozen.

**Week 2 (to gate 2): full pipeline**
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

**Hands off:** rules → 1 to check (Fri Nov 27) · 40 blind questions → 1 (week 2) · gate runs and next week's issues → everyone (each gate).

---

## Everyone

- Transcribe and check a quarter of the book recipes (Thu Nov 26 – Fri Nov 27): a vision LLM reads the photo, you check every line and every gram against it.
- Post a 3-line update (done / next / blocked) in the team chat by 10 PM daily.
- Open at least one small PR a day; run `ruff check src tests scripts demo && pytest -q` before each.
- Join the 45-minute gate call on Sat Nov 28, Tue Dec 1 and Tue Dec 8.
- Week 3: rate 55 traceability answers (50 first ratings + 5 second ratings).
- Week 4: draft your sections by Fri Dec 11, review another member's section Sat Dec 12, rehearse Sun Dec 13 and Mon Dec 14.
- Never fix a bug in someone else's file: open an issue with the command that reproduces it.
