# Coordination: who needs what from whom, when, and how we talk

The plan for each person is in their playbook ([docs/members/](members/README.md)). This page
is the glue between the four plans: the team, the channels, every hand-off with what to do
when it is late, the day-by-day calendar, gate days, decisions, and how we keep the test set
secret from the people who must not see it.

---

## 1. The team

| # | Name | Workstream | Branch | GitHub label | Reviews the PRs of | Gate captain | Report sections | Slides |
|---|---|---|---|---|---|---|---|---|
| 1 | **Jad** | Data and knowledge graph | `data-kg` | `member-1` | Amen (not his test-set PR); Moussa's LU-check PR | Gate 2 (Thu Dec 3) | abstract, 1 introduction, 3 data and graph, 8 worked examples, 9 limitations | 1–5, 12 (demo) |
| 2 | **Jouni** | M1, the GNN | `m1-gnn` | `member-2` | Jad; and Amen's test-set PR | Gate 3 (Tue Dec 8) | 4 M1, 7 RQ1 results | 6–7 |
| 3 | **Moussa** | M2 and the question path | `m2-retriever` | `member-3` | Jouni | `v1.0` (Mon Dec 14) | 2 related work, 5 M2 and the answer step, 7 RQ2 results | 8–9 |
| 4 | **Amen** | Systems and evaluation | `qa-eval` | `member-4` | Moussa | Gate 1 (Sun Nov 29) | 6 experimental setup, 7 RQ3 and ablations, 10 conclusion | 10–11, 13–14 |

Codes for `checked_by`, `typed_by`, `labeler` columns: **M1** = Jad, **M2** = Jouni,
**M3** = Moussa, **M4** = Amen.

---

## 2. Channels

| Channel | Who | What goes there |
|---|---|---|
| **Team chat "P12"** (WhatsApp) | all four | daily updates, hand-offs, "merged, please merge main", blockers, call times. **Never** a test question, a reference or a single test answer (rule 20). |
| **Test-set chat "P12 test set"** | Amen, Jouni; Jad from Mon Nov 30 after his blind answers; Moussa never | everything about the test questions and references |
| **GitHub issues** | all | one issue per task (already created by `tools/setup_github.sh`); bugs in someone else's file (Bug template); `blocked` and `decision` labels |
| **GitHub pull requests** | all | every change; reviews ([GIT_WORKFLOW.md](GIT_WORKFLOW.md)) |
| **Google Drive `P12-data`** | Jad owns, all Editors | every large or generated file ([DATA_CONTRACTS.md](DATA_CONTRACTS.md)); code reaches it only through `foodkg.config.path` |
| **Sheet "P12 recipes"** (in `P12-data`) | all edit | the transcribed book recipes and the 30 LU lists → exported to `raw/arab_recipes.csv` |
| **Sheet "P12 test questions"** | Amen owns; shared with Jouni only (Jad from Mon Nov 30, Moussa never) | the test questions, consistency rewordings, unanswerable questions, allergen table |
| **Sheet "P12 blind 40"** | Amen → Jad | 40 test questions, text only, no references |
| **Sheet "P12 triples"** | Jad owns; Amen labels 50 | the 200 sampled triples to label |
| **Sheet "P12 gold"** | Amen and Jad, from Tue Dec 1 | gold paths to check per test question |
| **Sheet "P12 ratings"** | Amen owns; all rate | the blinded traceability ratings (Dec 7–8) |
| **OneDrive `P12-data`** (Jad's AUB OneDrive) | all read | book photos, `OCR text/`, `recipe_photo_index.csv` |
| **Google Doc "P12 report", Slides "P12 slides"** | Jad creates Wed Dec 9; all write | the report and the talk ([report/README.md](../report/README.md)) |
| **Claude project** | all | ask for help freely, but never upload test questions or test answers to its files |

Google Drive needs a Google account: share `P12-data` with everyone's Gmail address.

---

## 3. Daily update (by 10 pm)

One message per person in the team chat, three parts:

```
[Jouni] done: 02 FNDDS prep, PR #14 · next: to_pyg masks · blocked: waiting for usda_foods
```

- **Blocked?** Also open an issue with the `blocked` label and @-mention the person. They
  answer within 4 hours during the day.
- **Blocked more than half a day?** Use the fallback in the hand-off table below, say so in
  the chat, and keep going. Nobody waits.
- **Ahead of plan?** Say so: the people with the heaviest first days (Jad, Amen) take help.

---

## 4. Every hand-off, and what to do if it is late

"Merged" = on `main` through a PR. "Drive" = written to `P12-data` at its path name.
Times are 8 pm unless written.

| When | What | From → to | Where | If it is late, the receiver… |
|---|---|---|---|---|
| Thu Nov 26 | LLM wrapper `foodkg.llm` + frozen `configs/llm.yaml` | Amen → all | merged | codes against the interface with the fake LLM (`llm.set_fake`); runs when it lands |
| Thu Nov 26 | SR Legacy download | Jad → Jad | Drive `usda_raw_dir` | — |
| Thu Nov 26, 2 pm | FNDDS + ARS downloads | Jouni → Jad | Drive `fndds_raw_dir`, `fndds_ingredient_values` | Jad builds `usda_foods` from SR Legacy alone (`value_source = sr_legacy`) and adds the FNDDS part when they land |
| Thu Nov 26 | `usda_foods` | Jad → Jouni, Jad | Drive | Jouni writes 02 on his fixture and runs it when it lands |
| Thu Nov 26, 6 pm | 30 LU rows of `arab_dish_nutrients.csv` checked | Moussa → Jad, Amen, Jouni | merged | Amen and Jouni write questions now and compute references after the merge |
| Thu Nov 26 | 91 book rows checked; dish list and split frozen | Jad → all | merged | — |
| Fri Nov 27, 6 pm | `foodkg.graph.io.load_graph`, `foodkg.data.arab` | Jad → Jouni, Moussa, Amen | merged | reads the toy-graph CSVs with pandas behind a one-line stand-in, swaps it after the merge |
| Fri Nov 27, 10 pm | `arab_recipes.csv`: 94 book recipes + 30 LU lists, every line checked | all → Jad | Drive `arab_recipes` | Jad starts extraction with the checked quarters; the rest follow Saturday morning |
| Fri Nov 27 | `rules.csv` (checked by Jad) + `docs/VERDICT_GUIDE.md` final | Amen → Jad, Jouni, Moussa | merged | suitability references wait; Moussa's tests use two placeholder rules |
| Fri Nov 27 | `fndds_dishes`, `fndds_excluded`; the `arab_dish_match` list reviewed with Jad | Jouni → Jad | Drive | Jad builds the Arab part of the graph first |
| Sat Nov 28, noon | partial graph: FNDDS dishes, ingredients, their levels and allergens | Jad → Jouni | Drive `nodes`, `edges` | Jouni keeps coding on the toy graph and runs on real data Sunday |
| Sat Nov 28, 3 pm | `qa.normalize`, `qa.link`, `graph.paths`, `qa.prompt`, `qa.answer` | Moussa → Amen | merged | Amen tests his scorer with fixed fake answers |
| Sat Nov 28, 6 pm | 20 dev questions (training dishes) | Amen → Moussa, Jad | merged `data/dev/questions.jsonl` | Moussa tunes the prompt on his generated questions |
| Sat Nov 28 | `calc_values` (labels for 71 training dishes; baseline for 20 test dishes) | Jad → Jouni, Amen | Drive | graph v0 carries book fat only for training dishes; calculated levels added Monday (Jad tells Jouni) |
| Sat Nov 28 | `allergen_map.csv` | Jad → Jad, Moussa | merged | Moussa's allergen templates use the toy graph |
| Sun Nov 29, noon | allergen table + ~50 allergen + ~50 two-constraint questions | Jouni → Amen | sheet "P12 test questions" | questions not finished by 6 pm are dropped (nothing is added after gate 1) |
| **Sun Nov 29, 4 pm** | graph v0 (`nodes`, `edges`, `graph_stats`), extraction frozen | Jad → all | Drive + merged | Gate 1 slips by the delay; Jouni and Moussa use the partial graph meanwhile |
| **Sun Nov 29, 6 pm** | test-set PR (`data/test/`): reviewed by Jouni | Amen → Jouni | merged | the captain (Amen) delays the tag, never the content rules |
| **Sun Nov 29, 8 pm** | **Gate 1**: tag `gate1-data`; skeleton runs | Amen (captain) | tag | — |
| Mon Nov 30, noon | 40 blind answers | Jad → Amen | merged `blind_answers` | Amen scores without them and adds the agreement later |
| Mon Nov 30, 8 pm | `triples_labeled.csv` (200 triples) | Jad → Jouni, Amen | merged | Jouni reports error detection on corruptions first |
| Mon Nov 30 | `m2_train`, `m2_val` | Moussa → Moussa | Drive | — |
| **Tue Dec 1** | first `m1_node_embeddings` (seed 0), `m1_level_predictions` | Jouni → Moussa, Amen | Drive | Moussa trains stage 1 (needs no M1); Amen runs on graph v0 |
| Wed Dec 2 | first `edges_repaired` (from the 5-fold runs) | Jouni → Amen | Drive | Amen runs on graph v0 |
| Tue Dec 1 | `passages` | Jad → Amen | Drive | Amen builds the index on 5 hand-written passages |
| Tue Dec 1 | `graph.paths.gold_paths` | Moussa → Amen, Jad | merged | Amen and Jad fill gold ids by hand for the first 20 questions |
| Wed Dec 2 | stage-1 retriever (checkpoint + ranker code) | Moussa → Amen | Drive `m2_encoder` + merged | Amen runs "ours" with the untrained encoder as a stand-in |
| Wed Dec 2 | `gold_edge_ids` and `missing` in `questions.jsonl` | Amen + Jad | merged | the oracle runs on the questions already done |
| **Thu Dec 3, 8 pm** | **Gate 2**: all four systems on the full test set; first table; LLM decision; tag `gate2-pipeline` | Jad (captain), Amen | tag | — |
| **Fri Dec 4, 10 pm** | **final M1 outputs (seed 0)**: embeddings, `edges_repaired`, `m1_level_predictions` | Jouni → Moussa, Amen | Drive | Moussa finishes stage 2 on the Dec 1 embeddings and says so in the report |
| **Sun Dec 6, 6 pm** | **final M2 checkpoints** (seeds 0–2) in `configs/m2.yaml` | Moussa → Amen | merged | Amen runs "ours" with the latest checkpoint and notes it |
| Sun Dec 6 | all M1 metrics (`m1_*.json`, every seed and baseline) | Jouni → Amen | merged | tables are regenerated once they land |
| Mon Dec 7 | every system run; 50 blinded answers per system in "P12 ratings" | Amen → all | merged + sheet | — |
| Mon Dec 7 | `retrieval_run` on the test questions (4 variants × 3 seeds) | Moussa → Amen | merged | Recall@5 table waits |
| **Tue Dec 8, 2 pm** | 55 ratings each | all → Amen | sheet | the missing rater's 50 answers are rated by the others |
| **Tue Dec 8, 8 pm** | **Gate 3**: every table from a clean session; tag `gate3-results` | Amen → Jouni (captain) | tag | — |
| Thu Dec 10 → Mon Dec 14 | report and slides ([§5](#5-calendar-day-by-day)) | all | Doc, Slides, `report/` | — |

---

## 5. Calendar, day by day

| Day | Jad (1) | Jouni (2) | Moussa (3) | Amen (4) |
|---|---|---|---|---|
| **Thu Nov 26** | Drive folder; SR Legacy; check 91 book rows; `usda.py` + 01 → `usda_foods`; recipe sheet + 30 LU lists; email the instructor; type photos 1–7 | FNDDS + ARS downloads (by 2 pm); `fndds.py` reading; type photos 8–14 | check 30 LU rows (PR by 6 pm) and the 30 LU lists in the sheet; `aliases.csv`; `normalize.py`; type photos 15–22 | repo settings + `setup_github.sh`; `llm.py` (merged by 8 pm); vLLM try; draft `rules.csv`; type photos 23–29 |
| **Fri Nov 27** | `graph/io.py` + `data/arab.py` (6 pm); check photos 8–14; export `arab_recipes` (10 pm); extraction prompt on 5 recipes; review the FNDDS match list; check `rules.csv` | 02 → `fndds_dishes`; match list with Jad; check photos 15–22 | `link.py`; `paths.py` on the toy graph; check photos 23–29 | `rules.csv` + verdict guide final; dev questions; start level and suitability questions; check photos 1–7 |
| **Sat Nov 28** | 03 on all recipes, spot-check 20 links; partial graph (noon); 03b → `calc_values`, fat-check list; `allergen_map.csv` | 05 node features; `to_pyg.py`; most-frequent + MLP baselines; allergen table + questions | `prompt.py` + `answer.py` (3 pm); templates; skeleton with Amen | converter + `llm_only.py` + first scorer; questions; skeleton with Moussa |
| **Sun Nov 29 · Gate 1** | 04 → graph v0 (4 pm); extraction frozen | first R-GCN on FNDDS with `--resume`; questions to Amen (noon); review the test-set PR | skeleton on graph v0; `gen_questions.py` | test-set PR (6 pm); gate checklist; tag `gate1-data` |
| **Mon Nov 30** | blind answers first; then `hide_test_set.sh off`; label 200 triples | joint graph; the 8-setting grid | 08 → `m2_train`, `m2_val`; BM25 + untrained rankers | blind-answer agreement; double-label 50 triples; `text_rag/index.py`; systems |
| **Tue Dec 1 · sync** | `passages`; gold-path check with Amen | first embeddings and level predictions; link prediction | `retrieve.py`; `gold_paths`; stage 1 | text RAG on passages; `graph_rag.py`; `score.py` |
| **Wed Dec 2** | gold ids; demo skeleton | 5-fold runs; 07 v1 → first `edges_repaired` | stage-1 retriever → Amen; stage 2 code | 11 for all systems; bootstrap, McNemar; tables v1 |
| **Thu Dec 3 · Gate 2** | captain: fresh-Colab run of 11; tag `gate2-pipeline` | calculator baseline; M1 v1 metrics | stage 2 v1 on the Dec 1 embeddings | first results table; LLM decision |
| **Fri Dec 4** | extraction quality numbers; demo on the real pipeline | **final M1 seed 0** → outputs (10 pm) | stage 2 on the final embeddings | final LLM-only and text-RAG runs; `errors.py` |
| **Sat Dec 5** | worked-example drafts; check M1's replacements | seeds 1–2, baselines, Arab-only, with/without FNDDS | stages 1 + 2, seeds 0–2; choose on `m2_val` | traceability check; tables code complete |
| **Sun Dec 6** | demo + 2-minute backup video | all `m1_*.json` merged | **final checkpoints** (6 pm); then `hide_test_set.sh off` | prepare the final runs |
| **Mon Dec 7** | worked examples on the final runs | errors caught and fixed; RQ1 figures | 10 on the test questions; error analysis | all final runs; blinded export (evening) |
| **Tue Dec 8 · Gate 3** | 55 ratings (2 pm) | 55 ratings; captain: clean-session tables, tag `gate3-results` | 55 ratings; RQ2 numbers | 55 ratings; tables from a clean session (6 pm) |
| **Wed Dec 9** | create "P12 report" and "P12 slides" with the section list | outline your sections | outline | outline |
| **Thu Dec 10** | drafts of your sections | drafts | drafts | drafts |
| **Fri Dec 11** | review Jouni's sections | review Moussa's | review Amen's | review Jad's |
| **Sat Dec 12** | polish; every number checked against `results/tables/` | same | same | same |
| **Sun Dec 13** | timed rehearsal (all) | | | |
| **Mon Dec 14** | submit | | captain: clean repo, tag `v1.0`, release | |

---

## 6. Gate days

Each gate is a **30-minute call at 8 pm**:
1. The captain shares the checklist result (fresh Colab, `pytest -q`, the gate's runs).
2. Each member, two minutes: what is done against the gate list, what is not, the plan.
3. Decisions (each one written into `docs/DECISIONS.md` the same evening).
4. The captain tags (or says what blocks the tag and when it will happen).

Show **aggregate numbers only** before Sun Dec 6 (Moussa is in the call): no individual
test question, reference or answer.

---

## 7. Decisions

- Your own workstream: you decide, and log anything the report should mention in
  `docs/DECISIONS.md` (a row in your PR).
- Something that changes another member's input or output: open an issue with the
  `decision` label (question, options, **your default**). The affected owner answers within
  24 hours; no answer means the default stands. Record it in `docs/DECISIONS.md`.
- A change to the plan itself (data, models, evaluation): the next gate call decides.
- Defaults that already hold: whatever the playbooks, `DATA_CONTRACTS.md` and the configs say.

---

## 8. Helping someone (without breaking ownership)

You never edit someone else's files on your own branch. To help, branch from **their** branch
and open a PR **into their branch**; they review and merge it:

```bash
git fetch origin
git checkout -b help/allergen-map-draft origin/data-kg     # their branch
# ... your work ...
git push -u origin help/allergen-map-draft                  # PR: base = data-kg (not main)
```

Most useful help in the first days: Moussa drafting the allergen map for Jad on Saturday
(no test data involved), Jouni and Amen cross-checking each other's test questions.

If someone is sick or away for more than a day, their **reviewer** takes over their next
hand-off (the reviewer knows the contract best) and the team re-plans at the next call.

---

## 9. Keeping the test set secret (LEAKAGE rule 20)

| Who | May see the test questions and references | How it is enforced |
|---|---|---|
| Amen, Jouni | always (they write them) | — |
| Jad | from Mon Nov 30, after he hands in his 40 blind answers | `bash tools/hide_test_set.sh member1` in every clone until then; not in the test-set chat or sheet |
| Moussa | from Sun Dec 6, after his final checkpoints are merged | `bash tools/hide_test_set.sh member3` in every clone until then (also hides `results/runs/`); not in the test-set chat or sheet |

- No test question, reference or single answer in the team chat, issues, PR descriptions,
  commit messages, calls or the Claude project before Sun Dec 6.
- Amen's PRs before gate 1 contain no test question (his tests use invented questions about
  training dishes); the test-set PR is reviewed by Jouni.
- `foodkg.llm`'s cache stores only hashes and outputs, never prompts, so the shared cache
  on Drive cannot reveal a question.
