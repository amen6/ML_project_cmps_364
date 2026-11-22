# Leakage rules (read before you train, tune or evaluate anything)

**Leakage** means the model sees, during training or tuning, something it is later tested on.
It is like a student who saw the exam paper the night before: a high score means nothing.
An examiner will look for it first, and one leak can invalidate a whole results table.
These rules come from the plan; each has an owner who enforces it in code.

## The rules

| # | Rule | Why | Enforced by |
|---|---|---|---|
| 1 | The Arab dishes are split **70/30 once** (`data/manual/split.json`, seed 42) and the split is frozen at gate 1 | every other rule depends on a fixed test set | Member 1 makes it; Member 4 tags `gate1-data` |
| 2 | Every human test question is about a **test (30%) dish**. No test dish appears in M2's training or validation questions | otherwise M2 memorises the answers | `08_gen_m2_data.py` fails if a test dish appears (Member 3) |
| 3 | The test sets are written from the **sources** (tables, rules, recipe text read by hand), never from our graph or the LLM extraction | otherwise graph errors become "correct" answers | Member 4 (verdict guide) |
| 4 | Test sets are **frozen before any model is trained** (tag `gate1-data`) | no tuning against the test set | Member 4 |
| 5 | **Dish nutrient levels are labels, never edges** in M1's graph | if the answer is an edge, the GNN can read it instead of predicting it | `schema.in_gnn_graph()`; `graph/to_pyg.py` (Member 2) |
| 6 | M1 never sees the **test dishes' levels** in its main training run | they are the RQ1 test labels | `06_train_m1.py --mode main` (Member 2) |
| 7 | Every extracted triple is scored by a model that **did not train on it** (5 folds: train on 4, score the 5th) | otherwise M1 just recognises triples it saw | `07_detect_repair.py` (Member 2) |
| 8 | Link prediction hides 20% of Arab `contains` edges **together with their reverse edges** | the reverse edge would give the answer away | `graph/to_pyg.py` (Member 2) |
| 9 | M2 only uses `m1_node_embeddings` from the **main 70/30 M1 model** (seed 0), never from a 5-fold CV run | the CV runs trained on test-dish levels in 4 of 5 folds, so their embeddings would carry test labels into M2 | `configs/m2.yaml: stage2.m1_embeddings_seed`; `paths.yaml` keeps CV runs in a separate folder (Member 3) |
| 10 | Recipe1M+ per-ingredient **weights and nutrient values are never M1 inputs** | the labels were computed from them | `02_prepare_recipes.py` keeps only ingredient ids (Member 2) |
| 11 | All tuning (the 8-setting grid, the repair threshold, early stopping) uses **validation data or injected corruptions only**, never the test dishes or `triples_labeled` | tuning on the test set is training on it | Members 2 and 3 |
| 12 | **No one labels data for a model they train**: Member 1 labels triples (M1 is Member 2's); Member 4 writes test questions | removes unconscious bias | everyone |
| 13 | Extraction is **frozen after week 1**: no fixing triples by hand | M1 is evaluated on catching those errors | Member 1 |
| 14 | All four systems use the **same LLM, prompt, temperature 0 and k = 5 facts** | so differences come from retrieval and the graph | `foodkg.llm`, `configs/llm.yaml` (Members 3, 4) |

## What is allowed (and why it is not leakage)

- **The graph stores the test dishes' table levels and ingredients.** The system answers test
  questions from them: that is the task. M1 hides those levels from itself during training
  (rule 6), and the "predicted levels" ablation hides them from the system too.
- **The 5-fold CV runs see test-dish levels in 4 of 5 folds.** Each dish's CV prediction comes
  from the one fold where it was hidden, so the CV score is clean. Only the *embeddings* of
  those runs must not travel to M2 (rule 9).
- **Text RAG passages include test dishes.** Same information as the graph, so the
  comparison is fair.

## Before you merge a pull request that trains or evaluates

Tick the leakage box in the PR template. If you are unsure whether something leaks, open an
issue with the `decision` label and ask the team before you run it, not after.
