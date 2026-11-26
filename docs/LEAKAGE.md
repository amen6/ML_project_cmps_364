# Leakage rules (read before you train, tune or evaluate anything)

**Leakage** means the model sees, during training or tuning, something it is later tested on.
It is like a student who saw the exam paper the night before: a high score means nothing.
An examiner will look for it first, and one leak can invalidate a whole results table.
Each rule has an owner who enforces it in code. Rules 15–19 came with the data plan of Nov 25
([DECISIONS.md](DECISIONS.md) D1–D18), rule 20 with the team split (D19).

## The rules

| # | Rule | Why | Enforced by |
|---|---|---|---|
| 1 | The Arab dishes are split **once, by source**: the 30 LU-measured dishes are the test set, the 71 AUB-book training dishes the training set (`data/manual/split.json`), frozen at gate 1 | every other rule depends on a fixed test set | `tests/test_manual_data.py`; Member 4 tags `gate1-data` |
| 2 | Every human test question is about a **test dish**. No test dish appears in M2's training or validation questions | otherwise M2 memorises the answers | `08_gen_m2_data.py` fails if a test dish appears (Member 3) |
| 3 | The test sets are written from the **sources** (LU tables, rule table, LU ingredient lists read by hand), never from our graph or the LLM extraction | otherwise graph errors become "correct" answers | Member 4 (verdict guide) |
| 4 | Test sets are **frozen before any model is trained** (tag `gate1-data`) | no tuning against the test set | Member 4 |
| 5 | **Dish nutrient levels are labels, never edges** in M1's graph | if the answer is an edge, the GNN can read it instead of predicting it | `schema.in_gnn_graph()`; `graph/to_pyg.py` (Member 2) |
| 6 | **No M1 run** (main, CV or Arab-only) ever sees the 30 test dishes' levels | they are the RQ1 test labels | `06_train_m1.py` (Member 2) |
| 7 | Every extracted triple is scored by a model that **did not train on it** (5 folds: train on 4, score the 5th) | otherwise M1 just recognises triples it saw | `07_detect_repair.py` (Member 2) |
| 8 | Link prediction hides 20% of Arab `contains` edges **together with their reverse edges** | the reverse edge would give the answer away | `graph/to_pyg.py` (Member 2) |
| 9 | M2 only uses `m1_node_embeddings` from the **main M1 model** (seed 0), never from a 5-fold CV run | one fixed, clean source of embeddings | `configs/m2.yaml: stage2.m1_embeddings_seed`; `paths.yaml` keeps CV runs in a separate folder (Member 3) |
| 10 | FNDDS ingredient **gram weights and nutrient values are never M1 inputs**; `fndds_dishes` keeps ingredient ids and levels only | the labels were computed from them | `02_prepare_recipes.py` (Member 2) |
| 11 | All tuning (the 8-setting grid, the repair threshold, early stopping) uses **validation data or injected corruptions only**, never the test dishes, the FNDDS test split or `triples_labeled` | tuning on the test set is training on it | Members 2 and 3 |
| 12 | **No one labels data for a model they train**: Member 1 labels triples (M1 is Member 2's); Members 4 and 2 write the test questions (neither trains the retriever; M1 is tuned on validation only, rule 11) | removes unconscious bias | everyone |
| 13 | Extraction is **frozen after gate 1**: no fixing triples by hand | M1 is evaluated on catching those errors | Member 1 |
| 14 | All four systems use the **same LLM, prompt, temperature 0 and k = 5 facts** | so differences come from retrieval and the graph | `foodkg.llm`, `configs/llm.yaml` (Member 4) |
| 15 | **No FNDDS food may be an Arab dish**: any food whose description contains an alias of any of the 101 dishes is dropped and logged (`fndds_excluded`, reviewed once by Members 1 and 2) | an American "hummus" with its USDA levels would teach M1 a test dish | `02_prepare_recipes.py` (Member 2) |
| 16 | The AUB book rows of test dishes (`use = calculator_only`) and the two near-duplicates (book 22, 50) **never become training dishes, labels or edges**; test dishes' book rows feed only the calculator baseline | the book's hummus is the test set's hummus | `tests/test_manual_data.py`; `04_build_graph.py`, `03b_calc_values.py` (Member 1) |
| 17 | A test dish's graph facts come from LU only: levels from the LU values, ingredients from the extraction of its LU list | one source per test dish, the same one the test writers read | `04_build_graph.py` (Member 1) |
| 18 | `calc_link_overrides.csv` changes **only the calculator's inputs**, never graph edges | rule 13 must still hold for the graph | `03b_calc_values.py` reads it; `04_build_graph.py` must not (Member 1) |
| 19 | The **FNDDS test split** (10%, seed 42) is never used for training, early stopping or tuning | it is the second level test (D8) | `06_train_m1.py` (Member 2) |
| 20 | **Who reads the test questions, and when:** Amen and Jouni write them; **Jad** reads them only after the extraction is frozen (gate 1) **and** his 40 blind answers are in (Mon Nov 30); **Moussa** reads none, and no run file, until the final M2 checkpoints are in `configs/m2.yaml` (Sun Dec 6). Both hide them in every clone with `tools/hide_test_set.sh`. Nobody posts a test question, reference or single answer in the team chat, issues, PRs, calls or the Claude project before Dec 6; the test-set PR is reviewed by Jouni; `foodkg.llm`'s cache stores no prompts. Development uses the dev questions (training dishes) | M2's templates and the answer prompt must not be fitted to the test questions; the extraction must not be fitted to them; blind answers must be blind | `tools/hide_test_set.sh`; [COORDINATION.md §9](COORDINATION.md#9-keeping-the-test-set-secret-leakage-rule-20) (Amen) |

## What is allowed (and why it is not leakage)

- **The graph stores the test dishes' LU levels and ingredients.** The system answers test
  questions from them: that is the task. M1 hides those levels from itself in every run
  (rule 6), and the "predicted levels" ablation hides them from the system too.
- **Test dishes are nodes in M1's graph** (with their `contains` edges, without levels). That
  is ordinary transductive learning: the inputs are visible, the labels are not.
- **Text RAG passages include test dishes.** Same information as the graph, so the
  comparison is fair.
- **Calculated training labels use human-checked links** (rule 18). Labels should be as right
  as we can make them; what M1 is tested on (finding wrong extracted links) is the graph,
  which keeps the LLM's links untouched.
- **Similar but different dishes in training** (e.g. book 49 green-bean stew with meat vs the
  test dish loubieh bi zeit, or kafta vs kafta bi batata). Learning from related dishes is
  exactly what M1 is for; only the *same* dish is excluded (rules 15, 16).

## Before you merge a pull request that trains or evaluates

Tick the leakage box in the PR template. If you are unsure whether something leaks, open an
issue with the `decision` label and ask the team before you run it, not after.
