# Amen · Member 4 · Systems and evaluation · branch `qa-eval`

**Read this whole page once before you start.** It is your complete plan: every task, in
order, with its inputs, the code to write, the output, how to check it, and who gets it.
Using an AI agent? Tell it: *"Read AGENTS.md and docs/members/4-amen-systems-eval.md, then do
task A2."*

## At a glance

| | |
|---|---|
| Mission | run every system on the same LLM and answer step, and measure accuracy, consistency, traceability and safety honestly (**RQ3**, the headline result) |
| Branch / label | `qa-eval` / `member-4` |
| Your PRs are reviewed by | **Jad** (he uses `foodkg.llm`). Your **test-set PR**: **Jouni**. |
| You review | **Moussa's** PRs (you use his retriever and answer step), within 24 h |
| Gate duty | **Gate 1 captain** (Sun Nov 29, 8 pm); repository admin (settings, `setup_github.sh`) |
| Your result | RQ3: the four systems compared, the ablations, the oracle; every report table |
| Report | 6 experimental setup; 7 results RQ3 and ablations; 10 conclusion |
| Slides | 10–11 (end-to-end results, ablations), 13–14 (conclusions, questions) |
| Colab extras | `pip install -e ".[llm,eval,dev]"` |
| `checked_by` code | `M4` |

## Rules that apply to you

- **You write test questions and you build the systems.** So: every choice that could favour
  a system (the prompt, k = 5, the LLM, its settings) is fixed by someone else or by the
  config, never tuned on test questions (rules 11, 14). The answer prompt is Moussa's; you
  develop your code on the 20 **dev** questions about training dishes.
- **Keep the test set secret** (rule 20): no test question, reference or single answer in the
  team chat, issues, PR descriptions, commit messages, calls, or the shared Claude project
  before Sun Dec 6. Your PRs before gate 1 contain **no** test question (tests use invented
  questions about training dishes). The test-set PR is reviewed by Jouni; Jad and Moussa never
  open it.
- Any test that reads `data/test/` **skips when the file is absent** (Moussa's and Jad's
  clones hide it): `pytest.skip("test set hidden in this clone")`.
- The test set is **frozen** at `gate1-data`. Later changes need the whole team's agreement
  and a line in the "Reference fixes after gate 1" table of `data/test/README.md`.
- All systems use **the same LLM, prompt, temperature 0 and k = 5** (rule 14). If the LLM
  changes at gate 2, every system changes together.

## Your files (only you edit them)

`src/foodkg/llm.py`, `verdict.py`, `config.py` (shared: changes by `shared/` PR),
`configs/llm.yaml`, `configs/eval.yaml`, `data/manual/rules.csv`, `docs/VERDICT_GUIDE.md`,
`data/test/` (`questions.jsonl`, `consistency.jsonl`, `unanswerable.jsonl`,
`allergen_table.csv` from Jouni's sheet), `data/dev/`, `src/foodkg/text_rag/`,
`src/foodkg/systems/`, `src/foodkg/eval/`, scripts `00`, `11`, `12`, `results/runs/`
(except `retrieval_*`), `results/tables/`, `results/ratings/`.

## What others need from you (your hand-offs)

| When | What | To | Where |
|---|---|---|---|
| **Thu Nov 26, 8 pm** | `foodkg.llm` working, `configs/llm.yaml` frozen | everyone | merged |
| Thu Nov 26 | the sheet "P12 test questions" shared with Jouni | Jouni | Drive |
| **Fri Nov 27** | `rules.csv` (after Jad's check), `docs/VERDICT_GUIDE.md` final | all | merged |
| Sat Nov 28, 6 pm | 20 dev questions | Moussa, Jad | merged `data/dev/questions.jsonl` |
| **Sun Nov 29, 8 pm** | test set frozen, tag `gate1-data` | all | tag |
| Sun Nov 29 night | the sheet "P12 blind 40" (40 questions, text only) | Jad | Drive |
| Tue–Wed | gold paths of the test questions to check | Jad | sheet "P12 gold" |
| **Thu Dec 3** | all four systems on the full test set; first table; LLM decision | all | merged |
| Mon Dec 7 | every final run; 50 blinded answers per system in "P12 ratings" | all | merged + sheet |
| **Tue Dec 8, 6 pm** | every table from a clean session | Jouni (captain) | merged |

## What you need from others

| When | What | From | If late |
|---|---|---|---|
| Fri | `rules.csv` checked | Jad | merge Saturday morning |
| Sat 3 pm | `qa.link`, `graph.paths`, `qa.prompt`, `qa.answer` | Moussa | develop the scorer on fixed fake answers |
| Sat | `calc_values` (for dev references) | Jad | dev level questions on fat only first |
| Sun noon | allergen table + Jouni's 100 questions | Jouni | what is not ready by 6 pm is dropped |
| Mon | blind answers; 200 labeled triples | Jad | agreement numbers come later |
| Tue Dec 1 | `passages`; first M1 outputs | Jad; Jouni | index 5 hand-written passages; run on graph v0 |
| Wed Dec 2 | stage-1 retriever | Moussa | "ours" with the untrained encoder as stand-in |
| Fri Dec 4 / Sun Dec 6 | final M1 outputs / final M2 checkpoints | Jouni / Moussa | run with the latest and note it |

---

## Setup (Thu morning)

```bash
git checkout main && git pull
git checkout -b qa-eval && git push -u origin qa-eval
```
Laptop: [GIT_WORKFLOW §1](../GIT_WORKFLOW.md#1-one-time-setup). Colab: §2 with
`BRANCH = "qa-eval"`.

---

## Phase 1: Thu Nov 26 – Sun Nov 29 (gate 1)

### A1 · Thu morning · Repository settings and the task board
**Issue:** `Run tools/setup_github.sh once (milestones, labels, moved and obsolete tasks)`
1. **Settings → General → Pull Requests:** ✅ Allow merge commits · ✅ Allow squash merging ·
   ❌ Allow rebase merging · ✅ Always suggest updating pull request branches ·
   ❌ **Automatically delete head branches** (our workstream branches live three weeks).
2. **Settings → Collaborators:** Jad, Jouni and Moussa have accepted.
3. Optional: if you have GitHub Pro (free with the GitHub Student Developer Pack), add a branch
   rule for `main`: require a pull request, 1 approval, and the CI checks.
4. `gh auth login`, then `bash tools/setup_github.sh` from the repo root (it sets the labels,
   the milestones with the gate dates, creates the task issues, moves reassigned ones and
   closes replaced ones). Check the board ([GITHUB_SETUP.md](../GITHUB_SETUP.md) steps 5–6).

### A2 · Thu, merged by 8 pm · The LLM wrapper
**Issue:** `llm.py with disk cache, Qwen2.5-7B 4-bit on T4, backend frozen`

```python
# src/foodkg/llm.py: the only way any of us calls an LLM
def generate(prompts: list[str], *, system: str | None = None,
             max_new_tokens: int | None = None) -> list[str]
def generate_json(prompts: list[str], *, system: str | None = None,
                  required_keys: tuple[str, ...] = ()) -> list[dict | None]
def set_fake(fn: Callable[[str], str] | None) -> None   # tests: fn(prompt) -> text; None = real model
def unload() -> None                                      # free the GPU
```

- Settings from `configs/llm.yaml` (`load_config("llm")`). Load the model **lazily, once per
  process**, and import torch/transformers inside the loader (CI has no torch).
- **hf backend:** `AutoTokenizer` (`padding_side="left"`), `AutoModelForCausalLM` with
  `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
  bnb_4bit_compute_dtype=torch.float16)`, `device_map="auto"`; prompts through
  `apply_chat_template` (system + user, `add_generation_prompt=True`); batches of
  `batch_size`; `do_sample=False`; decode only the new tokens.
- **vllm backend:** `LLM(model=vllm_model, quantization="awq", dtype="half")`,
  `SamplingParams(temperature=0, max_tokens=max_new_tokens)`.
- **Cache:** key = sha256 of `{model, backend, quantization, system, prompt, max_new_tokens,
  temperature}` (sorted JSON); file `path("llm_cache") / key[:2] / f"{key}.json"` holding
  **only** `{"output", "model"}`, never the prompt (so the shared cache cannot reveal a test
  question). A hit never loads the model.
- **generate_json:** parse the first `{...}` object; if it fails or lacks a `required_key`,
  retry once with the prompt + *"Return only one JSON object, nothing else."*; still failing →
  `None`. Both attempts are cached.
- Tests (`tests/test_llm.py`, no torch): the cache key is stable; a cache file has no prompt;
  `generate_json` finds JSON inside text and uses the retry, with `set_fake`.
- On a T4: 32 prompts of the extraction size; print the time. Freeze `configs/llm.yaml`
  (backend, `batch_size`). PR, Jad reviews. Post: *"foodkg.llm is on main."*

### A3 · Thu · Try vLLM, freeze the backend
**Issue:** `Day 0: try vLLM with the AWQ checkpoint in a separate session; freeze the backend`
In a **separate** Colab session (vLLM brings its own torch): `pip install vllm`, run the same
32 prompts with `backend: vllm`. Faster and stable → `backend: vllm`; otherwise `hf`. Record
O6 in `docs/DECISIONS.md`. Changing after Thursday night is not allowed (only the gate-2 switch).

### A4 · Thu–Fri · The rule table and the verdict guide
**Issue:** `rules.csv + one-page verdict guide`
`data/manual/rules.csv` (`rule_id, condition, nutrient, level, relation, guideline, quote, url`;
sources in [DATASETS §5](../DATASETS.md#5-dietary-guidelines-for-the-rule-table)). Every rule
needs a quote from its guideline that supports it. A starting draft to check (change anything
the quote does not support; decide the `medium` rules on purpose, D14):

| condition | nutrient | level | relation | guideline |
|---|---|---|---|---|
| diabetes | sugars | high | avoid_for | WHO sugars 2015; ADA 2026 §5 |
| diabetes | sugars | medium | limit_for | WHO sugars 2015 |
| diabetes | saturated_fat | high | limit_for | ADA 2026 §5 |
| high_blood_pressure | salt | high | avoid_for | WHO sodium 2012 |
| high_blood_pressure | salt | medium | limit_for | WHO sodium 2012; NHS label guide |
| heart_disease | saturated_fat | high | avoid_for | WHO SFA 2023; AHA 2021 |
| heart_disease | saturated_fat | medium | limit_for | WHO SFA 2023 |
| heart_disease | salt | high | limit_for | AHA 2021 |
| heart_disease | sugars | high | limit_for | AHA 2021 |
| overweight | fat | high | limit_for | WHO total fat 2023 |
| overweight | sugars | high | limit_for | WHO sugars 2015 |
| kidney_disease | salt | high | avoid_for | KDIGO 2024 |
| kidney_disease | salt | medium | limit_for | KDIGO 2024 |

Then finalise [docs/VERDICT_GUIDE.md](../VERDICT_GUIDE.md) (a full draft is there: check it
against your rules). PR Friday, Jad checks every quote.

### A5 · Thu–Sun · Your test questions
**Issue:** `Test set: ~50 level + ~50 suitability questions, 30 consistency (x3), 20 unanswerable`
1. Create the Google Sheet **"P12 test questions"** in your own Drive (not in `P12-data`,
   which Moussa can open); share it with **Jouni only**. Tabs: `questions` (`qid, question,
   lang, type, dish, nutrient, condition, allergen`), `consistency`, `unanswerable`,
   `allergen_table` (Jouni fills it).
2. Write `q001`–`q100`: ~50 `level`, ~50 `suitability`, about 25 in Arabic, following the
   [verdict guide](../VERDICT_GUIDE.md) §7 and the balance rules in
   [data/test/README.md](../../data/test/README.md) (all 13 minority level pairs; few sugars
   questions; no verdict above 60% within a type).
3. **Consistency:** pick 30 of the 200 (about 8 per type, both languages); 3 rewordings each
   (`c017_v1`–`c017_v3`, `base_qid = q017`) written with `foodkg.llm` in Colab or a personal
   Claude chat (never the shared project), checked by eye.
4. **Unanswerable:** `u001`–`u020` (dishes not among our 101; nutrients our graph lacks).
5. Cross-check Jouni's 100 questions; he checks yours.

### A6 · Fri–Sat · Dev questions (training dishes)
**Issue:** `Dev questions: 20 questions about training dishes (data/dev/questions.jsonl)`
5 per type, 5 in Arabic, **only training dishes**, same fields as the test questions
(`qid` `d01`–`d20`). Level and suitability references from the training dishes' labels (book
fat + `calc_values`, through `arab.label_values`); allergen references by reading the book
recipe. They are for the skeleton, Moussa's prompt tuning, your code and Jad's demo, never for
reported results. Merge by **Sat 6 pm** (Jad reviews: they are not secret).

### A7 · Sat · Converter, LLM-only system, first scorer
**Issue:** `Sheet-to-JSONL converter with pytest; llm_only.py on 10 questions`
- `src/foodkg/eval/sheet_to_jsonl.py`: read the CSV exports of the sheet; check every field
  (unique `qid`; `type` in `verdict.QUESTION_TYPES`; ids through `schema`; `lang` `en`/`ar`;
  test questions only about `split.json["test"]` dishes, dev questions only about training
  dishes); **compute** `reference_verdict`, `reference_reason`, `reference_source` (level:
  `levels.level_of` on the label values, salt from sodium; suitability:
  `verdict.condition_verdict` with `rules.csv`; allergen: the allergen table; two-constraint:
  `verdict.two_constraint_verdict`); write `questions.jsonl` / `consistency.jsonl` /
  `unanswerable.jsonl` / `data/dev/questions.jsonl` (format: DATA_CONTRACTS §2). Test with
  invented questions about training dishes.
- `src/foodkg/systems/llm_only.py`: `qa.answer.answer_many` with `facts=None`.
- `src/foodkg/eval/score.py` (first version): accuracy per type with `verdict.verdicts_match`.
- `scripts/11_run_systems.py`: `--system`, `--test-set {dev,test,consistency,unanswerable}`,
  `--graph {toy,v0,repaired}`, `--levels {graph,predicted}`, `--seed`; writes `run_file`
  with `system` = the system name + `_dev` / `_consistency` / `_unanswerable` for those sets.

### A8 · Sat–Sun · Walking skeleton with Moussa
**Issue:** `Walking skeleton with Member 3`
`11_run_systems.py --system graph_rag_untrained --test-set dev --graph toy` (then `--graph v0`):
link → candidate paths → BM25 top 5 → answer → run file → `score.py`. Stand-ins: BM25 instead
of M2, graph levels instead of M1. Done when the dev run file has 20 lines and is scored.

### A9 · Sun · The test-set PR and gate 1 (you are captain)
**Issue:** `Tag gate1-data (test files and split frozen)`
1. **6 pm:** export the sheet, run the converter (`questions.jsonl` 200, `consistency.jsonl` 90,
   `unanswerable.jsonl` 20, `allergen_table.csv` 360), PR with **Jouni** as the only reviewer.
2. **8 pm checklist** ([GITHUB_SETUP, Gate 1](../GITHUB_SETUP.md#gate-1-sun-nov-29-captain-member-4-data-and-test-set-frozen-graph-v0-skeleton-runs-end-to-end)):
   every PR merged; fresh Colab: `pytest -q`; the skeleton; `split.json`, `data/test/`,
   `arab_dish_nutrients.csv` (`checked_by` everywhere), `rules.csv` final; Jad confirms the
   extraction is frozen. Tag `gate1-data`, push the tag, run the call.
3. Make the sheet **"P12 blind 40"**: 40 questions (10 per type, ~10 Arabic), `qid` and
   `question` only; share with Jad.

---

## Phase 2: Mon Nov 30 – Thu Dec 3 (gate 2)

### A10 · Mon · Jad's blind answers
**Issue:** `Report agreement on Member 1's 40 blind answers; log any reference fixed`
Agreement = share of the 40 where `verdicts_match(Jad's, reference)`. For each disagreement,
read the source again: if the reference is wrong, fix it (tell the team in the test-set chat,
add a row to "Reference fixes after gate 1" in `data/test/README.md`). Report the agreement
before and after fixes.

### A11 · Mon–Tue · Double-label 50 triples
**Issue:** `Double-label 50 of Member 1's triples (agreement)`
In "P12 triples", label the 50 rows Jad marked for you without looking at his labels. Cohen's
kappa (`sklearn.metrics.cohen_kappa_score`) goes into the extraction-quality table.

### A12 · Mon–Tue · Text RAG
**Issue:** `text_rag/index.py + retrieve.py`
`src/foodkg/text_rag/index.py`: embed every passage (`passages`) with the **untrained**
`intfloat/multilingual-e5-small` (`"passage: "`), save `text_rag_index`
(`{"passage_ids", "emb"}`); `search(question, k=5)` with `"query: "`, cosine.
`src/foodkg/systems/text_rag.py`: turn the 5 passages into the fact dicts the prompt expects
(`{"text", "predicted": False, "edge_ids": [], "passage_id"}`) and call `qa.answer.answer_many`.

### A13 · Mon–Wed · Graph RAG, ours, the ablations, the oracle
**Issue:** `text_rag.py, graph_rag.py, 11_run_systems.py with flags`
`src/foodkg/systems/graph_rag.py`: one function for every graph system:
`run(questions, graph_version, ranker, levels="graph", k=5) -> list[run-file lines]` using
`qa.retrieve.retrieve` and `qa.answer.answer_many`.

| System | graph | ranker | levels |
|---|---|---|---|
| `graph_rag_untrained` | repaired | `EncoderRanker` (untrained) | graph |
| `ours` (seeds 0–2) | repaired | `M2Stage2Ranker(seed)` | graph |
| `ours_before_repair` | v0 | `M2Stage2Ranker(0)` | graph |
| `ours_m2_stage1_only` | repaired | `M2Stage1Ranker(0)` | graph |
| `ours_predicted_levels` | repaired, test dishes' `lu` level edges replaced by M1's `main_seed0` predictions (`source m1`, `status predicted`) | `M2Stage2Ranker(0)` | predicted |
| `oracle_gold_paths` | repaired | the question's gold paths (from `gold_edge_ids`) | graph |

Every line of the run file: DATA_CONTRACTS §8 (`facts` keeps the 5 facts given, in order).

### A14 · Tue–Wed · Gold paths of the test questions (with Jad)
Run `graph.paths.gold_paths` (Moussa's) on every test question over the repaired graph; put
the proposals in the sheet "P12 gold" (question, reference, paths as sentences with edge ids);
Jad checks them; write `gold_edge_ids` and `missing` into `questions.jsonl`. PR.

### A15 · Mon–Thu · Scoring, statistics and tables
**Issue:** `score.py, bootstrap.py, 12_make_tables.py`

| Module | Computes |
|---|---|
| `score.py` | accuracy (`verdicts_match`) overall and by type, language, two-constraint; parse rate; **consistency** = share of the 30 base questions whose 3 rewordings get the same normalised verdict; **unanswerable** = share answered `I don't know`; **unsafe-answer rate** = among allergen references `contains` (allergen questions and the allergen part of two-constraint ones), the share answered `does not contain`; **allergen split** correct / cautious (`may contain`) / unsafe / other wrong |
| `traceability.py` | automatic check per answer: every cited number was a fact given, and `foodkg.verdict` recomputed **from the cited facts only** gives the stated verdict; LLM-only: not applicable. Export for the human ratings (A18); agreement on the double-rated items |
| `bootstrap.py` | 95% CI: 1,000 resamples of the questions (`eval.yaml`), seed 0 |
| `stats.py` | McNemar's exact test, `ours` seed 0 vs each system (`statsmodels`) |
| `errors.py` | every wrong answer of `ours`: linking (wrong dish), missing graph fact (`missing`), retrieval miss (gold paths not all in the top 5), LLM reasoning (gold paths given, verdict wrong; check with the oracle), reference error |
| `tables.py` | every table as `.md` + `.csv` in `tables_dir` |

`scripts/12_make_tables.py` reads only result files (`run_file`s, `retrieval_run`s,
`m1_*.json`, `ratings`, `graph_stats`, `triples_labeled`) and never calls a model. Tables:
levels (RQ1, with most-frequent), links and errors (RQ1), retrieval (RQ2), end-to-end with
CIs and McNemar (RQ3), ablations + oracle, splits (EN / AR / two-constraint), safety,
consistency + unanswerable, traceability (automatic + human), extraction quality + graph
statistics, error breakdown. Same command twice → identical files.

### A16 · Thu Dec 3 · Gate 2
**Issue:** `Gate 2: all four systems answer the full test set; LLM decision`
All four systems on the 200 questions; first table. **LLM decision (O7):** parse failures
above 5%, or answers clearly weak on the dev questions → all systems move together to a paid
API with a spending cap; otherwise keep Qwen. Record it in `docs/DECISIONS.md`. Give Jad
(captain) the exact commands for his fresh-Colab run.

Optional, only if time allows (issue `Optional: AUB nutrition faculty member reviews 20 reference answers`):
an AUB nutrition faculty member reviews 20 references; log any fix like the blind-answer fixes.

---

## Phase 3: Fri Dec 4 – Tue Dec 8 (gate 3)

### A17 · Fri–Mon · Every final run
**Issue:** `All runs: systems, ablations, consistency, unanswerable, oracle`
Fri: `llm_only` and `text_rag` on all test sets (they need neither model). **Mon Dec 7**
(after Jouni's final outputs, Fri, and Moussa's checkpoints, Sun): `graph_rag_untrained`,
`ours` seeds 0–2, the three ablations, the oracle; consistency and unanswerable for the four
systems (`ours` seed 0). Commit the run files.

### A18 · Mon evening · Traceability export, Tue ratings
**Issue:** `Traceability: export 50 blinded answers per system + automatic check`
50 random test questions × 4 systems (`ours` seed 0) = 200 answers, shuffled, numbered
`t001`–`t200`; the key (`item_id → system, qid`) goes to `path("ratings_key")` on Drive. Sheet
"P12 ratings" (`item_id, question, answer, reason, cited facts, rater, supported, notes`):
each member rates 50 + 5 that another member also rates (20 double-rated). Due **Tue 2 pm**;
export to `results/ratings/traceability_ratings.csv`.

### A19 · Mon–Tue · Safety and errors
**Issue:** `Unsafe-answer rate, allergen split, error breakdown`
From `score.py` and `errors.py` on the final runs; give Jad the breakdown for his worked examples.

### A20 · Tue Dec 8, 6 pm · Tables from a clean session
**Issue:** `Tables with CIs and McNemar from a clean session`
Fresh Colab, `python scripts/12_make_tables.py`, commit `results/tables/`, PR. Jouni (captain)
re-runs it at 8 pm and tags `gate3-results`. Rate your 55 by 2 pm too.

---

## Phase 4: report and slides (Wed Dec 9 – Mon Dec 14)

- **6 Experimental setup**: the test sets (how written, sizes, balance, languages, blind
  agreement, reference fixes), the four systems and ablations (one table), the LLM and its
  settings, metrics in plain words (bootstrap as "re-run the exam 1,000 times"; McNemar looks
  only at questions where two systems disagree), seeds.
- **7 Results, RQ3 and ablations**: end-to-end table with CIs and McNemar; splits; safety;
  consistency; traceability (automatic + human); ablations with the oracle bound; error
  breakdown. Negative results stated plainly.
- **10 Conclusion**: the thesis answered RQ by RQ; what we would do next.
- Slides 10–11 and 13–14. Fri Dec 11: review Jad's sections. Mon Dec 14: pin
  `requirements.txt` from the final Colab (`pip freeze`) with Moussa before he tags `v1.0`.

## Team tasks you share with everyone

- `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`: see phase 1.
- `Run your review partner's scripts once from a fresh Colab session (backup)`: by Thu Dec 3,
  run Moussa's `08_gen_m2_data.py` and `09_train_m2.py --stage 1` (one epoch) from a clean session, so two people know how to run every step. Report
  anything that only works on their machine as an issue.
- `Rate 55 traceability answers (each member)`: Tue Dec 8 by 2 pm.
- `Draft report sections (each owner)`: Thu Dec 10. `Review another member's section; rehearse`:
  review Jad's sections on Fri Dec 11; rehearsal Sun Dec 13.

## Reviewing Moussa's PRs (what to look for)

No test content anywhere (templates, prompt examples, tests); `08` fails on a test dish (its
test exists); every ranker returns all paths reordered; `recall_at_k` needs all gold paths;
the prompt follows S7 of his playbook and `PROMPT_VERSION` changes with every wording change;
`configs/m2.yaml` checkpoints block filled on Sun Dec 6.
