# Moussa · Member 3 · M2 and the question path · branch `m2-retriever`

**Read this whole page once before you start.** It is your complete plan: every task, in
order, with its inputs, the code to write, the output, how to check it, and who gets it.
Using an AI agent? Tell it: *"Read AGENTS.md and docs/members/3-moussa-m2-retriever.md, then
do task S6."*

## At a glance

| | |
|---|---|
| Mission | show that a fine-tuned multilingual encoder, helped by M1's embeddings, finds the graph facts a question needs better than keyword search and the untrained encoder (**RQ2**); and turn those facts into a cited answer (the answer step every system uses) |
| Branch / label | `m2-retriever` / `member-3` |
| Your PRs are reviewed by | **Amen** (he uses your retriever and answer step). Your LU-check PR: **Jad** (his file). |
| You review | **Jouni's** PRs (you use his embeddings), within 24 h |
| Gate duty | **`v1.0` captain** (Mon Dec 14) |
| Your result | RQ2: Recall@5 of BM25, untrained encoder, stage 1, stage 1 + 2 |
| Report | 2 related work; 5 M2 and the answer step; 7 results RQ2 |
| Slides | 8–9 |
| Colab extras | `pip install -e ".[llm,dev]"` |
| `checked_by` code | `M3` |

## The rule that shapes your work: you see no test question before Sun Dec 6

Your training templates and your answer prompt must not be fitted to the test questions
(LEAKAGE rule 20). So until your final checkpoints are merged (**Sun Dec 6, 6 pm**):

- In **every clone** (laptop once, each Colab session): `bash tools/hide_test_set.sh member3`.
  It removes `data/test/questions.jsonl`, `consistency.jsonl`, `unanswerable.jsonl`,
  `allergen_table.csv` and `results/runs/` from your disk (git keeps them; merges still work).
  Check with `bash tools/hide_test_set.sh status`. Your agent must never read `data/test/`
  or `results/runs/` (AGENTS.md).
- You are not in the "P12 test set" chat or sheet. In calls, only aggregate numbers are shown.
- You develop everything on **training dishes**: Amen's 20 dev questions
  (`data/dev/questions.jsonl`) and your own generated questions.
- After your checkpoints are merged: `bash tools/hide_test_set.sh off` and run the test
  evaluation (S15).

Other rules: `08_gen_m2_data.py` fails loudly if a test dish appears (rule 2); M2 uses only
`m1_node_embeddings` of the main M1 run, seed 0 (rule 9); every ranker passes exactly k = 5
paths (rule 14); tuning on `m2_val` only (rule 11).

## Your files (only you edit them)

`data/manual/aliases.csv`, `src/foodkg/qa/` (`normalize.py`, `link.py`, `retrieve.py`,
`prompt.py`, `answer.py`), `src/foodkg/graph/paths.py`, `src/foodkg/m2/` (`templates.py`,
`gen_questions.py`, `rankers.py`, `train.py`, `metrics.py`), `configs/m2.yaml`, scripts
`08`, `09`, `10`, `results/runs/retrieval_*`.

## What others need from you (your hand-offs)

| When | What | To | Where |
|---|---|---|---|
| **Thu Nov 26, 6 pm** | 30 LU rows checked (`checked_by = M3`) | Jad, Amen, Jouni | merged |
| Fri Nov 27 | 30 LU lists checked in "P12 recipes" | Jad | sheet |
| **Sat Nov 28, 3 pm** | `qa.normalize`, `qa.link`, `graph.paths`, `qa.prompt`, `qa.answer` | Amen (skeleton) | merged |
| Tue Dec 1 | `graph.paths.gold_paths` (Amen and Jad fill the test questions' gold ids with it) | Amen, Jad | merged |
| Wed Dec 2 | stage-1 retriever (rankers + checkpoint) | Amen | merged + Drive `m2_encoder` |
| **Sun Dec 6, 6 pm** | final checkpoints (seeds 0–2) in `configs/m2.yaml` | Amen | merged |
| Mon Dec 7 | `retrieval_run` files on the test questions | Amen | merged |

## What you need from others

| When | What | From | If late |
|---|---|---|---|
| Thu evening | `foodkg.llm` | Amen | write templates first; paraphrase when it lands; tests use `llm.set_fake` |
| Fri 6 pm | `foodkg.graph.io.load_graph` | Jad | read the toy-graph CSVs with pandas in one function; swap later |
| Sat 6 pm | dev questions | Amen | tune the prompt on your generated questions |
| Sun 4 pm | graph v0 | Jad | stay on the toy graph |
| Tue Dec 1 | first M1 embeddings | Jouni | train stage 1 (it needs no M1) |
| Fri Dec 4 | final M1 embeddings and repaired graph | Jouni | finish stage 2 on the Dec 1 embeddings; say so in the report |

---

## Setup (Thu morning, 30 minutes)

```bash
git checkout main && git pull
git checkout -b m2-retriever && git push -u origin m2-retriever
bash tools/hide_test_set.sh member3
```
Laptop: [GIT_WORKFLOW §1](../GIT_WORKFLOW.md#1-one-time-setup). Colab: §2 with
`BRANCH = "m2-retriever"` and `!bash tools/hide_test_set.sh member3` in cell 1.

---

## Phase 1: Thu Nov 26 – Sun Nov 29 (gate 1)

### S1 · Thu by 6 pm · Check the 30 LU rows
**Issue:** `Check the 30 LU rows of arab_dish_nutrients.csv against F1000 Table 3 and Nutrients Table 1 (2 flagged rows first)`
1. Open F1000Research 2020;9:1254 (https://f1000research.com/articles/9-1254/v1) **Table 3**
   (total sugar and sodium per 100 g) and Nutrients 2021;13:2462
   (https://www.mdpi.com/2072-6643/13/7/2462) **Table 1** (fat and saturated fat per 100 g).
2. For each of the 30 rows with `source = lu` (lines 2–31 of
   `data/manual/arab_dish_nutrients.csv`): compare `fat_g_100g`, `saturated_fat_g_100g`,
   `sugars_g_100g`, `sodium_mg_100g` (milligrams) with the tables. Start with the two flagged
   rows (`musakaa_batinjan` and `riz_bi_lahmeh` have identical fat and saturated fat in our
   draft: one is probably a copy error).
3. Wrong → fix it and add `fixed: was X` to `notes`. Then `M3` in `checked_by`.
4. `pytest -q`, commit `data: LU rows checked against F1000 Table 3 and Nutrients Table 1`,
   PR from `m2-retriever` with **Jad** as reviewer. It must merge by 6 pm (Jad starts on the
   book rows after it; see [GIT_WORKFLOW §10](../GIT_WORKFLOW.md#10-merge-conflicts)).

### S2 · Thu–Fri · Check the 30 LU lists
**Issue:** `Check the 30 LU lists in the recipe sheet against F1000 Table 1`
In "P12 recipes", Jad pasted the 30 LU ingredient lists (F1000 Table 1). Compare each with the
paper, word by word; fix differences; `checked_by = M3`.

### S3 · Thu–Fri · Your recipe quarter
**Issue:** `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`
Type **photos 15–22** (recipes 56–83, nothing to skip; it is the largest quarter, start
Thursday), then check **Amen's photos 23–29** (`checked_by = M3`). How:
[DATA_CONTRACTS §3](../DATA_CONTRACTS.md#3-raw-downloads-dataraw).

### S4 · Thu–Fri · Aliases
**Issue:** `aliases.csv (3+ aliases per dish, conditions, allergens)`
`data/manual/aliases.csv` (`node_id, alias, lang`) already has 593 rows: every dish's English
name, transliterations and Arabic names (from the book's glossary and the LU tables). Add:
- **Dishes:** the spellings people type: `tabouli, tabbouli, tabouleh`; `hommos, houmous`;
  `mjadra, mujadara`; `fatteh`, `kebbeh, kibbe`; `warak enab, waraq inab`; Arabic with and
  without `ال`, with `ة` and `ه`, with common short forms (`حمص` for hummus bi tahini).
- **Conditions** (`cond:*`): `diabetes, diabetic, blood sugar, سكري, السكري, مرض السكري, مريض سكري`;
  `high blood pressure, hypertension, blood pressure, ضغط, الضغط, ضغط الدم المرتفع`;
  `heart disease, heart patient, cardiac, القلب, أمراض القلب, مريض قلب`;
  `overweight, obesity, losing weight, on a diet, السمنة, الوزن الزائد, رجيم`;
  `kidney disease, CKD, kidney patient, الكلى, مرض الكلى, القصور الكلوي`.
- **Allergens** (`allergen:*`): every group in English and Arabic, plus the words people use:
  `gluten, wheat, غلوتين, قمح`; `milk, dairy, lactose, حليب, ألبان`; `nuts, tree nuts, مكسرات`
  (→ `tree_nuts`); `peanuts, فول سوداني`; `sesame, سمسم`; `egg, eggs, بيض`; `fish, سمك`;
  `shellfish, shrimp, قريدس, جمبري` (→ `crustaceans`); `soy, صويا`; `celery, كرفس`;
  `mustard, خردل`; `molluscs, squid, حبار`; `sulphites, كبريتيت`; `lupin, ترمس`.
- **Never** an alias pointing to two nodes (a test checks it), and no generic words that
  match many foods (`salad`, `soup`, `rice`, `stew` alone): they would also drop FNDDS foods
  (Jouni's 02 uses the `en`/`translit` aliases).

### S5 · Fri · Normalisation and entity linking
**Issue:** `link.py: Arabic normalization + exact then fuzzy (>=90) matching`

```python
# src/foodkg/qa/normalize.py
def normalize(text: str) -> str:
    """Arabic: drop diacritics (U+064B-U+0652, U+0670) and tatweel (U+0640); أ إ آ ٱ -> ا;
    ى -> ي; ة -> ه; ؤ -> و; ئ -> ي. Latin: lowercase. Punctuation -> space; collapse spaces."""

# src/foodkg/qa/link.py
NUTRIENT_WORDS = {"saturated_fat": [...], "fat": [...], "sugars": [...], "salt": [...]}  # EN + AR
def link(question: str, aliases: pd.DataFrame, fuzzy_threshold: int = 90) -> dict:
    """{"dish": node_id | None, "condition": node_id | None, "allergen": node_id | None,
        "nutrient": str | None, "matches": [(alias, node_id, score), ...]}"""
```

- Normalise the question and every alias the same way. **Exact first:** an alias matches when
  its tokens appear consecutively in the question's tokens; check longer aliases first and keep
  the longest match per node type (`dish`, `cond`, `allergen`).
- **Fuzzy** only if no dish matched: `rapidfuzz.fuzz.partial_ratio(alias, question)` ≥
  `fuzzy_threshold` (90, `m2.yaml`); best score wins, ties → longer alias.
- Nutrients by keyword: check `saturated` / `مشبعة` before `fat` / `دهون`; `سكر` / `sugar`
  is the nutrient **unless** those words are part of a matched diabetes alias (`السكري`).
- Tests (`tests/test_link.py`): normalisation cases; 20 tricky names (`tabouli`, `تبوله`,
  `tabbouleh`, `houmous`, `مجدره`, `kibbeh bil sanieh`, `ورق عنب`, `fatayer sabanekh`, …);
  "مرضى السكري" → diabetes and no nutrient; "is it salty" → salt; no dish → `None`.

### S6 · Fri–Sat · Candidate paths and gold paths
**Issue:** `paths.py: schema paths up to 3 hops (cap 300) as sentences with edge ids`
`src/foodkg/graph/paths.py` (the **path** object: [DATA_CONTRACTS §9](../DATA_CONTRACTS.md#9-objects-passed-between-modules)):

```python
def candidate_paths(graph: Graph, entities: dict, max_hops: int = 3, cap: int = 300) -> list[dict]
def gold_paths(graph: Graph, q: dict) -> list[dict]
    # q: {"type", "dish", "nutrient", "condition", "allergen"} (a test, dev or training question)
```

Paths always start at the linked dish. The shapes (relations in order) and their sentences:

| Shape | Sentence |
|---|---|
| has_level | "Falafel has salt: high." |
| has_level → limit_for / avoid_for | "… Salt: high is a limit for high blood pressure." / "… should be avoided with …" |
| contains | "Hummus contains tahini." |
| contains → in_group | "… Tahini is in the sesame group." |
| may_contain → in_group | "Hummus may contain sesame seeds (predicted). Sesame seeds are in the sesame group." |
| contains → has_level | "… Tahini has fat: high." |
| contains → has_level → limit_for / avoid_for | 3 hops |

- Use `graph.name(node, lang)`; keep `edge_ids` in order; `predicted = True` if any edge has
  `status = predicted` or relation `may_contain`; `path_id = "p_" + sha1("|".join(edge_ids))[:12]`.
- More than 300: keep first the paths that end at a linked condition, allergen or nutrient,
  then shorter paths, then by `path_id` (deterministic).
- **Gold paths** (the facts that decide the reference verdict, via `foodkg.verdict`):
  - `level`: the dish's `has_level` edge for that nutrient (1 path);
  - `suitability`: each rule that fires (dish has_level L, L limit_for/avoid_for the condition);
    if none fires (`fine`): the dish's `has_level` edges of the nutrients that condition's rules
    mention, one path each;
  - `allergen`: `contains` → every `contains → in_group` path to that group (sourced edges);
    `does not contain` → no gold path (such questions are left out of Recall@5);
  - `two_constraint`: the union of the two parts.
- Tests (`tests/test_paths.py`, toy graph): the two example sentences of
  [graph/README.md](../../src/foodkg/graph/README.md); cap respected; gold paths for each type.

### S7 · Fri–Sat · The answer step (every system uses it)
**Issue:** `qa/prompt.py + answer.py: numbered facts in, JSON verdict out` · to Amen by Sat 3 pm

```python
# src/foodkg/qa/prompt.py
PROMPT_VERSION = "v1"
def build(question: str, qtype: str, facts: list[dict] | None, lang: str) -> str
# src/foodkg/qa/answer.py
def answer_many(items: list[dict]) -> list[dict]
    # items: {"question", "type", "facts" (list of path dicts or None), "lang"}
    # returns per item {"verdict", "reason", "cited", "raw_output", "parse_ok"}
def answer(question, qtype, facts=None, lang="en") -> dict      # one item
```

The prompt (one template for every system; `facts=None` is the LLM-only system):

```
You answer questions about Arab dishes for people with a health condition or a food allergy.
Use ONLY the numbered facts below. Do not use outside knowledge.
Facts:
[1] Falafel has salt: high.
[2] Salt: high is a limit for high blood pressure.
...
Question: <question>
Answer with JSON only: {"verdict": ..., "reason": ..., "cited": [...]}
- "verdict" is one of: <the allowed verdicts for this question type, from foodkg.verdict>
- "reason" is one sentence in the language of the question
- "cited" lists the numbers of the facts you used
- a fact marked (predicted) is a model guess: if an allergen answer rests only on predicted
  facts, the verdict is "may contain"
- if the facts do not decide the question, the verdict is "I don't know" and cited is []
```

- Without facts (LLM-only) the "Use ONLY the numbered facts" lines are replaced by "Answer
  from what you know."; everything else is identical.
- Parse with `llm.generate_json` (one retry built in). Still unparseable → `parse_ok = False`,
  `verdict = ""` (counts as wrong). Normalise with `verdict.normalize`; keep only cited
  numbers between 1 and k.
- **Tune the wording only on training-dish questions** (the dev questions and your generated
  ones), never on anything about test dishes. Bump `PROMPT_VERSION` on every change; freeze it
  at gate 2 (Thu Dec 3).
- Tests (`tests/test_answer.py`, fake LLM): good JSON; JSON inside text; bad JSON twice →
  `parse_ok False`; out-of-range citations dropped; two-constraint verdict kept as `a | b`.

### S8 · Sat · Walking skeleton with Amen
**Issue:** `Walking skeleton with Member 4`
Amen's 20 dev questions (training dishes) → `link` → `candidate_paths` on the toy graph,
then graph v0 → BM25 top 5 → `answer` → Amen's scorer. You own everything up to the answer;
Amen owns the run file and the scoring. Done when `11_run_systems.py --system
graph_rag_untrained --test-set dev` writes a run file with 20 lines.

### S9 · Sat–Mon · Training questions
**Issues:** `gen_questions.py: ~50 templates x 20 EN + 20 AR paraphrases` ·
`08_gen_m2_data.py: m2_train.jsonl, m2_val.jsonl (training dishes only)`

`src/foodkg/m2/templates.py`: about 50 templates with slots `{dish}`, `{condition}`,
`{allergen}`, `{nutrient}`: 12 level, 12 allergen, 13 suitability, 13 two-constraint, each
with a `template_id` (`lvl_01`, `alg_01`, `suit_01`, `two_01`).

`src/foodkg/m2/gen_questions.py`:
1. **Paraphrase** each template 20× in English and 20× in Arabic with `foodkg.llm` (cached):
   *"Rewrite this question in 20 different natural ways that a person might type. Keep every
   word in curly braces exactly as it is. One per line."* (Arabic: *"… in Arabic (everyday
   Lebanese or Modern Standard Arabic) …"*). Drop lines that lost a slot; drop duplicates.
2. **Fill** the slots in code with **training dishes only** (`split.json["train"]`; their
   names from `arab_dishes.csv` and `aliases.csv` in the question's language), conditions and
   allergens from `aliases.csv`, nutrients from a small EN/AR word list.
3. **Verdict and gold paths** from the graph with `foodkg.verdict` and `paths.gold_paths`
   (the same rules as the test references).
4. **Split by dish:** 10% of the training dishes (`val_dish_fraction`, `split_seed`) →
   `m2_val`; the rest → `m2_train`. Aim for 5,000–10,000 questions in total.
5. **Fail loudly** if any test dish id or any alias of a test dish appears in a question.

`scripts/08_gen_m2_data.py` writes `m2_train`, `m2_val` (format in DATA_CONTRACTS §7;
`candidate_paths: null`, recomputed at training time with `paths.candidate_paths`). Run it on
graph v0 on Monday, and **again on the final repaired graph on Sat Dec 5** before the final
seeds. Test: no test dish in the output (fixture graph with one test and two training dishes).

---

## Phase 2: Mon Nov 30 – Thu Dec 3 (gate 2)

### S10 · Mon · Rankers
**Issue:** `BM25 and untrained rankers behind the same interface`
`src/foodkg/m2/rankers.py`, one interface `rank(question, paths) -> list[(path, score)]`
(highest first, every path returned):
- `BM25Ranker`: `rank_bm25.BM25Okapi` over the normalised path sentences; the query is the
  normalised question plus the names (EN and AR) of its linked entities (alias expansion);
- `EncoderRanker(model="intfloat/multilingual-e5-small")`: cosine of `"query: " + question`
  and `"passage: " + path text` (untrained);
- `M2Stage1Ranker(seed)`: the same with your fine-tuned encoder (`path("m2_encoder", seed=…)`);
- `M2Stage2Ranker(seed)`: stage 1 cosine + the fusion MLP (S13).
Test: all rankers return the same paths, only reordered.

### S11 · Mon–Tue · Retrieval
**Issue:** `retrieve.py: question -> entities -> candidates -> top 5, ranker as a parameter`

```python
def retrieve(question: str, graph: Graph, ranker, k: int = 5, aliases=None) -> dict:
    """{"entities": link(...), "n_candidates": int, "paths": the top k path dicts, each + "score"}.
    No dish linked -> no candidates -> paths = [] (the answer step then says I don't know)."""
```

The oracle system passes the gold paths instead of a ranker (Amen calls `gold_paths`).

### S12 · Tue–Wed · Stage 1: contrastive fine-tuning
**Issue:** `M2 stage 1: fine-tune e5-small, Recall@5 on validation`
`src/foodkg/m2/train.py` + `scripts/09_train_m2.py --stage 1 --seed s`:
- one training example per (question, gold path): `("query: " + question, "passage: " + gold
  path text, "passage: " + 1–3 hard negatives)`, hard negatives = the question's other
  candidates (not gold), the highest-ranked by the untrained encoder;
- sentence-transformers, `MultipleNegativesRankingLoss` (the other examples in the batch are
  extra negatives: "spot the right card"), batch 32, lr 2e-5, 2 epochs, 10% warm-up
  (`m2.yaml`); questions with no gold path are skipped;
- save to `path("m2_encoder", seed=s)`;
- `src/foodkg/m2/metrics.py`: `recall_at_k(ranked, gold, k=5)` = share of questions whose
  gold paths are **all** in the top 5 (questions without gold paths left out; count them).
  Print Recall@5 on `m2_val` for BM25, untrained, stage 1.
Hand the stage-1 ranker to Amen on **Wed Dec 2** (merge `rankers.py`, post the checkpoint path).

### S13 · From Tue Dec 1 · Stage 2: add M1's embeddings
**Issue:** `M2 stage 2 (M1 fusion), seeds 0-2`
Freeze the stage-1 encoder. For each candidate path: `score = cosine(q, p) + MLP([q ;
mean of M1's embeddings of the path's nodes])`, MLP = 2 layers, hidden 256 (`stage2` in
`m2.yaml`); train with softmax cross-entropy over each question's candidates (gold paths are
the targets), 5 epochs, lr 1e-3. Embeddings from `path("m1_node_embeddings", seed=0)` only.
Save `path("m2_fusion", seed=s)`. Precompute the question and path vectors once per epoch.

### Gate 2 (Thu Dec 3)
`ours` runs with your stage-1 ranker (stage 2 if ready); freeze `PROMPT_VERSION`.

---

## Phase 3: Fri Dec 4 – Tue Dec 8 (gate 3)

### S14 · Fri–Sun · Final seeds and checkpoints
**Issue:** `10_eval_retrieval.py + final checkpoints in configs/m2.yaml`
1. Fri: stage 2 on Jouni's **final** embeddings (Fri Dec 4).
2. Sat: regenerate `m2_train`/`m2_val` on the final `edges_repaired`; stages 1 and 2 with seeds
   0, 1, 2; settings chosen on `m2_val` only.
3. `scripts/10_eval_retrieval.py --variant {bm25,untrained,stage1,stage2} --seed s
   --questions m2_val` prints Recall@5 on validation and writes nothing.
4. **Sun Dec 6, 6 pm:** write in `configs/m2.yaml`:

```yaml
checkpoints:
  final: true
  seeds: [0, 1, 2]                 # path("m2_encoder", seed=s) and path("m2_fusion", seed=s)
  m1_embeddings: "main seed 0, Fri Dec 4"
  prompt_version: v1               # qa.prompt.PROMPT_VERSION used by every system
```
   PR (Amen merges it). Post *"final M2 checkpoints merged"*. Then
   `bash tools/hide_test_set.sh off`.

### S15 · Mon Dec 7 · Recall@5 on the test questions
`python scripts/10_eval_retrieval.py --variant <v> --seed <s> --questions test_questions` for
`bm25` and `untrained` (seed 0) and `stage1`, `stage2` (seeds 0–2), on `edges_repaired`,
using the questions' `gold_edge_ids`. Writes `retrieval_run` (top 20 per question). PR.

### S16 · Mon–Tue · Error analysis
**Issue:** `Retrieval error analysis by question type (RQ2)`
Recall@5 by type and language; for 20 misses of stage 1 + 2: why (linking failed, gold path
not among the candidates, ranked 6–20, graph lacks the fact). A short table in the RQ2 section.

### S17 · Tue by 2 pm · 55 ratings
**Issue:** `Rate 55 traceability answers (each member)` (sheet "P12 ratings").

---

## Phase 4: report, slides and `v1.0`

- **2 Related work** (1 page): GraphRAG and KG question answering; food knowledge graphs
  (e.g. FoodKG) and nutrition QA; dense retrieval (DPR, E5) and contrastive training (the
  in-batch negatives loss); GNN embeddings used for retrieval. Cite each.
- **5 M2 and the answer step**: linking, candidate paths, stage 1 and stage 2 in plain words
  ("spot the right card"), the training questions (templates, paraphrases, training dishes
  only), the shared prompt and JSON answer.
- **7 Results, RQ2**: Recall@5 for the four variants, mean ± spread over seeds, by type and
  language; the error analysis. Slides 8–9.
- Fri Dec 11: review Amen's sections.
- **Mon Dec 14, `v1.0` captain** (issue `Clean repo, tag v1.0, submit`;
  [GITHUB_SETUP, phase 4](../GITHUB_SETUP.md#phase-4-report-and-submission)):
  stubs never used deleted, README "Results" and "How to reproduce" filled, `pip freeze`
  pinned in `requirements.txt` (with Amen), no data or secrets in git, tag `v1.0`, GitHub
  release with the source zip, submit.

## Team tasks you share with everyone

- `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`: see phase 1.
- `Run your review partner's scripts once from a fresh Colab session (backup)`: by Thu Dec 3,
  run Jouni's `06_train_m1.py --model rgcn --mode main --seed 0` (a few epochs are enough) from a clean session, so two people know how to run every step. Report
  anything that only works on their machine as an issue.
- `Rate 55 traceability answers (each member)`: Tue Dec 8 by 2 pm.
- `Draft report sections (each owner)`: Thu Dec 10. `Review another member's section; rehearse`:
  review Amen's sections on Fri Dec 11; rehearsal Sun Dec 13.

## Reviewing Jouni's PRs (what to look for)

No file under `data/test/` (if one appears, stop reading it and tell Jouni); embeddings saved
as `{"node_ids", "emb"}` from the main run seed 0; `to_pyg` keeps dish levels out of the
edges (its test exists and passes); metrics JSON has accuracy, macro-F1 and the most-frequent
numbers on the same set.
