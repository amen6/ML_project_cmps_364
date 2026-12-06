# The project in one page (and a bit)

Course: Advanced Machine Learning (deep learning), AUB, CMPS 364. Project 12, team of four:
Jad, Amen, Jouni, Moussa. **Due Mon Dec 14, 2026.** Who does what: [ROLES.md](ROLES.md).

Sources of truth, in order: the **data plan agreed on Nov 25** and the decisions in
[DECISIONS.md](DECISIONS.md) (they replace the plan's data sources), then **Plan.pdf
(Nov 18)**, then the team work plan, then the original P12 description (Nov 11). The
instructor approved the project idea (the P12 description); the detailed plan and the data
switch still need their confirmation (O2). The changes are listed at the end of this page.

## The problem

Ask an LLM "Is kibbeh OK for someone with diabetes?" and you get a fluent answer that can
be wrong, can change if you ask again, and cites nothing you can check. LLMs also know
little about Arab dishes, and most Arab dishes have **no measured nutrient data** at all.

## Our answer

1. Build a **knowledge graph** of Arab dishes: what each dish contains, its fat / saturated
   fat / sugars / salt levels, which allergen groups its ingredients belong to, and rules
   from dietary guidelines ("high sugars: limit for diabetes"). Every fact keeps its source.
2. Train **two neural networks** (this is the deep learning contribution):
   - **M1, a graph neural network**, learns from thousands of USDA foods (FNDDS) and 71 Arab
     dishes whose levels are *calculated* from recipes, and predicts an Arab dish's levels
     from its ingredients; it is tested on 30 dishes a lab *measured*. It also spots and
     fixes ingredient facts the LLM extracted wrongly.
   - **M2, a retriever**, picks the 5 graph facts that answer a question (English or Arabic).
3. An LLM writes the final answer **only from those 5 facts** and cites them.

**Thesis we test:** a GNN and a trained retriever make graph-based answers about Arab dishes
more accurate, consistent and traceable than a plain LLM or standard text retrieval.

The LLM is a tool (it drafts extraction and rules, writes training questions, writes the
final sentence). It is never the result we claim.

```mermaid
flowchart LR
  subgraph build["Build the graph (once)"]
    S["Sources<br/>AUB book recipes, LU lab tables,<br/>USDA, guidelines"] --> X["LLM extraction<br/>ingredients → USDA foods"]
    X --> M1["<b>M1: the GNN</b><br/>predicts levels, removes bad<br/>triples, adds may-contain"]
    R["USDA FNDDS<br/>thousands of labeled foods"] -->|trains| M1
    M1 --> KG["Knowledge graph"]
  end
  subgraph ask["Answer each question"]
    Q["Question (EN/AR)<br/>may name a condition<br/>or an allergy"] --> M2["<b>M2: the retriever</b><br/>ranks candidate paths,<br/>uses M1 embeddings"]
    KG -->|"candidate paths ≤ 3 hops"| M2
    M2 -->|top 5 paths| L["LLM<br/>writes the verdict"]
    L --> A["Cited answer<br/>predictions flagged"]
  end
  style M1 fill:#dbeafe,stroke:#2563eb
  style M2 fill:#dbeafe,stroke:#2563eb
```

## The data, in one table

Details, links and licences: [DATASETS.md](DATASETS.md). Why each choice: [VALIDATION.md](VALIDATION.md).

| Data | What it gives | Used for |
|---|---|---|
| **Lebanese University** lab measurements (Hoteit et al. 2020, 2021; CC BY) | fat, saturated fat, sugars, sodium per 100 g, measured, for **30** dishes; their ingredient lists | the **30 test dishes** (gold labels) |
| **AUB book** (Pellett & Shadarevian, 1970) | **104** recipes in grams; fat and water per 100 g | the **71 training dishes**: fat from the book, the other 3 calculated |
| **USDA FNDDS 2021–2023** (public domain) | up to 4,827 foods: ingredient lists + per-100 g values | M1's large training set (Western dishes) |
| **USDA SR Legacy** (public domain) | 7,793 foods' values per 100 g | ingredient nodes, features, calculator |
| **Guidelines** (WHO, ADA, AHA, KDIGO; UK label criteria) | daily limits; low/medium/high cutoffs | the rule table; `foodkg/levels.py` |
| **EU Annex II** | 14 allergen groups | allergen nodes |

**Train on calculated labels, test on measured ones.** Plain-language version: M1 studies
thousands of worked examples whose answers were computed from recipes, then sits an exam
whose answers were measured in a lab. If it passes, it learned something real about how
ingredients drive nutrient levels.

## The knowledge graph

Five node types: **dish, ingredient, nutrient level, allergen group, condition**.
Six edge types (exact formats in [DATA_CONTRACTS.md](DATA_CONTRACTS.md)):

| Edge | Example | Comes from |
|---|---|---|
| dish `contains` ingredient | tabbouleh contains bulgur | FNDDS lists; LLM extraction for Arab dishes |
| ingredient `has_level` level | tahini has fat: high | USDA per 100 g |
| ingredient `in_group` allergen | tahini in sesame | allergen map, by hand |
| dish `has_level` level | falafel has salt: high | test dishes: LU; training dishes: AUB (fat) + calculator; FNDDS foods: FNDDS |
| level `limit_for` / `avoid_for` condition | sugars: high limit for diabetes | rules from WHO, ADA, AHA, KDIGO guidelines |
| dish `may_contain` ingredient | mujaddara may contain cumin | predicted by M1 |

- **Levels** use the UK front-of-pack traffic-light cutoffs per 100 g (`foodkg/levels.py`),
  for every source, so all labels mean the same thing.
- **USDA NDB numbers are the shared key** (`ing:<ndb>`). FNDDS foods list their ingredients
  by NDB number, and we link each Arab-recipe ingredient to a USDA food too, so Arab dishes
  and FNDDS foods meet at the **same ingredient nodes**. Without this, nothing M1 learns can
  transfer.
- **Size:** 101 Arab dishes (71 train, 30 test) + a few thousand FNDDS foods + ~1,700
  ingredients.

## M1: the GNN (Member 2)

*Plain-language version.* Think of each ingredient as a person in a small town. Each person
starts with a name tag (a text embedding of its name, plus its USDA nutrients). In each round
of "message passing", every dish listens to its ingredients, and every ingredient listens to
the dishes it appears in and to its nutrient levels. After one round (the grid chose one
layer, [D31](DECISIONS.md)), a dish's vector
summarises "what kind of food this is" from its ingredients. A small classifier then reads
that vector and says low / medium / high for each nutrient.

- **R-GCN** = a GNN where each *kind* of edge (contains, has_level, in_group, and their
  reverses: 6 relation types) has its own weights, so "contains" and "is in allergen group"
  are treated differently.
- **DistMult** = a scorer for a triple (head, relation, tail): multiply the three vectors
  element by element and add up. High score = "this fact looks true". We use it to find
  wrong extracted ingredients (low score) and propose missing ones (high score, not in the graph).
- **Training:** FNDDS training foods + the 71 Arab training dishes (weighted to ~20% of the
  level loss so 71 dishes are not drowned by thousands). Test-dish levels are hidden in every run.
- **What it is tested on (RQ1):** levels on the **30 measured test dishes** (main result),
  with 5-fold CV over the 71 training dishes and on a 10% FNDDS hold-out as larger checks
  (the 30 test dishes are mostly "medium", so accuracy alone flatters every model: we report
  macro-F1 and the most-frequent baseline with every number, D8); link prediction (MRR,
  Hits@10) on 20% hidden ingredient edges; error detection AUC on injected corruptions and on
  200 hand-labeled real triples.
- **Baselines:** most-frequent level; an **MLP** on the average of the ingredients' features
  (same inputs, no graph); **DistMult alone** (no GNN layers); M1 trained on Arab dishes
  only (what FNDDS adds); the **USDA calculator** (book grams × USDA values) on the 20 test
  dishes that have a book recipe. The MLP and DistMult-alone comparisons isolate what
  message passing adds.
- **Repair:** triples scored below the threshold (chosen on corruptions) get `status=removed`;
  strong replacements and likely missing ingredients are added as `predicted` / `may_contain`.

## M2: the retriever (Member 3)

1. **Link** the question's dish, condition and allergen through the alias table (Arabic
   normalisation, exact match, then fuzzy ≥ 90).
2. **List candidates:** every schema path of up to 3 hops from the linked entities
   (cap 300), each written as a sentence that keeps its edge ids.
3. **Rank** them and pass the **top 5** to the LLM.

*Plain-language version of training.* **Contrastive loss** is a game of "spot the right
card": the model sees a question, the path that answers it, and several wrong paths, and is
rewarded for scoring the right one highest. Stage 1 fine-tunes `multilingual-e5-small` this
way (MultipleNegativesRankingLoss). Stage 2 freezes it and adds a small MLP that also looks at
**M1's embeddings** of the entities on the path, so graph knowledge helps ranking.

- **Training data:** ~50 templates, each paraphrased 20× in English and 20× in Arabic by the
  LLM, names filled in by code from **training dishes only**, gold paths computed by
  `foodkg.verdict`. 5,000–10,000 pairs, no human labeling.
- **Tested on (RQ2):** Recall@5 (a hit needs *all* gold paths in the top 5) against keyword
  rules (BM25), the untrained encoder, stage 1 only, stage 1 + 2.

## The answer step (Member 3) and the four systems (Member 4)

Same LLM (Qwen2.5-7B-Instruct, 4-bit, temperature 0), same prompt, same JSON output
`{"verdict", "reason", "cited"}` for every system. They differ only in the facts given:

| System | Facts given to the LLM |
|---|---|
| LLM only | none |
| Text RAG | top 5 text passages (recipes, table rows, guideline sentences), untrained encoder |
| Graph RAG, untrained | top 5 graph paths, untrained encoder, repaired graph |
| **Ours** | top 5 graph paths ranked by M2, M1-repaired graph |

Ablations: ours on the graph **before repair**; **M2 stage 1 only** (no M1 embeddings);
ours with test dishes' LU levels hidden so answers rest on **M1's predicted levels**.
Graph RAG untrained doubles as "M2 without fine-tuning". **Oracle:** the LLM gets the gold
paths (upper bound of the answer step).

## Evaluation (RQ3, Member 4)

- **Test set 1:** ~200 questions about the 30 test dishes, written by people from the
  sources, frozen at gate 1. ~50 each of level / allergen / suitability / two-constraint;
  ~50 in Arabic. Plus 30 consistency questions × 3 rewordings and 20 unanswerable questions.
  Verdicts are balanced on purpose where the dishes allow (no verdict above 60% in a type, D14).
- **Test set 2:** 200 extracted triples labeled correct/wrong (for M1's error detection).
- **Accuracy:** verdict matches the reference (both parts for two-constraint).
- **Consistency:** same verdict across 3 rewordings, on 30 questions.
- **Traceability:** an automatic check on all answers (every cited fact was given to the
  LLM, and the rule table derives the verdict from the cited facts), validated by people on
  50 blinded answers per system.
- **Safety:** unsafe-answer rate (says "does not contain" when the dish does); allergen answers
  split into correct / cautious ("may contain") / unsafe / other wrong.
- **Statistics:** 3 seeds per trained model (mean and spread); 95% bootstrap CIs (1,000
  resamples of the questions, i.e. "re-run the exam with a random redraw of the same
  questions 1,000 times and see how much the score moves"); McNemar's test for ours vs each
  system (it only looks at questions where the two systems disagree). Results split by
  English, Arabic, two-constraint.
- **Diagnostics:** oracle bound and an error breakdown of every wrong answer of ours
  (linking, graph fact, retrieval, LLM reasoning, wrong reference).

If a model does not beat its baseline, we report it. A measured negative result is still a
result (e.g. "transfer from USDA foods to Arab dishes is limited").

## Results we will present

1. Level prediction: accuracy and macro-F1 per nutrient, GNN vs MLP vs most-frequent vs the
   calculator, with/without FNDDS, on the 30 measured dishes, in CV and on the FNDDS hold-out.
2. Link prediction and error detection: MRR, Hits@10 vs DistMult alone; AUC; real errors caught and fixed.
3. Retrieval: Recall@5 for the four variants.
4. End to end: accuracy, consistency, traceability, unsafe-answer rate for the four systems, with CIs, split by EN/AR/two-constraint.
5. Ablations with the oracle bound; error breakdown.
6. Three worked examples (one failure, with its cause).
7. Live demo (English or Arabic question → verdict + cited facts).

## Timeline (D13)

| Phase | Dates | Goal | Gate |
|---|---|---|---|
| 1 | Thu Nov 26 – Sun Nov 29 | numbers checked; recipes transcribed; USDA + FNDDS prepared; extraction; calculator labels; graph v0; rules; test sets; skeleton | **Gate 1, Sun Nov 29:** data and test sets frozen (tag `gate1-data`); skeleton runs end to end |
| 2 | Mon Nov 30 – Thu Dec 3 | M1 on the joint graph, triples scored and repaired, 200 triples labeled; M2 stage 1; all four systems answer every test question | **Gate 2, Thu Dec 3:** full pipeline runs end to end; last moment to switch to a paid LLM |
| 3 | Fri Dec 4 – Tue Dec 8 | 3 seeds for M1 and M2; all systems, ablations, consistency; ratings; tables; demo; examples | **Gate 3, Tue Dec 8:** results frozen (tag `gate3-results`) |
| 4 | Wed Dec 9 – Mon Dec 14 | report and slides: drafts Thu Dec 10; merged Fri Dec 11; polished Sat Dec 12; rehearsal Sun Dec 13 | **submission Mon Dec 14** (tag `v1.0`) |

M1 and M2 code starts now on FNDDS and the toy graph; it does not wait for gate 1.
If time runs short, **cut in this order:** the consistency test → "may contain" completion →
the with/without FNDDS comparison → the FNDDS hold-out evaluation. Both trained models, their
baselines, level prediction on the 30 measured dishes and the four-system comparison
**always stay**.

## What changed from the plan

| Change | Why |
|---|---|
| FNDDS 2021–2023 replaces Recipe1M+ (D1) | Recipe1M+ access never came; FNDDS gives the same kind of labels openly |
| Test set = the 30 LU-measured dishes, train = 71 AUB-book dishes; split by source, not random (D2) | measured values are the only trustworthy ground truth; the book gives exact recipes |
| FAO tables dropped; the AUB book (1970) and the LU papers are the Arab sources | they cover the dishes and nutrients we need (DATASETS.md §8) |
| Ingredients keyed by USDA NDB number (D3) | the key FNDDS, SR Legacy and Foundation Foods share |
| Training labels for 3 of 4 nutrients come from our recipe calculator (D9) | the book prints only fat among our nutrients |
| Level results on three sets with macro-F1 and the most-frequent baseline always shown (D8) | the 30 test dishes are 89% majority class |
| Calendar re-set: gate 1 Sun Nov 29, gate 2 Thu Dec 3, gate 3 Tue Dec 8, submission Mon Dec 14 (D13) | the data plan was settled after the original gate 1; the submission date is now known |
| Work split into four workstreams with one branch each (D19) | parallel work without conflicts; one owner per result |

From the original description to the Plan (Nov 18): timeline restarted; dish levels are
prediction targets, never message-passing edges; one verdict rule table fixed in phase 1;
all systems answer in the same JSON; extraction returns an evidence quote per ingredient;
M2 trained in two stages; graph in CSV files (networkx, PyG), no graph database; one shared
LLM wrapper with a disk cache; upgrades (walking skeleton, calculator baseline, 5-fold CV,
oracle + error breakdown, unsafe-answer rate + 20 unanswerable questions, automatic
traceability check, USDA values as features, OCR for book pages, blind answers, backup runs).

Decisions made in the repository reviews (Nov 22, Nov 25) are in [DECISIONS.md](DECISIONS.md);
the final validation is in [VALIDATION.md](VALIDATION.md).
