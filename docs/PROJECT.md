# The project in one page (and a bit)

Course: Advanced Machine Learning (deep learning), AUB, CMPS 364. Project 12, team of four.
Due mid-December 2026. Sources of truth, in order: **Plan.pdf (Nov 18)**, then the team work
plan, then the original P12 description (Nov 11). Where they differ, the plan wins; the
differences are listed at the end of this page.

## The problem

Ask an LLM "Is kibbeh OK for someone with diabetes?" and you get a fluent answer that can
be wrong, can change if you ask again, and cites nothing you can check. LLMs also know
little about Arab dishes, and most Arab dishes have **no measured nutrient data** at all.

## Our answer

1. Build a **knowledge graph** of Arab dishes: what each dish contains, its fat / saturated
   fat / sugars / salt levels, which allergen groups its ingredients belong to, and rules
   from dietary guidelines ("high sugars: limit for diabetes"). Every fact keeps its source.
2. Train **two neural networks** (this is the deep learning contribution):
   - **M1, a graph neural network**, learns from 50,637 Western recipes with nutrient labels
     and predicts Arab dishes' levels from their ingredients. It also spots and fixes
     ingredient facts the LLM extracted wrongly.
   - **M2, a retriever**, picks the 5 graph facts that answer a question (English or Arabic).
3. An LLM writes the final answer **only from those 5 facts** and cites them.

**Thesis we test:** a GNN and a trained retriever make graph-based answers about Arab dishes
more accurate, consistent and traceable than a plain LLM or standard text retrieval.

The LLM is a tool (it drafts extraction, writes training questions, writes the final
sentence). It is never the result we claim.

```mermaid
flowchart LR
  subgraph build["Build the graph (once)"]
    S["Sources<br/>Arab recipes, AUB/FAO tables,<br/>USDA, guidelines"] --> X["LLM extraction<br/>ingredients → USDA foods"]
    X --> M1["<b>M1: the GNN</b><br/>predicts levels, removes bad<br/>triples, adds may-contain"]
    R["Recipe1M+<br/>50,637 labeled recipes"] -->|trains| M1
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

## The knowledge graph

Five node types: **dish, ingredient, nutrient level, allergen group, condition**.
Six edge types (exact formats in [DATA_CONTRACTS.md](DATA_CONTRACTS.md)):

| Edge | Example | Comes from |
|---|---|---|
| dish `contains` ingredient | tabbouleh contains bulgur | Recipe1M+ lists; LLM extraction for Arab recipes |
| ingredient `has_level` level | tahini has fat: high | USDA per 100 g |
| ingredient `in_group` allergen | tahini in sesame | allergen map, by hand |
| dish `has_level` level | kibbeh has saturated fat: high | Recipe1M+ labels; AUB and FAO tables |
| level `limit_for` / `avoid_for` condition | sugars: high limit for diabetes | rules from WHO, diabetes and heart guidelines |
| dish `may_contain` ingredient | mujaddara may contain cumin | predicted by M1 |

- **Levels** use the UK front-of-pack traffic-light cutoffs per 100 g (`foodkg/levels.py`),
  the same ones behind the Recipe1M+ labels, so the training labels and the Arab labels match.
- **USDA SR Legacy ids are the shared key.** Recipe1M+ ingredients are already matched to
  USDA; we link each Arab-recipe ingredient to USDA too, so Arab dishes and Western recipes
  meet at the **same ingredient nodes**. Without this, nothing M1 learns can transfer.
- **Size:** ~100 Arab dishes + 50,637 Recipe1M+ recipes (sampled down if GPU time is short).

## M1: the GNN (Member 2)

*Plain-language version.* Think of each ingredient as a person in a small town. Each person
starts with a name tag (a text embedding of its name, plus its USDA nutrients). In each round
of "message passing", every dish listens to its ingredients, and every ingredient listens to
the dishes it appears in and to its nutrient levels. After two rounds, a dish's vector
summarises "what kind of food this is" from its ingredients. A small classifier then reads
that vector and says low / medium / high for each nutrient.

- **R-GCN** = a GNN where each *kind* of edge (contains, has_level, in_group, and their
  reverses: 6 relation types) has its own weights, so "contains" and "is in allergen group"
  are treated differently.
- **DistMult** = a scorer for a triple (head, relation, tail): multiply the three vectors
  element by element and add up. High score = "this fact looks true". We use it to find
  wrong extracted ingredients (low score) and propose missing ones (high score, not in the graph).
- **Training:** 50,637 Recipe1M+ recipes + the 70% training Arab dishes (weighted to ~20%
  of the level loss so 70 dishes are not drowned by 50,000). Test-dish levels are hidden.
- **What it is tested on (RQ1):** macro-F1 per nutrient on the held-out Arab dishes, and with
  5-fold cross-validation over all Arab dishes; link prediction (MRR, Hits@10) on 20% hidden
  ingredient edges; error detection AUC on injected corruptions and on 200 hand-labeled real
  triples.
- **Baselines:** most-frequent level; an **MLP** on the average of the ingredients' features
  (same inputs, no graph); **DistMult alone** (no GNN layers); M1 trained on Arab dishes
  only (what Recipe1M+ adds); a **USDA calculator** (grams × USDA values) for recipes that give
  quantities. The MLP and DistMult-alone comparisons isolate what message passing adds.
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

## The answer step and the four systems (Members 3 and 4)

Same LLM (Qwen2.5-7B-Instruct, 4-bit, temperature 0), same prompt, same JSON output
`{"verdict", "reason", "cited"}` for every system. They differ only in the facts given:

| System | Facts given to the LLM |
|---|---|
| LLM only | none |
| Text RAG | top 5 text passages (recipes, table rows, guideline sentences), untrained encoder |
| Graph RAG, untrained | top 5 graph paths, untrained encoder, repaired graph |
| **Ours** | top 5 graph paths ranked by M2, M1-repaired graph |

Ablations: ours on the graph **before repair**; **M2 stage 1 only** (no M1 embeddings);
ours with test dishes' table levels hidden so answers rest on **M1's predicted levels**.
Graph RAG untrained doubles as "M2 without fine-tuning". **Oracle:** the LLM gets the gold
paths (upper bound of the answer step).

## Evaluation (RQ3, Member 4)

- **Test set 1:** ~200 questions about the 30% test dishes, written by people from the
  sources, frozen at gate 1. ~50 each of level / allergen / suitability / two-constraint;
  ~50 in Arabic. Plus 30 consistency questions × 3 rewordings and 20 unanswerable questions.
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
result (e.g. "transfer from Western recipes to Arab dishes is limited").

## Results we will present

1. Level prediction: macro-F1 per nutrient, GNN vs MLP vs most-frequent, with/without
   Recipe1M+, held-out and cross-validated, and vs the USDA calculator.
2. Link prediction and error detection: MRR, Hits@10 vs DistMult alone; AUC; real errors caught and fixed.
3. Retrieval: Recall@5 for the four variants.
4. End to end: accuracy, consistency, traceability, unsafe-answer rate for the four systems, with CIs, split by EN/AR/two-constraint.
5. Ablations with the oracle bound; error breakdown.
6. Three worked examples (one failure, with its cause).
7. Live demo (English or Arabic question → verdict + cited facts).

## Timeline (restarted Nov 18)

| Week | Dates | Goal | Gate |
|---|---|---|---|
| 1 | Nov 18–24 | Arab data, graph v0, 200 test questions; Recipe1M+ prepared; GNN and retriever code started | **Gate 1, Tue Nov 24:** test set frozen (tag `gate1-data`); 10-dish skeleton runs end to end |
| 2 | Nov 25–Dec 1 | M1 trained, triples scored and repaired, 200 triples labeled; retriever v1; all four systems answer every test question | **Gate 2, Tue Dec 1:** full pipeline runs end to end; last moment to switch to a paid LLM |
| 3 | Dec 2–8 | 3 seeds for M1 and M2; all systems, ablations, consistency; ratings; tables; demo; examples | **Gate 3, Tue Dec 8:** results frozen (tag `gate3-results`) |
| 4 | from Dec 9 | report and slides; drafts Fri Dec 11; merge Sat Dec 12; rehearse Sun 13 and Mon 14; tag `v1.0` | submission (confirm the date) |

If time runs short, **cut in this order:** the consistency test → "may contain" completion →
the with/without Recipe1M+ comparison. Both trained models, their baselines, level
prediction and the four-system comparison **always stay**.

## What changed from the original description (Nov 11 → Plan, Nov 18)

| Change | Why |
|---|---|
| Timeline restarts Nov 18; GNN work on Recipe1M+ runs in parallel with Arab data entry in week 1 | the description's week 1 had passed |
| Dish levels are prediction targets for M1, never edges it passes messages over | otherwise M1 reads the answer |
| Ingredients keyed by USDA **SR Legacy** ids | Recipe1M+ was matched to SR foods |
| One verdict rule table, fixed in week 1, used by test writers and the graph | "fine / limit / avoid" means the same everywhere |
| All systems answer in the same JSON | scoring is a script |
| LLM extraction returns an evidence quote per ingredient | labeling triples is a quick check |
| M2 trained in two stages | stage 1 alone is the "without M1 embeddings" ablation |
| Graph in CSV files (networkx for paths, PyG for training); no graph database | nothing to host |
| One shared LLM wrapper with a disk cache, temperature 0 | reproducible, free reruns |
| Demo moves to Member 1 (week 3); alias table → Member 3; rule table → Member 4; USDA prep → Member 2 | balances week 1 |
| Upgrades: walking skeleton, USDA calculator baseline, 5-fold CV for levels, oracle run + error breakdown, unsafe-answer rate + 20 unanswerable questions, automatic traceability check, USDA values as features, OCR for book pages, 40 blind answers, backup runs | each answers a question an examiner would ask |

Decisions made after the plan (in the repository review) are in [DECISIONS.md](DECISIONS.md).
