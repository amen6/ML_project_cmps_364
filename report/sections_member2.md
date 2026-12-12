# P12 report: sections 4 and 7.1 (RQ1), Member 2 (Jouni)

Draft with marks. `python report/fill.py report/sections_member2.md` puts the numbers of
`results/tables/` in place of each double-brace mark and writes the copy to paste into "P12 report"
(`data/local/report/sections_member2.md`). Run it again whenever a table changes (G16 fills the
real-error rows of `rq1_errors`). The numbers that are not in any table yet (graph sizes not
broken down there, the repair counts, the grid) come from `results/m1/*.json`, `configs/m1.yaml`
and DECISIONS D31/D38. Slides 6–7 are in `report/slides.md`.

---

## 4 M1: the graph neural network

**What M1 is for.** M1 learns from the knowledge graph, and it does two jobs. First, it
predicts the traffic-light level (low, medium or high per 100 g, UK front-of-pack cutoffs) of
fat, saturated fat, sugars and salt for every dish, including the Arab dishes that have no
measured values. Second, it scores every dish–ingredient fact, so wrong facts produced by LLM
extraction can be flagged and repaired.

**The graph M1 sees.** Graph v0 has {{graph_stats|Part=Nodes|Type=all|Count}} nodes:
{{graph_stats|Part=Nodes|Type=dish|Count}} dishes (101 Arab dishes and 3,597 FNDDS foods),
{{graph_stats|Part=Nodes|Type=ing|Count}} USDA ingredients,
{{graph_stats|Part=Nodes|Type=level|Count}} level nodes,
{{graph_stats|Part=Nodes|Type=allergen|Count}} allergen groups and
{{graph_stats|Part=Nodes|Type=cond|Count}} conditions. M1 passes messages over three of the
graph's relations (section 3.5), each in both directions, so the model has 6 relation types:
- `contains`: {{graph_stats|Part=Edges|Type=contains|Source=fndds|Count}} FNDDS recipe edges and
  {{graph_stats|Part=Edges|Type=contains|Source=llm|Count}} LLM-extracted Arab edges
- ingredient `has_level`: {{graph_stats|Part=Edges|Type=has_level|Source=usda|Count}} edges
  (from USDA values)
- `in_group`: {{graph_stats|Part=Edges|Type=in_group|Count}} edges (ingredient → allergen group)

The dishes' own nutrient levels are **labels, never edges**. If a dish's level were an edge, the
model could read the answer instead of predicting it. The code enforces this
(`schema.in_gnn_graph`): the training graph has no dish `has_level` edge.

**Node features.** Every node starts with a 384-dimensional embedding of its English name
(multilingual-e5-small). Ingredient nodes also get their four USDA values per 100 g (log-scaled).
FNDDS gram weights and FNDDS nutrient values are never inputs.

**The model in plain words.** Think of the graph as a small town. Each ingredient is a person
with a name tag: what it is called and what it contains. In one round of message passing,
every dish listens to its ingredients, and every ingredient listens to the dishes it appears
in, to its nutrient levels and to its allergen group. Afterwards, a dish's vector summarises
"what kind of food this is" from its ingredients. Technically, the encoder is an R-GCN: one
graph convolution layer with separate weights per relation type, hidden size 128, dropout 0.2.
Two heads read the node vectors:
- **Level head:** a two-layer classifier that maps a dish vector to 4 nutrients × 3 levels.
- **DistMult link head:** scores a (dish, ingredient) pair as the sum of the element-wise
  product of dish vector × relation vector × ingredient vector. A high score means "this dish
  plausibly contains this ingredient".

**Training.** The loss is the level loss plus the link loss (weight 1.0).
- **Level loss:** class-weighted cross-entropy per nutrient; missing labels are masked. The
  FNDDS foods (2,877 training rows) give 80% of it and the 61 Arab training dishes give 20%,
  so the small Arab set is not swamped.
- **Link loss:** binary cross-entropy of the true contains pairs against 5 random ingredients
  per pair.
- **Optimiser and stopping:** Adam, at most 200 epochs, early stopping (patience 20) on
  validation macro-F1. The validation set is 360 FNDDS foods plus 10 of the 71 Arab training
  dishes.
- **Settings:** chosen from a fixed 8-setting grid (hidden 64/128 × layers 1/2 × learning
  rate 1e-3/3e-4) on validation only. The grid chose hidden 128, one layer, learning rate 1e-3
  (validation macro-F1 0.660 vs 0.656 for the runner-up; DECISIONS D31, D38).
- **Seeds:** every result is run with seeds 0, 1 and 2.

**Labels and what is never seen.** The training labels of the 71 Arab training dishes come from
the 1970 AUB book: its printed fat, and saturated fat, sugars and salt computed from the recipe
with USDA values. The 30 test dishes are scored against measured values from the Lebanese
University (LU) papers, and their levels never reach any training run (main, CV or baselines).

**Five folds: error detection.** To score a fact fairly, the model must not have trained on it.
The {{graph_stats|Part=Edges|Type=contains|Source=llm|Count}} extracted Arab contains edges are
split into 5 folds within each dish, so each dish keeps about 80% of its ingredients in every
run. Each fold model is trained with its fold's edges hidden, then scores them. As a check, 10%
of each fold's ingredients are swapped (half for a random ingredient, half for the most similar
name), and these corruptions must score low. The same folds also hide one fifth of the training
dishes' labels, which gives cross-validated level predictions (`arab_cv`).

**Repair.** The threshold τ is the score that best separates the corruptions from the rest (best
F1, out-of-fold): τ = 0.074.
- **Removed:** every extracted fact scoring below τ is marked `removed` (rows are never
  deleted): 202 of 815.
- **Replaced:** for each removed fact, M1 scores the other USDA candidates of the same recipe
  mention and adds the best one above τ as a predicted fact: 138 replacements.
- **may_contain:** for each dish, the most likely allergen-bearing ingredient it does not list
  is added as `may_contain` if the model gives it at least 0.9 probability: 22 edges.

The repaired graph (`edges_repaired`) and M1's node vectors are what the question-answering
system and M2 use.

---

### 7.1 RQ1: levels, links and extraction errors

Does the graph model predict nutrient levels and catch extraction errors?

All numbers are macro-F1, mean ± SD over seeds 0–2, each next to its baselines: most-frequent
(the majority class of the training labels) and an MLP that sees the same node features (the
average of a dish's ingredient features) but no message passing. Sugars on the 30 test dishes
has a single class, so it has no macro-F1 (accuracy
{{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Sugars acc.}}
for M1, {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Sugars acc.}} for
most-frequent).

#### 7.1.1 Levels on the 30 measured Arab test dishes (main result)

| Model | Fat | Sat. fat | Salt |
|---|---|---|---|
| **M1 (R-GCN)** | **{{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat macro-F1}}** | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Sat. fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Salt macro-F1}} |
| MLP | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Fat macro-F1}} | **{{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Sat. fat macro-F1}}** | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Salt macro-F1}} |
| Most-frequent | {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Sat. fat macro-F1}} | **{{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Salt macro-F1}}** |

- **Fat:** M1 is the best model.
- **Saturated fat:** M1 and the MLP are level, both about twice most-frequent.
- **Salt:** M1 does worse than both baselines. 27 of the 30 test dishes have medium salt, and
  on those 27 M1 spreads its predictions over all three levels (7 low, 11 medium, 9 high;
  Figure RQ1-b).
- **Accuracy** puts most-frequent ahead on fat and salt, and M1 ahead on saturated fat: M1
  {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat acc.}} /
  {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Sat. fat acc.}} /
  {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Salt acc.}}
  against most-frequent
  {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Fat acc.}} /
  {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Sat. fat acc.}} /
  {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Salt acc.}}
  (fat / saturated fat / salt). Most test dishes have medium fat (26 of 30) and medium salt
  (27 of 30), so always answering one level scores high accuracy there; macro-F1 gives the
  three levels equal weight.
- **A leak found late (DECISIONS D48):** three FNDDS training foods are the same dish as two
  test dishes ("Grape leaves stuffed with rice" is warak enab; "Rice, white, with lentils" is
  mujaddara). The alias filter missed them because the words come in another order. Nothing
  was re-run. Scoring seed 0 on the other 28 test dishes moves macro-F1 by less than 0.03: up on
  fat and salt, down on saturated fat. So the leak did not raise fat or salt, but we cannot rule
  out a small gain on saturated fat (numbers in D48).

#### 7.1.2 Cross-validated levels on the 71 Arab training dishes

| Model | Fat | Sat. fat | Sugars | Salt |
|---|---|---|---|---|
| **M1** | **{{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=M1 (R-GCN)|Fat macro-F1}}** | **{{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=M1 (R-GCN)|Sat. fat macro-F1}}** | **{{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=M1 (R-GCN)|Sugars macro-F1}}** | **{{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=M1 (R-GCN)|Salt macro-F1}}** |
| MLP | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=MLP (no graph)|Fat macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=MLP (no graph)|Sat. fat macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=MLP (no graph)|Sugars macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=MLP (no graph)|Salt macro-F1}} |
| Most-frequent | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=Most frequent level|Fat macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=Most frequent level|Sat. fat macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=Most frequent level|Sugars macro-F1}} | {{rq1_levels|Test set=71 Arab training dishes (5-fold CV)|Model=Most frequent level|Salt macro-F1}} |

On the larger cross-validated set, M1 is best on all four nutrients. Its lead over the MLP is
clear for fat and sugars and small for saturated fat and salt. Note that these labels are
partly calculated (book fat, computed saturated fat, sugars and salt), not measured.

#### 7.1.3 Levels on 360 held-out FNDDS foods

| Model | Fat | Sat. fat | Sugars | Salt |
|---|---|---|---|---|
| **M1** | **{{rq1_levels|Test set=FNDDS test foods|Model=M1 (R-GCN)|Fat macro-F1}}** | **{{rq1_levels|Test set=FNDDS test foods|Model=M1 (R-GCN)|Sat. fat macro-F1}}** | **{{rq1_levels|Test set=FNDDS test foods|Model=M1 (R-GCN)|Sugars macro-F1}}** | **{{rq1_levels|Test set=FNDDS test foods|Model=M1 (R-GCN)|Salt macro-F1}}** |
| MLP | {{rq1_levels|Test set=FNDDS test foods|Model=MLP (no graph)|Fat macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=MLP (no graph)|Sat. fat macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=MLP (no graph)|Sugars macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=MLP (no graph)|Salt macro-F1}} |
| Most-frequent | {{rq1_levels|Test set=FNDDS test foods|Model=Most frequent level|Fat macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=Most frequent level|Sat. fat macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=Most frequent level|Sugars macro-F1}} | {{rq1_levels|Test set=FNDDS test foods|Model=Most frequent level|Salt macro-F1}} |

M1 beats the MLP on every nutrient with very small spread. One caveat: on the earlier graph
without the Arab ingredients, the MLP reached about 0.67 here (mean over the four nutrients), as
high as M1. Its drop came when
the Arab ingredients were added, so we do not read this gap as a gain from message passing
alone.

#### 7.1.4 With and without FNDDS (30 test dishes)

| Model, trained on | Fat | Sat. fat | Salt |
|---|---|---|---|
| M1, Arab + FNDDS | **{{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat macro-F1}}** | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Sat. fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Salt macro-F1}} |
| M1, Arab only (61 dishes) | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=no|Fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=no|Sat. fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=no|Salt macro-F1}} |
| MLP, Arab + FNDDS | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Fat macro-F1}} | **{{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Sat. fat macro-F1}}** | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Salt macro-F1}} |
| MLP, Arab only (61 dishes) | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=no|Fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=no|Sat. fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=no|Salt macro-F1}} |
| Most-frequent | {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Fat macro-F1}} | {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Sat. fat macro-F1}} | **{{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Salt macro-F1}}** |

Adding the 3,597 FNDDS foods helps M1 on fat (+0.21) and saturated fat (+0.09), and makes no
difference for salt. Trained on the Arab dishes alone, M1 is unstable: saturated fat ranges
from 0.13 to 0.47 across seeds. Without FNDDS, both the MLP and most-frequent beat M1 on fat
and on salt; M1 stays ahead of both only on saturated fat. For the MLP the picture
is mixed: FNDDS helps it on saturated fat, but on fat the MLP trained without FNDDS scores higher
than with it, about as high as M1 with FNDDS. The MLP without FNDDS is unstable too (one seed
stopped at epoch 1 and predicts a single class), so that fat score rests on few, disagreeing
seeds. On salt, no model beats most-frequent, with or without FNDDS.

#### 7.1.5 M1 against the USDA recipe calculator (20 test dishes with a book recipe, seed 0)

| Model | Fat | Sat. fat | Salt |
|---|---|---|---|
| Calculator | **{{rq1_levels|Test set=Arab test dishes with a book recipe|Model=USDA calculator|Fat macro-F1}}** | **{{rq1_levels|Test set=Arab test dishes with a book recipe|Model=USDA calculator|Sat. fat macro-F1}}** | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=USDA calculator|Salt macro-F1}} |
| M1 | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=M1 (R-GCN)|Fat macro-F1}} | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=M1 (R-GCN)|Sat. fat macro-F1}} | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=M1 (R-GCN)|Salt macro-F1}} |
| Most-frequent | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=Most frequent level|Fat macro-F1}} | {{rq1_levels|Test set=Arab test dishes with a book recipe|Model=Most frequent level|Sat. fat macro-F1}} | **{{rq1_levels|Test set=Arab test dishes with a book recipe|Model=Most frequent level|Salt macro-F1}}** |

Computing a dish's nutrients from its recipe and USDA values beats M1 clearly on fat and
saturated fat. M1 is better than the calculator only on salt, where most-frequent beats both.
The calculator needs a full recipe with grams, which M1 does not; but where a recipe exists, it
is the stronger method.

#### 7.1.6 Link prediction (163 held-out Arab ingredient edges, filtered ranking among 1,160 ingredients)

| Model | MRR | Hits@10 |
|---|---|---|
| **M1 (R-GCN + DistMult head)** | **{{rq1_links|Model=M1 (R-GCN)|MRR}}** | **{{rq1_links|Model=M1 (R-GCN)|Hits@10}}** |
| DistMult alone (no message passing) | {{rq1_links|Model=DistMult alone|MRR}} | {{rq1_links|Model=DistMult alone|Hits@10}} |

Message passing makes the link head about five times better at ranking a dish's missing
ingredient. The absolute numbers are low: the right ingredient is in the top 10 for only 14% of
the held-out edges. When M1 finds it, it usually ranks it first (Hits@10 is barely above MRR).

#### 7.1.7 Error detection and repair

- **Injected corruptions (seed 0, out-of-fold):** AUC
  {{rq1_errors|Triples=Injected corruptions, all|Metric=AUC|Value}}
  ({{rq1_errors|Triples=Injected corruptions, all|Metric=AUC|Size}}). By kind, it is
  {{rq1_errors|Triples=Injected corruptions, random ingredient|Metric=AUC|Value}} for random
  swaps but **{{rq1_errors|Triples=Injected corruptions, similar ingredient|Metric=AUC|Value}},
  chance, for swaps to a similar-named ingredient**, the realistic kind of linking error.
- **Repair (τ = 0.074):** 202 of 815 extracted facts removed (25%), 138 replaced, 22
  may_contain edges added. For scale: Jad's spot check of 20 random USDA links found 7 wrong.
- **Real errors (200 hand-labelled facts):** AUC
  {{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=AUC|Value}};
  wrong facts caught
  {{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=Wrong triples caught|Value}};
  correct facts removed (false alarms)
  {{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=Correct triples removed|Value}};
  caught facts fixed by the replacement
  {{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=Caught triples fixed|Value}}.
- **What the real errors show:** 36 of the 37 wrong facts are wrong USDA matches: the
  ingredient was linked to the wrong USDA food (error types in section 3.6). That is the
  similar-name kind of error, yet on these real errors M1 ranks wrong facts above correct ones
  clearly better than chance, unlike on the injected similar-name swaps. At the repair threshold,
  though, it removes **more correct facts than it catches wrong ones**. A removed fact is about
  twice as likely to be wrong as a random one, but most removed facts are still correct, so the
  repair is a weak filter. The threshold was set on the injected corruptions, never on these
  labels (LEAKAGE rule 11), and 37 wrong facts is a small sample.

#### 7.1.8 What RQ1 shows (summary)

- **Where M1 is strongest:** fat on the measured Arab dishes, every nutrient in
  cross-validation and on FNDDS, and link prediction, where message passing clearly helps.
- **Where it is weak:** salt, where it does worse than guessing the majority class. A recipe
  calculator beats it on fat and saturated fat wherever a recipe exists. It cannot tell a
  correct ingredient from an injected similar-named wrong one, and on the hand-labelled facts
  its repair removes more correct facts than wrong ones.
- **FNDDS:** pre-training on FNDDS foods is what makes M1 work on 61 Arab training dishes
  (fat, saturated fat). It does not help the MLP on fat, only on saturated fat.

Figures: RQ1-a `results/figures/m1_macro_f1.png` (per-nutrient macro-F1 of each model on the
three sets, with the most-frequent line); RQ1-b `results/figures/m1_confusion.png` (M1 on the 30
test dishes, fat and salt, seed 0).
