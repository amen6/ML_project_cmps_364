# P12 slides: the 14 slides

Make one slide per heading in Google Slides "P12 slides": the heading is the title, the bullets are
the slide, and **Notes** goes into the speaker notes. Slides 6–11, 13 and 14 have a title and an
owner only: their owners fill them. Numbers in double braces: `python report/fill.py report/slides.md`,
then paste from data/local/report/slides.md.

## 1 · Arab dishes, health questions, and answers nobody can check

- "Is hummus OK for someone with heart disease and a sesame allergy?" A language model answers
  fluently.
- The answer can be wrong, can change when you ask again, and cites nothing.
- Few Arab dishes have measured nutrient data to check it against.

**Notes:** Owner: Jad (draft: Amen). Start with the question, not with the method. Keep this one
question for slides 3 and 5: the graph answers it as a chain of facts.

## 2 · Our thesis: a graph, a GNN and a trained retriever make answers checkable

- RQ1: can a GNN predict the levels of dishes it never saw measured, and find wrong facts?
- RQ2: does a trained retriever bring the right facts more often?
- RQ3: is the whole system more accurate, consistent, traceable and safe than the language model
  alone, retrieval over text (standard RAG) and graph retrieval without training?

**Notes:** Owner: Jad (draft: Amen). One sentence per question. Say now that we report negative
results: the audience will see one on slide 7, and on slide 11 that the gain comes from the measured
facts in the graph, not from the two models.

## 3 · The system: the language model may use five facts and must cite them

- Picture, two rows. Building: sources → language-model extraction + USDA matching → knowledge
  graph ← M1 checks and repairs it. Answering: question (English or Arabic) → find the dish →
  candidate graph paths → M2 ranks them → top 5 facts → language model → verdict + cited facts.
  M1 and M2 in blue.
- M1 builds and repairs the graph; M2 searches it; the language model only writes the sentence.

**Notes:** Owner: Jad (draft: Amen). Follow the hummus question through the picture. The trained
parts are the blue boxes. If asked "why not SPARQL": questions come in free English and Arabic, a
formal query needs exact entity ids; we collect the paths of the known shapes once the dish is found
(what a query template would do) and add linking and a trained ranker around it.

## 4 · Train on calculated labels, test on measured ones

- Train: 71 Arab dishes from a 1970 AUB book, levels calculated from grams, and thousands of USDA
  foods.
- Test: 30 dishes measured in a Lebanese laboratory.
- Split by source; no dish is on both sides.

**Notes:** Owner: Jad (draft: Amen). The exam picture: study worked examples, then an exam marked by
a laboratory. Most test dishes are "medium", so we always show the most frequent level next to ours.

## 5 · One graph: Arab dishes and USDA foods meet at shared ingredients

- Every fact is a triple with its source: (hummus, *contains*, tahini) → (tahini, *in group*,
  sesame); (hummus, *has level*, saturated fat: medium) → (saturated fat: medium, *limit for*,
  heart disease).
- 5 node types, 6 relations: *contains*, *has level*, *in group*, *limit for*, *avoid for*, and
  *may contain* (predicted by M1 only). {{graph_stats|Part=Nodes|Type=all|Count}} nodes,
  {{graph_stats|Part=Edges|Type=all|Count}} edges.
- Structured (lab tables, USDA), semi-structured (recipes in grams, through our calculator) and
  unstructured data (ingredient text, read by a language model:
  {{graph_stats|Type=contains|Source=llm|Count}} facts, precision on 200 checked by hand
  {{extraction_quality|Measure=Precision|Value}}) all become triples.
- We froze the extraction: its errors are M1's task.

**Notes:** Owner: Jad (draft: Amen). Example: tahini in hummus and in a USDA food is one node. Why a
graph and not text: the questions are chains of facts (dish → ingredient → allergen; dish → level →
rule), and the graph stores the chains; text RAG gets the same information as passages (slide 10).

## 6 · M1: a graph neural network that reads a dish from its ingredients

- Picture: dish → *contains* → ingredient → *has_level* → USDA level; ingredient → *in_group* →
  allergen group.
- One R-GCN layer, two heads: the dish's level of fat, saturated fat, sugars and salt (low /
  medium / high), and a DistMult head: is this ingredient really in this dish?
- A dish's own levels are what we predict, so they are never links in the graph.
- 5 folds: each of the {{graph_stats|Type=contains|Source=llm|Count}} extracted facts is scored by a
  model that never saw it; low scores are removed and replaced.

**Notes:** Owner: Jouni. The town picture: each dish learns from its ingredients, each ingredient
from its dishes, levels and allergen group. Say the label rule plainly: if a dish's level were a
link, the model would read the answer.

## 7 · RQ1: what M1 learned, next to the most frequent level

- Fat on the 30 measured dishes (macro-F1): M1
  {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat macro-F1}},
  MLP without the graph
  {{rq1_levels|Test set=30 Arab test dishes|Model=MLP (no graph)|Trained with FNDDS=yes|Fat macro-F1}},
  most frequent level
  {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Fat macro-F1}}.
- Cross-validation on the training dishes: M1 is best on all 4 nutrients.
- The USDA foods help M1: fat
  {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=no|Fat macro-F1}}
  → {{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat macro-F1}}
  (not the MLP on fat: it scores higher without them).
- Missing ingredients: MRR {{rq1_links|Model=M1 (R-GCN)|MRR}} vs
  {{rq1_links|Model=DistMult alone|MRR}} without the graph.
- Where M1 loses: salt (below the most frequent level), the recipe calculator on fat and
  saturated fat, and wrong ingredients with a similar name (AUC
  {{rq1_errors|Triples=Injected corruptions, similar ingredient|Metric=AUC|Value}}, chance).
- Real extraction errors: AUC
  {{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=AUC|Value}}, but the
  repair removes more correct facts
  ({{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=Correct triples removed|Value}})
  than it catches wrong ones
  ({{rq1_errors|Triples=Real extraction errors (hand-labeled triples)|Metric=Wrong triples caught|Value}}).

**Notes:** Owner: Jouni. This is the negative result slide 2 promised: say the losses as clearly as
the wins. Most test dishes are "medium", so by accuracy the most frequent level is ahead on fat
and salt; that is why we lead with macro-F1. If asked about test dishes in training: DECISIONS
D48 (two dishes; no gain on fat or salt, a small gain on saturated fat can't be ruled out).

## 8 · M2: a retriever trained to spot the right facts

- Question → linked dish → up to 300 candidate paths (≤ 3 steps) → ranker → top 5 → the language
  model, which answers in JSON and cites the facts it used.
- Stage 1: multilingual-e5-small trained to put the gold path above the others (in-batch and hard
  negatives).
- Stage 2: the same score plus a small network that reads M1's vectors of the path's nodes.
- Trained on 5,556 template questions (672 more for validation) about training dishes only, in
  English and Arabic.

**Notes:** Owner: Moussa. The deck of cards: every candidate path is a card with one fact, and M2
learns to put the right cards on top. Say that M2 never saw a test question or a test dish.

## 9 · RQ2: how often the right facts are in the top five

- Recall@5: BM25 {{rq2_retrieval|Retriever=Keywords (BM25)|Recall@5}}, untrained encoder
  {{rq2_retrieval|Retriever=Untrained encoder|Recall@5}}, M2 stage 1
  {{rq2_retrieval|Retriever=M2 stage 1|Recall@5}}, M2 stage 1 + 2
  {{rq2_retrieval|Retriever=M2 stage 1 + 2|Recall@5}}.
- By language: English {{rq2_splits|Retriever=M2 stage 1 + 2|English}}, Arabic
  {{rq2_splits|Retriever=M2 stage 1 + 2|Arabic}} (M2 stage 1 + 2).
- Why it misses: Table 7.2c, all 11 misses checked by hand; 10 are Arabic dish names that were
  not linked, or linked to the wrong dish.

**Notes:** Owner: Moussa. If stage 2 does not beat stage 1, say it plainly: M1's vectors did not
help the retriever here.

## 10 · RQ3: four systems, one language model, the same questions

- Accuracy on 200 test questions: LLM only {{rq3_systems|System=LLM only|Seed=0|Accuracy [95% CI]}},
  text RAG {{rq3_systems|System=Text RAG|Seed=0|Accuracy [95% CI]}}, graph RAG untrained
  {{rq3_systems|System=Graph RAG, untrained retriever|Seed=0|Accuracy [95% CI]}}, **ours
  {{rq3_systems|System=Ours (M1 + M2)|Seed=0|Accuracy [95% CI]}}** (McNemar p < 0.05 against each).
- Level questions: ours {{rq3_splits|System=Ours (M1 + M2)|Level (n = 50)}}; two constraints:
  ours {{rq3_splits|System=Ours (M1 + M2)|Two-constraint (n = 50)}}, the best of the four.
- Unsafe allergen answers: ours {{rq3_safety|System=Ours (M1 + M2)|Unsafe-answer rate [95% CI]}},
  text RAG {{rq3_safety|System=Text RAG|Unsafe-answer rate [95% CI]}}.
- Same verdict on 3 rewordings: ours
  {{rq3_consistency_unanswerable|System=Ours (M1 + M2)|Same verdict on 3 rewordings (n = 30)}}.
- Verdict follows from the cited facts: ours
  {{rq3_traceability|System=Ours (M1 + M2)|Verdict follows from the cited facts}}.

**Notes:** Owner: Amen. Same model, same prompt, five facts each: only the facts differ. Ours wins,
but the gain is level questions; say that suitability and two-constraint questions stay hard for
every system, and that even ours is wrong on almost half.

## 11 · What each part adds: ablations and the oracle

- Graph before M1's repair: {{rq3_ablations|System=Ours, graph before repair|Seed=0|Accuracy [95% CI]}}
  (p = {{rq3_ablations|System=Ours, graph before repair|Seed=0|McNemar p}}): no change.
- M2 stage 1 only, without M1's vectors:
  {{rq3_ablations|System=Ours, M2 stage 1 only|Seed=0|Accuracy [95% CI]}}
  (p = {{rq3_ablations|System=Ours, M2 stage 1 only|Seed=0|McNemar p}}): no change.
- M1's predicted levels instead of the measured ones:
  {{rq3_ablations|System=Ours, M1's predicted levels|Seed=0|Accuracy [95% CI]}}
  (p = {{rq3_ablations|System=Ours, M1's predicted levels|Seed=0|McNemar p}}).
- Oracle, the gold paths given:
  {{rq3_ablations|System=Oracle (gold paths given)|Seed=0|Accuracy, questions with gold paths (n = 167)}}
  on the questions that have them (ours
  {{rq3_ablations|System=Ours (M1 + M2)|Seed=0|Accuracy, questions with gold paths (n = 167)}}).

**Notes:** Owner: Amen. Say the negative results plainly: the repair and M1's vectors change
nothing we can measure, and ours' gain rests on the measured levels in the graph. The oracle is
how far the answer step gets with the right facts.

## 12 · Live demo

- A question in English, then one in Arabic.
- Verdict, sentence, and the facts behind it with their sources.
- "This is a research prototype, not medical advice."

**Notes:** Owner: Jad (draft: Amen). Start the Colab cell 10 minutes before. Use the first three
example buttons: they are about training dishes. Do not use the fourth (tarator, Arabic): its verdict
is right but its reason is wrong, the kind of language-model error of section 8. Point at one source
and at the "predicted" badge if there is one. If anything fails, play the 2-minute backup video
(Drive, P12-data/demo_backup.mp4) at once.

## 13 · Conclusions: what worked, what did not

- **Worked:** the graph makes answers checkable; with a measured value in it, ours is the most
  accurate, most consistent and safest system.
- **Did not:** M1's predictions cannot yet replace a measurement; M1's repair and its vectors in
  the retriever did not change the answers; two-constraint and Arabic questions stay hard.
- **Next:** check the verdict against the cited facts before answering; more measured Arab dishes
  to train and test M1.

**Notes:** Owner: Amen. One line per research question (RQ1 from slide 7, RQ2 from slide 9, RQ3
from slides 10–11). End on the thesis: checkable, and right where the graph knows.

## 14 · Questions

- Code, data sources and every result table: the repository (tag `v1.0`).
- A research prototype, not medical advice.

**Notes:** Owner: Amen. Likely questions: why the gain is mostly level questions (the measured
levels in the graph, slide 11); why the repair did not help (slide 7); how the references were
checked (section 6).
