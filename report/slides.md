# P12 slides: the 14 slides

Make one slide per heading in Google Slides "P12 slides": the heading is the title, the bullets are
the slide, and **Notes** goes into the speaker notes. Slides 6–11, 13 and 14 have a title and an
owner only: their owners fill them. Numbers in double braces: `python report/fill.py report/slides.md`,
then paste from data/local/report/slides.md.

## 1 · Arab dishes, health questions, and answers nobody can check

- "Is kibbeh OK for someone with diabetes?" A language model answers fluently.
- The answer can be wrong, can change when you ask again, and cites nothing.
- Few Arab dishes have measured nutrient data to check it against.

**Notes:** Owner: Jad (draft: Amen). Start with the question, not with the method.

## 2 · Our thesis: a graph, a GNN and a trained retriever make answers checkable

- RQ1: can a GNN predict the levels of dishes it never saw measured, and find wrong facts?
- RQ2: does a trained retriever bring the right facts more often?
- RQ3: is the whole system more accurate, consistent, traceable and safe?

**Notes:** Owner: Jad (draft: Amen). One sentence per question. Say now that we report negative
results: the audience will see one on slide 7.

## 3 · The system: the language model may use five facts and must cite them

- Picture: the flowchart of docs/PROJECT.md (question → M2 picks five facts → cited answer), with
  M1 and M2 in blue.
- M1 builds and repairs the graph; M2 searches it; the language model only writes the sentence.

**Notes:** Owner: Jad (draft: Amen). Follow one question through the picture. The trained parts are
the blue boxes.

## 4 · Train on calculated labels, test on measured ones

- Train: 71 Arab dishes from a 1970 AUB book, levels calculated from grams, and thousands of USDA
  foods.
- Test: 30 dishes measured in a Lebanese laboratory.
- Split by source; no dish is on both sides.

**Notes:** Owner: Jad (draft: Amen). The exam picture: study worked examples, then an exam marked by
a laboratory. Most test dishes are "medium", so we always show the most frequent level next to ours.

## 5 · One graph: Arab dishes and USDA foods meet at shared ingredients

- {{graph_stats|Part=Nodes|Type=all|Count}} nodes, {{graph_stats|Part=Edges|Type=all|Count}} edges,
  every fact with its source.
- {{graph_stats|Type=contains|Source=llm|Count}} ingredient facts read from Arab recipes by a language
  model; precision on 200 checked by hand: {{extraction_quality|Measure=Precision|Value}}.
- We froze the extraction: its errors are M1's task.

**Notes:** Owner: Jad (draft: Amen). Example: tahini in hummus and in a USDA food is one node.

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

**Notes:** Owner: Jouni. This is the negative result slide 2 promised: say the losses as clearly as
the wins. Most test dishes are "medium", so by accuracy the most frequent level is ahead on fat
and salt; that is why we lead with macro-F1. If asked about test dishes in training: DECISIONS
D48 (two dishes, no effect on the results).

## 8 · M2: a retriever trained to spot the right facts

**Notes:** Owner: Moussa.

## 9 · RQ2: how often the right facts are in the top five

**Notes:** Owner: Moussa.

## 10 · RQ3: four systems, one language model, the same questions

**Notes:** Owner: Amen.

## 11 · What each part adds: ablations and the oracle

**Notes:** Owner: Amen.

## 12 · Live demo

- A question in English, then one in Arabic.
- Verdict, sentence, and the facts behind it with their sources.
- "This is a research prototype, not medical advice."

**Notes:** Owner: Jad (draft: Amen). Start the Colab cell 10 minutes before. Use the example buttons:
they are about training dishes. Point at one source and at the "predicted" badge if there is one. If
anything fails, play the 2-minute backup video at once.

## 13 · Conclusions: what worked, what did not

**Notes:** Owner: Amen.

## 14 · Questions

**Notes:** Owner: Amen.
