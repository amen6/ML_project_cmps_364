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

**Notes:** Owner: Jouni.

## 7 · RQ1: what M1 learned, next to the most frequent level

**Notes:** Owner: Jouni.

## 8 · M2: a retriever trained to spot the right facts

- Question → linked dish → up to 300 candidate paths (≤ 3 steps) → ranker → top 5 → the language
  model, which answers in JSON and cites the facts it used.
- Stage 1: multilingual-e5-small trained to put the gold path above the others (in-batch and hard
  negatives).
- Stage 2: the same score plus a small network that reads M1's vectors of the path's nodes.
- Trained on 6,228 template questions about training dishes only, in English and Arabic.

**Notes:** Owner: Moussa. The deck of cards: every candidate path is a card with one fact, and M2
learns to put the right cards on top. Say that M2 never saw a test question or a test dish.

## 9 · RQ2: how often the right facts are in the top five

- Recall@5: BM25 {{rq2_retrieval|Retriever=Keywords (BM25)|Recall@5}}, untrained encoder
  {{rq2_retrieval|Retriever=Untrained encoder|Recall@5}}, M2 stage 1
  {{rq2_retrieval|Retriever=M2 stage 1|Recall@5}}, M2 stage 1 + 2
  {{rq2_retrieval|Retriever=M2 stage 1 + 2|Recall@5}}.
- By language: English {{rq2_splits|Retriever=M2 stage 1 + 2|English}}, Arabic
  {{rq2_splits|Retriever=M2 stage 1 + 2|Arabic}} (M2 stage 1 + 2).
- Why it misses: Table 7.2c, 20 misses checked by hand.

**Notes:** Owner: Moussa. If stage 2 does not beat stage 1, say it plainly: M1's vectors did not
help the retriever here.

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
