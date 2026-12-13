# P12 report: sections 2, 5 and 7.2 (RQ2), Member 3 (Moussa)

Draft with marks. `python report/fill.py report/sections_member3.md` puts the numbers of
`results/tables/` in place of each double-brace mark and writes the copy to paste into "P12 report"
(`data/local/report/sections_member3.md`). Run it again whenever a table changes: `rq2_retrieval`
and `rq2_splits` come from the test runs of script 10 (S15), `rq2_misses` from the misses checked by
hand (S16). Text in square brackets is written once the numbers are in. Slides 8–9 are in
`report/slides.md`.

---

## 2 Related work

**Retrieval-augmented generation over graphs.** Retrieval-augmented generation gives a language
model passages fetched for each question instead of relying on what it memorised [Lewis et al.,
2020]. GraphRAG builds a graph from the documents and retrieves from it [Edge et al., 2024]. In
knowledge-graph question answering, QA-GNN scores the graph around a question with a graph neural
network [Yasunaga et al., 2021], and GNN-RAG uses a GNN to pick the graph paths a language model
then reads [Mavromatis and Karypis, 2024]. Our system is of this kind: it retrieves short paths of a
food graph, and the language model may only answer from them and must cite them.

**Food knowledge graphs and nutrition questions.** FoodKG links recipes, ingredients and USDA
nutrient values in one graph for food recommendation [Haussmann et al., 2019]. Chen et al. [2021]
answer personalised food questions as constrained question answering over such a graph, with
dietary preferences and health guidelines as constraints. Both cover Western recipes in English. We
build a smaller graph of Arab dishes, with measured values for the test dishes and questions in
English and Arabic.

**Dense retrieval and contrastive training.** BM25 ranks by shared words [Robertson and Zaragoza,
2009]. Dense retrievers encode the question and each passage as vectors and rank by similarity; DPR
trains two encoders on question–passage pairs, using the other passages of the batch as negatives
[Karpukhin et al., 2020]. This in-batch negatives loss goes back to Henderson et al. [2017] and is
the MultipleNegativesRankingLoss of Sentence-BERT [Reimers and Gurevych, 2019]. E5 pre-trains such
an encoder contrastively on weakly paired text [Wang et al., 2022]; its multilingual version covers
Arabic [Wang et al., 2024], and it is the encoder we start from.

**GNN embeddings in retrieval.** Relational GCNs learn one vector per entity of a knowledge graph
from its typed neighbours [Schlichtkrull et al., 2018]. QA-GNN and GNN-RAG use such vectors to
decide which part of the graph matters for a question. Our stage 2 adds M1's node vectors to the
text score of each path, to test whether what M1 learned about dishes and ingredients helps the
retriever pick the right facts.

**References (section 2)**
- Chen, Y., Subburathinam, A., Chen, C.-H. and Zaki, M. J. (2021). Personalized food recommendation
  as constrained question answering over a large-scale food knowledge graph. *WSDM*.
- Edge, D. et al. (2024). From local to global: a graph RAG approach to query-focused
  summarization. arXiv:2404.16130.
- Haussmann, S. et al. (2019). FoodKG: a semantics-driven knowledge graph for food recommendation.
  *ISWC*.
- Henderson, M. et al. (2017). Efficient natural language response suggestion for Smart Reply.
  arXiv:1705.00652.
- Karpukhin, V. et al. (2020). Dense passage retrieval for open-domain question answering. *EMNLP*.
- Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks.
  *NeurIPS*.
- Mavromatis, C. and Karypis, G. (2024). GNN-RAG: graph neural retrieval for large language model
  reasoning. arXiv:2405.20139.
- Reimers, N. and Gurevych, I. (2019). Sentence-BERT: sentence embeddings using Siamese BERT-networks.
  *EMNLP-IJCNLP*.
- Robertson, S. and Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond.
  *Foundations and Trends in Information Retrieval* 3(4).
- Schlichtkrull, M. et al. (2018). Modeling relational data with graph convolutional networks.
  *ESWC*.
- Wang, L. et al. (2022). Text embeddings by weakly-supervised contrastive pre-training.
  arXiv:2212.03533.
- Wang, L. et al. (2024). Multilingual E5 text embeddings: a technical report. arXiv:2402.05672.
- Yasunaga, M., Ren, H., Bosselut, A., Liang, P. and Leskovec, J. (2021). QA-GNN: reasoning with
  language models and knowledge graphs for question answering. *NAACL*.

---

## 5 M2 and the answer step

**The path from a question to an answer.** Every graph system runs the same four steps; only the
ranker in step 3 differs.
1. **Linking.** The question is matched against the English and Arabic names of every dish,
   condition and allergen group (exact match first, then a fuzzy match with a threshold of 90 out
   of 100). The nutrient is found from a short word list. No dish found means no facts, and the
   system answers "I don't know".
2. **Candidate paths.** From the linked dish, the graph is walked up to 3 steps, keeping the paths
   that end at what the question asks about: a level, an allergen group, or the rule of a
   condition. Each path becomes one sentence ("Tabbouleh contains bulgur. Bulgur is in the gluten
   group."). A dish has at most 300 candidate paths.
3. **Ranking.** A ranker orders the candidates and the top 5 go to the language model. Every system
   passes exactly 5 facts.
4. **The answer.** The five facts go, numbered, into one prompt shared by every system. Qwen2.5-7B
   -Instruct (4-bit, temperature 0) must answer in JSON with a verdict, a one-sentence reason and
   the numbers of the facts it used. An answer that does not parse is retried once and otherwise
   counts as wrong.

**M2 in plain words: spot the right card.** Think of the candidate paths as a deck of cards, each
with one fact written on it. The ranker's job is to put the cards that answer the question on top.
BM25 counts shared words, and the untrained encoder compares meanings. M2 is the same encoder
(multilingual-e5-small), trained on our own questions to spot the right cards.

**Stage 1: the encoder.** The question (prefixed "query: ") and each path (prefixed "passage: ") are
encoded, and the score is their cosine similarity. Training uses the in-batch negatives loss: for
each question, its gold path must score higher than the other paths in the batch and than 3 hard
negatives, the wrong paths of the same question that the untrained encoder ranked highest. Batch
size 32, learning rate 2e-5, 2 epochs, seeds 0, 1 and 2.

**Stage 2: adding M1.** The stage 1 encoder is frozen. Each path also gets the mean of M1's node
vectors over the nodes it passes through (dish, ingredient, level, allergen group). A small
two-layer network reads the question vector and this mean and adds a correction to the scaled
cosine: score = 20 × cosine + MLP. Its last layer starts at zero, so training starts exactly from
stage 1. The loss is the cross-entropy of the softmax over all candidates of a question, with the
gold paths as targets. M1's vectors come only from its main run with seed 0, never from a
cross-validation fold.

**The training questions.** M2 never sees a test question. We wrote 50 question templates (12 about
levels, 12 about allergens, 13 about a condition, 13 with two constraints). The language model
paraphrased each 20 times in English and 20 times in Arabic; we kept the paraphrases that kept
every slot, 1,557 of them. Each was filled with training dishes only, giving 6,228 questions; a
check stops the script if any test dish appears. The training dishes were split once, so that 7 of
them (and their 672 questions) are used only for validation; 5,556 questions about the other 64
dishes train M2. The gold paths of a question come from the same rules that decide the reference
answers (`foodkg.verdict`). Questions whose answer has no fact to point to ("does not contain", "I
don't know") have no gold path and only shape the negatives.

**What validation showed.** On the validation questions, stage 1 puts the gold paths in the top 5
for almost every question, far above BM25 and the untrained encoder. Stage 2 did not improve on it.
Its first version did worse, because the network's output drowned the differences in cosine; with
the scale of 20 and the zero start it comes close to stage 1 but stays slightly below on every seed.
The validation questions are paraphrases of the same templates as the training questions, so they
are easier than the test questions, which were written by people.

---

### 7.2 RQ2: retrieval

Does training the retriever, and adding M1's vectors, put the right facts in the top five?

Recall@5 is the share of test questions whose gold paths are **all** in the top 5 (both parts for a
two-constraint question). Questions without a gold path are left out (the table says how many are
left). The gold paths of the test questions were proposed by code from the graph and checked by
hand (section 9).

**Table 7.2a.** Recall@5 of the four retrievers on the test questions.

{{table:rq2_retrieval}}

Training makes the difference: M2 stage 1 reaches a Recall@5 of
{{rq2_retrieval|Retriever=M2 stage 1|Recall@5}}, against
{{rq2_retrieval|Retriever=Keywords (BM25)|Recall@5}} for BM25 and
{{rq2_retrieval|Retriever=Untrained encoder|Recall@5}} for the same encoder before training. Adding
M1's vectors did not help: stage 1 + 2 reaches {{rq2_retrieval|Retriever=M2 stage 1 + 2|Recall@5}}
and is below stage 1 on every seed.

**Table 7.2b.** Recall@5 by question type and language.

{{table:rq2_splits}}

Level questions are the hardest for every retriever (stage 1:
{{rq2_splits|Retriever=M2 stage 1|Level}}). Arabic questions fall behind English ones for M2
(stage 1: {{rq2_splits|Retriever=M2 stage 1|English}} in English,
{{rq2_splits|Retriever=M2 stage 1|Arabic}} in Arabic), while the two baselines do better in Arabic;
the misses below show why.

**Why M2 misses.** We planned to take 20 misses of stage 1 and stage 1 + 2 (seed 0) at random, but
the two have only 11 misses together, so we took all of them and gave each one cause, the first
that applies: the dish was not linked; a gold path was not among the candidates; the gold paths were ranked 6 to 20; they were ranked lower; or the graph lacks the
fact. The code decides the first four and a person checked each one.

**Table 7.2c.** Why M2 missed, on all 11 of its misses (seed 0).

{{table:rq2_misses}}

Linking causes {{rq2_misses|Reason=linking failed|All}} of the 11 misses: the same five Arabic
questions fail in both variants, four because the Arabic dish name (for example yakhnet bamieh or
kousa mihshi) was not linked at all and one because chicken shawarma was linked to meat shawarma.
Only one miss is the ranker's (a two-constraint question of stage 1 + 2 whose saturated-fat path
came 6th), so the next work is on linking Arabic dish names, not on the candidates or the ranker.
