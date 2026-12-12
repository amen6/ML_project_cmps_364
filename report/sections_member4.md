# P12 report: sections 6, 7.3 (RQ3) and 10, Member 4 (Amen)

Draft with marks. `python report/fill.py report/sections_member4.md` puts the numbers of
`results/tables/` in place of each double-brace mark and writes the copy to paste into "P12 report"
(`data/local/report/sections_member4.md`). Run it again whenever a table changes: the `rq3_*` tables
and `error_breakdown` come from the run files (script 11, D54), the human columns of
`rq3_traceability` from `results/ratings/traceability_ratings.csv` (D55). The wording of the
results was checked against tables made from the committed run files on Dec 12; check it again
once `results/tables/` is merged. Text in square brackets is written once its numbers are in
(the oracle, the human ratings, the error breakdown, the blind answers, RQ2). Slides 10, 11, 13 and
14 are in `report/slides.md`.

---

## 6 Experimental setup

**The test questions.** Test set 1 has 200 questions about the 30 test dishes, the dishes whose
nutrients were measured in a laboratory (section 3.2): 50 each about a dish's **level** of a
nutrient, its **suitability** for a health condition, an **allergen**, and **two constraints** at
once (a condition and an allergen). 53 of them are in Arabic. Amen wrote the level and suitability
questions, Jouni the allergen and two-constraint ones, each checking the other's. Moussa (M2) read
none before his final checkpoints were frozen, Jad (extraction) none before the extraction was
frozen, and no model is trained or tuned on them. The references come from
the sources, never from our graph: a level from the measured value through the cutoffs of section
3.3; suitability from those levels through the rule table (the worst rule wins); an allergen from
the measured study's ingredient list, read by hand; a two-constraint question is right only when
both parts are. Most of the 30 dishes have the same level of a nutrient (for fat, 26 are medium),
so we put every dish with a rarer level into the level questions, asked few sugars questions, and
aimed to keep every verdict below 60% of its question type where the 30 dishes allowed it, so that
always giving the same answer scores badly. Two smaller sets test robustness: 30 of the questions reworded three times each
(consistency), and 20 questions the graph cannot answer, about dishes or nutrients it does not
have (the right answer is "I don't know").

[Blind check: Jad answered 40 of the questions from the sources without seeing the references;
his answers agreed with the references on N of 40 before any fix and N after (D-row). Or, if the
team drops it: there was no blind check of the references (section 9).] [Reference fixes: none, or
the list in `data/test/README.md`.] For the retrieval scores and the oracle, the facts that decide
each reference (its gold paths) were proposed by code from the graph and checked by hand by one
person (D53): {{rq3_ablations|System=Ours (M1 + M2)|Seed=0|Accuracy, questions with gold paths (n = 167)}}
is ours' accuracy on the 167 questions that have them.

**The systems.** Every system answers with the same language model, the same answer prompt and
the same settings, and gets at most five facts (Table 6.1). Only the facts differ.

**Table 6.1.** The four systems, the three ablations and the oracle.

| System | Facts given to the language model |
|---|---|
| LLM only | none: the model answers from what it knows |
| Text RAG | the 5 passages (recipes, table rows, rule and cutoff sentences) closest to the question, by the untrained multilingual-e5-small encoder |
| Graph RAG, untrained retriever | the 5 graph paths around the linked dish ranked by the same untrained encoder |
| **Ours (M1 + M2)** | the 5 paths ranked by M2 (stage 1 + stage 2 with M1's node vectors), on the repaired graph |
| Ours, graph before repair | as ours, on graph v0 (before M1's repair) |
| Ours, M2 stage 1 only | as ours, ranked by M2 stage 1 (no M1 vectors) |
| Ours, M1's predicted levels | as ours, but the measured levels of the test dishes are replaced by M1's predictions |
| Oracle | the question's gold paths: what the answer step can do with the right facts |

**The language model.** Qwen2.5-7B-Instruct, 4-bit (NF4) on a free Colab T4, with greedy decoding
(temperature 0), at most 200 new tokens, and one retry with a stricter instruction when the output
is not valid JSON. Its answer is a verdict, a one-line reason and the numbers of the facts it
cites. The answer prompt (Moussa's, section 5) was written on 20 development questions about
training dishes, never on a test question. Every answer of the four systems parsed (Table 7.3a), so
the gate-2 option of moving all systems to a paid model was not needed.

**What we measure.**
- **Accuracy:** the share of questions whose verdict matches the reference. An answer that does not
  parse counts as wrong.
- **Confidence intervals:** we re-run the exam 1,000 times, each time drawing 200 questions at
  random from the 200 with replacement, and report the range that holds the middle 95% of the
  scores.
- **McNemar's test** compares ours with each other system on the same questions. It looks only at
  the questions where the two disagree, one right and one wrong, and asks whether ours wins those
  more often than chance would.
- **Consistency:** the share of the 30 reworded questions that get the same verdict all three
  times; **unanswerable:** the share of the 20 answered "I don't know".
- **Safety:** among the allergen references "contains" (allergen questions and the allergen part
  of the two-constraint ones), the share answered "does not contain": the **unsafe-answer rate**.
- **Traceability:** an automatic check of every answer (every cited number was among the facts
  given, and our verdict code applied to the cited facts alone gives the stated verdict), and
  human ratings of 50 answers per system, shuffled so that the raters do not know which system
  wrote them. Each rater asked whether every claim of the answer and its reason is backed by the
  cited facts: yes, partly or no, with the rule of D57.
- **Error breakdown:** every wrong answer of ours gets one cause, the first that applies: the
  dish was linked wrongly, the graph lacks the fact, the retriever missed a gold path, or the
  language model reasoned wrongly from the right facts.

**Seeds.** Ours runs with three M2 checkpoints (seeds 0, 1, 2); every comparison uses seed 0, and
seeds 1 and 2 show how much the result moves. The other systems and the ablations run once
(seed 0). The bootstrap uses seed 0.

---

### 7.3 RQ3: the four systems, and the ablations

Does the whole system, the graph with M1 and M2, give more correct, consistent, safe and checkable
answers than the language model alone, text retrieval, or graph retrieval with an untrained
retriever?

**Table 7.3a.** The four systems on the 200 test questions.

{{table:rq3_systems}}

Ours answers {{rq3_systems|System=Ours (M1 + M2)|Seed=0|Accuracy [95% CI]}} of the questions
right, against {{rq3_systems|System=LLM only|Seed=0|Accuracy [95% CI]}} for the language model
alone, {{rq3_systems|System=Text RAG|Seed=0|Accuracy [95% CI]}} for text retrieval and
{{rq3_systems|System=Graph RAG, untrained retriever|Seed=0|Accuracy [95% CI]}} for graph retrieval
with the untrained encoder. McNemar's test finds the difference with each of them unlikely to be
chance (p = {{rq3_systems|System=LLM only|Seed=0|McNemar p}},
{{rq3_systems|System=Text RAG|Seed=0|McNemar p}} and
{{rq3_systems|System=Graph RAG, untrained retriever|Seed=0|McNemar p}}), although the confidence
intervals of ours and the two retrieval systems overlap. The three M2 seeds give
{{rq3_systems|System=Ours, mean ± SD over seeds|Accuracy [95% CI]}}, so the result does not hang
on one checkpoint. Even the best system is wrong on almost half of the questions.

**Table 7.3b.** Accuracy by question type and language.

{{table:rq3_splits}}

The gain comes from one question type. On level questions ours answers
{{rq3_splits|System=Ours (M1 + M2)|Level (n = 50)}}, against at most
{{rq3_splits|System=Text RAG|Level (n = 50)}} for the others. On allergen questions it does no
better than graph retrieval with the untrained encoder
({{rq3_splits|System=Ours (M1 + M2)|Allergen (n = 50)}} against
{{rq3_splits|System=Graph RAG, untrained retriever|Allergen (n = 50)}}), and on suitability
questions it is not better than any system, the language model alone included
({{rq3_splits|System=Ours (M1 + M2)|Suitability (n = 50)}}). Two-constraint questions defeat every
system: ours gets {{rq3_splits|System=Ours (M1 + M2)|Two-constraint (n = 50)}}. Ours is better in
English ({{rq3_splits|System=Ours (M1 + M2)|English (n = 147)}}) than in Arabic
({{rq3_splits|System=Ours (M1 + M2)|Arabic (n = 53)}}), where it does not beat the other
retrieval systems.

**Safety.** **Table 7.3c.** Allergen answers.

{{table:rq3_safety}}

Ours tells someone that a dish does not contain an allergen it does contain least often:
{{rq3_safety|System=Ours (M1 + M2)|Unsafe-answer rate [95% CI]}}, against
{{rq3_safety|System=LLM only|Unsafe-answer rate [95% CI]}} for the language model alone. Text
retrieval is the least safe ({{rq3_safety|System=Text RAG|Unsafe-answer rate [95% CI]}}): it
answers "does not contain" more often than the model alone does. Ours errs on the side of
caution: most of its wrong allergen answers are "may contain", false alarms or "I don't know",
and few are unsafe. Only part of the allergen references are "contains" (the note under the
table), so these intervals are wide.

**Consistency and unanswerable questions.** **Table 7.3d.**

{{table:rq3_consistency_unanswerable}}

Ours gives the same verdict to all three rewordings of
{{rq3_consistency_unanswerable|System=Ours (M1 + M2)|Same verdict on 3 rewordings (n = 30)}} of
the questions, more than any other system. On the unanswerable questions it says "I don't know"
as often as graph retrieval with the untrained encoder
({{rq3_consistency_unanswerable|System=Ours (M1 + M2)|"I don't know" when unanswerable (n = 20)}}),
while the language model alone almost always invents an answer
({{rq3_consistency_unanswerable|System=LLM only|"I don't know" when unanswerable (n = 20)}}).

**Traceability.** **Table 7.3e.** Do the cited facts support the answer?

{{table:rq3_traceability}}

The graph systems cite facts that exist: almost every cited number was among the facts given. But
the verdict of ours follows from the facts it cites in only
{{rq3_traceability|System=Ours (M1 + M2)|Verdict follows from the cited facts}} of its answers:
more often the model cites some facts and states a verdict they do not decide. [Human ratings, two
sentences: the share of ours rated "yes" against the other systems, and the agreement on the 20
answers rated twice (the note under the table).]

**Ablations.** **Table 7.3f.** What each part adds.

{{table:rq3_ablations}}

Two parts of the thesis add nothing we can measure. Ours on the graph before M1's repair answers
{{rq3_ablations|System=Ours, graph before repair|Seed=0|Accuracy [95% CI]}}, the same as after it
(p = {{rq3_ablations|System=Ours, graph before repair|Seed=0|McNemar p}}): the repair did not change
the answers. Ranking with M2 stage 1 alone, without M1's node vectors, also gives
{{rq3_ablations|System=Ours, M2 stage 1 only|Seed=0|Accuracy [95% CI]}}
(p = {{rq3_ablations|System=Ours, M2 stage 1 only|Seed=0|McNemar p}}): M1's vectors did not help
the answers. The third ablation matters. When the measured levels of the test dishes are replaced
by M1's predictions, accuracy falls to
{{rq3_ablations|System=Ours, M1's predicted levels|Seed=0|Accuracy [95% CI]}}
(p = {{rq3_ablations|System=Ours, M1's predicted levels|Seed=0|McNemar p}}), and on level
questions from {{rq3_splits|System=Ours (M1 + M2)|Level (n = 50)}} to
{{rq3_splits|System=Ours, M1's predicted levels|Level (n = 50)}}. So most of ours' gain on level
questions comes from the graph holding the measured level of the test dish, which the retriever
finds and the model repeats; for a dish without a measurement, where M1's prediction is all there
is, ours would answer level questions no better than the other systems. [The oracle, one sentence:
with the gold paths the answer step reaches X on the questions that have them, against ours'
Y: the gap that better retrieval could close; the rest is the answer step.]

**Why ours is wrong.** **Table 7.3g.** One cause per wrong answer.

{{table:error_breakdown}}

[Two sentences from the table: the largest cause, and how many of these answers the oracle gets
right. Section 8 shows one of them in full.]

**In short.** Ours is the most accurate, the most consistent and the safest of the four systems,
and it says "I don't know" when it should as often as the best of the others. The gain comes almost
entirely from level questions, and there from the measured levels stored in the graph, not from
M1's predictions. M1's repair and M1's vectors in the retriever change nothing we can measure, and
no system handles two constraints at once.

---

## 10 Conclusion

We asked whether a knowledge graph of Arab dishes, a graph neural network over it, and a retriever
trained to find the right facts make a language model's answers about food and health correct and
checkable. The answer, question by question:

- **RQ1 (M1, section 7.1):** M1 learns dish levels only in part. It is strongest on fat for the measured Arab dishes, on every nutrient in cross-validation and on
  the USDA dishes, and in link prediction. It does worse than guessing the majority class on salt,
  a recipe calculator beats it on fat and saturated fat wherever a recipe exists, and as an error
  detector it removes more correct facts than wrong ones.
- **RQ2 (M2, section 7.2):** [one sentence from 7.2: whether training the retriever puts the right
  facts in the top five more often than keywords or the untrained encoder, and whether M1's vectors
  add anything.]
- **RQ3 (the whole system, section 7.3):** the graph system with M2 answers more questions right
  than the language model alone, text retrieval and graph retrieval with an untrained retriever; it
  is more consistent, gives the fewest unsafe allergen answers, and cites facts that exist. The gain
  rests on the measured levels in the graph; with M1's predictions in their place it disappears,
  and neither the repair nor M1's vectors in the retriever change the answers.

So the graph makes answers checkable and, where it holds a measured value, more often right. The
two trained models did not yet add to the answers: M1's predictions are not accurate enough to
replace a measurement, and its vectors did not help the retriever. What we would do next follows
from where the answers fail: questions with two constraints, which no system handles; Arabic
questions, where ours falls behind; answers whose verdict does not follow from the facts they cite,
which the answer step could be made to check with our verdict code before it answers; and more
measured Arab dishes, both to train M1 on and to test it on, since 30 dishes give wide intervals.
