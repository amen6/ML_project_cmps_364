<!-- Sections of Member 1 (Jad), drafted by Amen (docs/DECISIONS.md, D39). Numbers in double braces come
from results/tables/: run `python report/fill.py report/sections_member1.md` and paste the filled
copy from data/local/report/. Sentences in [square brackets] wait for a result or a decision:
finish or delete them, never paste them as they are. -->

## Abstract

Language models answer food and health questions fluently, but the answers can be wrong, change
with the wording, and cite nothing; for Arab dishes there is little measured data to check them
against. We build a knowledge graph of 101 Arab dishes, whose facts are triples with a source each,
linked to USDA foods, allergen groups and dietary guidelines, and train two models on it: M1, a
graph neural network that predicts nutrient levels and flags wrongly extracted facts, and M2, a
retriever that picks the five graph facts a language model must answer from. We compare four
systems that share one language model and one prompt on 200 hand-written questions in English and
Arabic. The share our system answers correctly is
{{rq3_systems|System=Ours (M1 + M2)|Seed=0|Accuracy [95% CI]}}, against {{rq3_systems|System=Text RAG|Seed=0|Accuracy [95% CI]}} for retrieval over text passages,
{{rq3_systems|System=Graph RAG, untrained retriever|Seed=0|Accuracy [95% CI]}} for graph retrieval
without training and {{rq3_systems|System=LLM only|Seed=0|Accuracy [95% CI]}} for the language model
alone, and it gives fewer unsafe allergen answers
({{rq3_safety|System=Ours (M1 + M2)|Unsafe-answer rate [95% CI]}}; text retrieval
{{rq3_safety|System=Text RAG|Unsafe-answer rate [95% CI]}}). Both models learn: M2 finds all needed
facts for {{rq2_retrieval|Retriever=M2 stage 1 + 2*|Recall@5}} of the questions (keywords:
{{rq2_retrieval|Retriever=Keywords (BM25)|Recall@5}}), and M1 beats its baselines on held-out USDA
foods (fat macro-F1 {{rq1_levels|Test set=FNDDS test foods|Model=M1 (R-GCN)|Fat macro-F1}}, most
frequent level {{rq1_levels|Test set=FNDDS test foods|Model=Most frequent level|Fat macro-F1}}). But
the end-to-end gain comes from the measured levels stored in the graph: removing M1's repair or M2's
second stage changes nothing measurable, and answering from M1's predicted levels instead drops
accuracy to {{rq3_ablations|System=Ours, M1's predicted levels|Accuracy [95% CI]}}. Most remaining
errors (a share of {{error_breakdown|Cause=LLM reasoning|Share}}) are the language model misreading facts it
was given. A second version (v2) therefore lets our rule table read the retrieved facts; its settings were
chosen on validation questions about training dishes, and every system was then evaluated once on
a new test set of 160 questions, made and locked before v2 existed. There v2 answers {{test2_systems|System=Ours v2 (M2 top 5 + complete facts)|Seed=0|Accuracy [95% CI]}}
correctly (v1: {{test2_systems|System=Ours v1 (M1 + M2)|Accuracy [95% CI]}}). With the same rule reader and five facts each, M2's facts give {{test2_systems|System=Graph + rule reader, M2 top 5|Accuracy [95% CI]}},
against {{test2_systems|System=Text RAG + rule reader, top 5|Accuracy [95% CI]}} for text retrieval and {{test2_systems|System=Graph + rule reader, untrained retriever top 5|Accuracy [95% CI]}} for the untrained retriever; read in full, text
generated from the same tables does as well as the graph. The main limitation is the size of the measured test set: 30
dishes, most of them at the same level.

## 1 Introduction

Ask a language model "Is kibbeh OK for someone with diabetes?" and it returns a fluent answer. The
answer may be wrong, it may change when the question is worded differently, and it names no source
a reader can check. For dishes of the Arab world the problem is harder: few of these dishes have
published, measured nutrient values, so there is often nothing to compare the answer with.

**Our answer** has three parts.

1. A **knowledge graph** of 101 Arab dishes: what each dish contains, its levels of fat, saturated
   fat, sugars and salt, the allergen groups of its ingredients, and rules from dietary guidelines
   ("high salt: avoid with high blood pressure"). Every fact keeps its source.
2. **Two trained models.** M1, a graph neural network, learns from thousands of USDA foods and 71
   Arab dishes (61 for training, 10 for validation) how ingredients drive nutrient levels; it
   predicts the levels of a dish and gives low scores to ingredient facts that look wrong. M2, a fine-tuned multilingual retriever, ranks
   the facts of the graph for a question in English or Arabic.
3. A language model that writes the final answer **from the five retrieved facts only** and cites
   them. It is a tool in this project; the results we report are about M1, M2 and the whole system.

**Why a knowledge graph.** The questions are chains of facts: an allergy question walks from the
dish to an ingredient to an allergen group, a health question from the dish to a nutrient level to
a guideline rule. A graph stores exactly these chains as triples (head, relation, tail), each with
its source, and joins sources that share nothing else: laboratory tables, a recipe book, USDA
databases, facts read from recipes by a language model, and guidelines. The same information as
plain text is what standard retrieval-augmented generation (RAG) searches, so our comparison with
text RAG shows what the structure adds. Questions arrive in free English and Lebanese Arabic, so
instead of a formal query language such as SPARQL, which needs exact entity identifiers, the system
links the question to the graph and ranks the candidate paths with a trained model.

**Thesis.** A graph neural network and a trained retriever make graph-based answers about Arab
dishes more accurate, more consistent and more traceable than a plain language model or standard
text retrieval. We test it with three questions:

- **RQ1.** Can M1 predict the nutrient levels of Arab dishes it has never seen measured, predict
  missing ingredients, and find the facts that were extracted wrongly?
- **RQ2.** Does training the retriever, and giving it M1's embeddings, find the needed facts more
  often than keyword search and the untrained encoder?
- **RQ3.** Does the whole system answer more accurately, consistently, traceably and safely than
  the language model alone, text retrieval, and graph retrieval without training?

**What we find.** The whole system is more accurate, safer and more traceable than the three
baselines, and M2 retrieves far better than keyword search. M1 learns transferable patterns on USDA
foods but not reliably on the 30 measured Arab dishes. Neither model changes the final accuracy: the
gain comes from grounding the answer in measured, structured facts, and the language model's
reasoning over those facts is the main source of error (sections 7 and 8). When our rule table reads the facts instead
(v2, section 7.4), every system improves; with that reader and five facts, M2's retrieval beats
text retrieval and the untrained retriever clearly, and given every fact of a dish, the graph and
text generated from the same tables are equal.

**Contributions.** (i) A knowledge graph of 101 Arab dishes whose facts each carry a source, joined
to USDA foods through shared ingredient nodes. (ii) An evaluation of transfer from USDA foods with
*calculated* levels to Arab dishes with *measured* levels, always next to the most frequent
level. (iii) A bilingual retriever over graph paths, trained without human labels. (iv) A
comparison of four systems that share one language model and one prompt, where the three retrieval
systems get five facts each, with hand-written questions, safety and traceability measures. Where a
model does not beat its baseline, we say so.

## 3 Data and the knowledge graph

### 3.1 Sources

| Source | What we take | Role |
|---|---|---|
| Lebanese University measurements (Hoteit et al. 2020, 2021; CC BY) | fat, saturated fat, sugars and sodium per 100 g, measured, for 30 dishes; their ingredient lists | labels and facts of the 30 test dishes |
| *Food Composition Tables for Use in the Middle East* (Pellett and Shadarevian, AUB, 1970) | recipes in grams; fat and water per 100 g | the 71 Arab training dishes |
| USDA FNDDS 2021–2023 (public domain) | ingredient lists and nutrient levels of Western foods | the large training set of M1 |
| USDA SR Legacy (public domain) | nutrient values per 100 g of 7,793 foods | ingredient nodes, features, the calculator |
| Guidelines of WHO, ADA, AHA and KDIGO | 13 rules, each with its quoted sentence | suitability facts |
| EU Regulation 1169/2011, Annex II | 14 allergen groups | allergen facts |

The book is under copyright: we store its numbers and ingredient names, never its text or photos,
and the typed recipes are not in our repository.

### 3.2 Split by source

The Arab dishes are split once, by where their values come from, not at random: the 30 dishes a
laboratory measured are the test set, the 71 dishes of the AUB book are the training set. In
plain words: the model studies worked examples whose answers were calculated, then sits an exam
whose answers were measured. Twenty test dishes also have a recipe in the book; those recipes are
used only for the calculator baseline, never for training. Two book dishes that nearly duplicate a
test dish are left out, and every FNDDS food whose name matches one of the 101 dishes is removed,
so that no American "hummus" teaches M1 a test dish.

### 3.3 Levels and the recipe calculator

Every value per 100 g becomes *low*, *medium* or *high* with the cutoffs of the UK front-of-pack
label (fat 3 and 17.5 g; saturated fat 1.5 and 5 g; sugars 5 and 22.5 g; salt 0.3 and 1.5 g), the
same function for every source. Salt is always computed from sodium (× 2.5).

Among our four nutrients the book prints only fat. The other three come from a calculator: it adds
what each ingredient brings (grams × USDA value) and divides by the weight of the *cooked* dish.
Cooking drives water off or, for rice, soaks it up, but the dry matter stays in the pot, and the
book prints the water of each cooked dish, so cooked weight = dry matter / (1 − water share). If
ingredients without a USDA value make up more than 5% of the weight, the nutrient gets no label.
Training labels per nutrient: {{note:rq1_levels|71 Arab training dishes (5-fold CV): labels per nutrient}}.

### 3.4 Extraction and USDA linking

A language model (Qwen2.5-7B-Instruct, temperature 0) reads each recipe and returns its
ingredients, each with a quote from the recipe as evidence. Code, not the model, keeps the line
number and the grams. Each ingredient is then linked to one USDA food: a search on words and on
multilingual-e5 embeddings proposes ten candidates and the language model picks one or none. Arabic
ingredient names are first mapped to English (*burghol* → bulgur).
In the recipes the graph is built from (the book recipe of each training dish, with the recipes it
refers to, and the published ingredient list of each test dish),
{{note:graph_stats|Ingredient mentions without a USDA link}} ingredient mentions found no USDA food
and gave no edge. A mention is counted once per recipe line, even when several dishes use that
recipe.

Extraction was then **frozen**. We corrected no extracted fact by hand, because finding these
errors is one of M1's tasks. Link corrections for the calculator live in a separate file that never
reaches the graph.

### 3.5 The graph

Every fact is a triple (head, relation, tail), for example (*hummus bi tahini*, *contains*,
*tahini*), (*tahini*, *in group*, *sesame*), (*hummus bi tahini*, *has level*, *saturated fat:
medium*), (*saturated fat: medium*, *limit for*, *heart disease*). Each triple also records its
source, its status (verified, extracted by the language model, or predicted by M1) and whether it
belongs to a training or a test dish, so every answer can say where its facts came from.

There are five node types (dish, ingredient, nutrient level, allergen group, condition) and six
relations: a dish *contains* an ingredient and *has* a level; an ingredient *has* a level and *is in*
an allergen group; a level is a *limit for* or should be *avoided for* a condition; and, predicted by
M1 only, a dish *may contain* an ingredient. Ingredient nodes are keyed by the USDA NDB number,
which FNDDS uses too: an Arab dish and a Western food that share an ingredient meet at the same
node. Shared ingredient nodes are how the graph connects them; the model's weights are shared as
well.

The graph has {{graph_stats|Part=Nodes|Type=all|Count}} nodes and {{graph_stats|Part=Edges|Type=all|Count}}
edges. {{graph_stats|Type=contains|Source=llm|Count}} *contains* edges come from the language model's
reading of Arab recipes, {{graph_stats|Type=contains|Source=fndds|Count}} from FNDDS.

**Table 3.1.** The knowledge graph (graph v0): nodes by type, edges by relation, source and status.
Node types: *ing* = ingredient, *cond* = health condition. Sources: *lu* = measured by the Lebanese
University, *aub* = printed in the AUB book, *calc* = our recipe calculator, *llm* = read from a
recipe by the language model, *manual* = our hand-made files (rules, allergen groups). Status:
*extracted* = not checked one by one, *verified* = taken from a published or hand-made source or
calculated from one.

{{table:graph_stats}}

A dish's nutrient levels are facts for answering questions, but for M1 they are labels: they are
never edges in the graph M1 sees (section 4).

### 3.6 Extraction quality

We drew 200 of the extracted *contains* facts at random and labeled each one against the recipe:
*correct* if the recipe has this ingredient and the USDA food is that ingredient in the form the
recipe uses. Precision is {{extraction_quality|Measure=Precision|Value}}
({{extraction_quality|Measure=Precision, training dishes*|Value}} on training dishes,
{{extraction_quality|Measure=Precision, test dishes*|Value}} on test dishes). Almost every error is
a wrong USDA match ({{extraction_quality|Measure=Wrong: wrong usda match|Value}} of the wrong facts;
{{extraction_quality|Measure=Wrong: not an ingredient|Value}} name an ingredient the recipe does not
have): the language model reads the ingredients correctly, and the mistakes come in matching them to
the right USDA food, often a cooked or processed form where the recipe uses the raw one. A second
member labeled 50 of the facts blind, without the first labels:
{{note:extraction_quality|50 triples were labeled by a second member, blind}}. The sample holds facts
the graph has, so it measures wrong facts, not missing ones.

**Table 3.2.** Extraction quality on the labeled *contains* facts.

{{table:extraction_quality}}

## 7.4 v2, and a fair comparison with the same reader (after v1's analysis)

*This section goes after Amen's 7.3 in the report.*

Section 8 shows that most of v1's wrong answers come from the language model misreading facts it
was given, for example reading *is a limit for* as *within the limit*. v2 keeps linking, the graph
and M2, and lets the phase-1 rule table read the facts: the verdict is the one the facts give under
the rules (the function behind the traceability check "verdict follows from the cited facts"), and
the reason quotes the facts used.

**A clean evaluation after looking at test set 1.** v2's settings were chosen on a validation set of
160 questions about the 71 training dishes only, with references from the sources (the book and
calculator levels, the rule table, the book recipe text read with the verdict guide's group words).
Two settings mattered there: letting a condition see every level of the dish and an allergen every
ingredient ("does not contain" needs the whole list), and the graph **without** M1's repair, which
had removed correct facts. Every system was then evaluated once on **test set 2**: 160 new questions
about the 30 test dishes, drawn at random from the combinations test set 1 never asked, with
references from the same sources (the generator first reproduces all 200 references of test set 1),
made and locked before v2 ran (decision log D64, D65, D67).

**One change at a time.** A rule reader cannot be given to the language model alone, so the table has
two blocks, compared only within themselves: the language model reads the facts (as in section 7.3),
or the rule table reads them. In the second block, the systems differ only in which facts they get:
five passages or graph facts chosen by a retriever, or every passage or fact of the dish.

**Table 7.4.** The systems on test set 2, by the reader of the facts.

{{table:test2_systems}}

**Table 7.5.** Rule-reader systems by question type on test set 2.

{{table:test2_systems_by_type}}

What the table shows:

- **The reader was the bottleneck for every system.** With the rule table reading its passages, text
  retrieval goes from {{test2_systems|System=Text RAG|Accuracy [95% CI]}} to {{test2_systems|System=Text RAG + rule reader, top 5|Accuracy [95% CI]}}; M2's five facts, read by the rule table on the graph without M1's repair, give
  {{test2_systems|System=Graph + rule reader, M2 top 5|Accuracy [95% CI]}}, against {{test2_systems|System=Ours v1 (M1 + M2)|Accuracy [95% CI]}} for v1 (language model, repaired graph).
- **M2's value, measured cleanly.** With the same reader and five facts each, M2's facts give {{test2_systems|System=Graph + rule reader, M2 top 5|Accuracy [95% CI]}},
  the untrained retriever's {{test2_systems|System=Graph + rule reader, untrained retriever top 5|Accuracy [95% CI]}} and text retrieval's {{test2_systems|System=Text RAG + rule reader, top 5|Accuracy [95% CI]}}; the confidence intervals do not
  overlap. The language model's errors had hidden most of this.
- **Given every fact of the dish, the graph and the text are equal**: {{test2_systems|System=Graph + rule reader, every fact of the dish|Accuracy [95% CI]}} and {{test2_systems|System=Text RAG + rule reader, every passage of the dish|Accuracy [95% CI]}}, right on
  exactly the same questions. Our text passages were generated from the same tables as the graph, in fixed sentences,
  so this is a best case for text: the graph's advantage is that its structure lets a trained
  retriever find the right facts within a small budget, not that it holds more information.
- **v2** reads M2's five facts plus every level and ingredient fact of the dish, and answers {{test2_systems|System=Ours v2 (M2 top 5 + complete facts)|Seed=0|Accuracy [95% CI]}}
  (v1 on the same questions: {{test2_systems|System=Ours v1 (M1 + M2)|Accuracy [95% CI]}}). Every question v2 gets wrong has the reference "I don't know":
  the published ingredient list of those dishes names an unspecified part ("basic stuffing"), the
  graph stores the parts it does name, so v2 answers "does not contain".

On test set 1, which shaped v2, it reaches
{{v2_test1|System=Ours v2 (M2 top 5 + complete facts)|Seed=0|Accuracy [95% CI]}}; that number is
post-hoc and optimistic. Two consequences matter as much as the gain: once every fact of the dish is
read, M2's ranking no longer changes the verdict (its three seeds score the same), and v2 does not use
M1's repair. M1 and M2 remain evaluated on their own tasks (RQ1, RQ2). The validation accuracy is close
to its ceiling because its references come from the same book and calculator levels the graph holds:
validation chose between settings, test set 2 measures the result.

## 8 Worked examples and error analysis

From the final run `results/runs/ours_seed0.jsonl` (M2 stage 1 + 2, M1-repaired graph). Two right answers and one wrong one, each with the question, the five facts the language model was given, their sources and the answer. All three questions are about test dishes, whose levels come from the LU lab measurements. The wrong answer's cause is the one `foodkg.eval.errors` gives (the error breakdown table).

### Example 1: two constraints, both answered from the graph

**Question (q155, two-constraint, English):** Is fatayer sabanekh OK for someone with high blood pressure who also has a gluten allergy?

**Reference:** avoid | contains · **Our answer:** avoid | contains (right)

**The five facts it was given** (cited by the answer: 2):

1. Fatayer sabanekh has salt: high. Salt: high should be avoided with high blood pressure. — *LU lab values + health rules (rules.csv)*
2. Fatayer sabanekh contains Wheat flour, white, all-purpose, enriched, calcium-fortified. Wheat flour, white, all-purpose, enriched, calcium-fortified is in the gluten group. — *LLM extraction from the LU ingredient list + allergen map*
3. Fatayer sabanekh has salt: high. Salt: high should be avoided with kidney disease. — *LU lab values + health rules (rules.csv)*
4. Fatayer sabanekh has sugars: low. — *LU lab values*
5. Fatayer sabanekh has salt: high. Salt: high is a limit for heart disease. — *LU lab values + health rules (rules.csv)*

**Reason it gave:** Fatayer sabanekh contains wheat flour, which is a gluten source and should be avoided by those with gluten allergies.

Both parts of the answer are a path in the graph: fact 1 (the salt level and the rule) gives *avoid*, and fact 2 (the extracted ingredient and the allergen map) gives *contains*. The answer cites only fact 2, so its reason explains only the gluten part.

### Example 2: an Arabic question about a level

**Question (q002, level, Arabic):** هل الحمص بطحينة قليل الدهون؟
*(Is hummus bi tahini low in fat?)*

**Reference:** medium · **Our answer:** medium (right)

**The five facts it was given** (cited by the answer: 1, 2):

1. Hummus bi tahini has fat: medium. — *LU lab values*
2. Hummus bi tahini has saturated fat: medium. — *LU lab values*
3. Hummus bi tahini has sugars: low. — *LU lab values*
4. Hummus bi tahini has salt: medium. — *LU lab values*
5. Hummus bi tahini has saturated fat: medium. Saturated fat: medium is a limit for heart disease. — *LU lab values + health rules (rules.csv)*

**Reason it gave:** لديه دهون متوسطة.
*(Translation: “It has medium fat.”)*

The Arabic question is linked to the dish and the lab-measured level is the first fact. Level questions are where the graph helps most, because the level is one edge away from the dish.

### Example 3: the right fact was given and the model misread it

**Question (q051, suitability, English):** Is kafta bi batata okay for someone with heart disease?

**Reference:** limit · **Our answer:** fine (wrong)

**The five facts it was given** (cited by the answer: 1):

1. Kafta bi batata has saturated fat: medium. Saturated fat: medium is a limit for heart disease. — *LU lab values + health rules (rules.csv)*
2. Kafta bi batata has sugars: low. — *LU lab values*
3. Kafta bi batata has saturated fat: medium. — *LU lab values*
4. Kafta bi batata has salt: medium. — *LU lab values*
5. Kafta bi batata has salt: medium. Salt: medium is a limit for high blood pressure. — *LU lab values + health rules (rules.csv)*

**Reason it gave:** Kafta bi batata has a medium level of saturated fat, which is within the limit for heart disease.

**Cause: LLM reasoning.** The dish was linked, the graph has the fact, and the fact that decides the reference is fact 1, yet the model read *is a limit for heart disease* as *within the limit* and answered *fine*. The oracle, given exactly the gold facts, answers the same (*fine*: “Kafta bi batata has a medium level of saturated fat which is within the limit for heart disease.”), so a better retriever would not fix this answer; deciding the verdict from the cited facts with the rule table (`foodkg.verdict`) could.

Every wrong answer of our system gets one cause, the first that applies: the dish was linked
wrongly, the graph lacks the fact or has a wrong one, the retriever did not bring the fact, or the
language model had the facts and still answered wrongly.

**Table 8.1.** The cause of every wrong answer of our final system.

{{table:error_breakdown}}

The largest cause is the language model itself: in {{error_breakdown|Cause=LLM reasoning|Wrong answers}} wrong answers ({{error_breakdown|Cause=LLM reasoning|Share}} of them) every fact that decides the reference was among the five it was given. The oracle, given exactly those facts, gets only {{error_breakdown|Cause=LLM reasoning|Oracle gets it right}} of these right, so a better retriever would not fix them; example 3 shows a frequent pattern, reading *is a limit for* as *within the limit*. The next causes are facts missing from the graph ({{error_breakdown|Cause=missing fact|Wrong answers}}) and linking ({{error_breakdown|Cause=linking|Wrong answers}}, all of them Arabic questions). Work should therefore go first into how the answer step applies the rules, then into the graph's missing facts and Arabic dish names. Section 7.4 does the first: v2 takes the verdict from the facts with the rule table.

## 9 Limitations and responsible use

**This is a research prototype, not medical advice.** The demo says so next to every answer. A level
per 100 g says nothing about the portion eaten, and the rules are our reading of general guidelines
into "limit" and "avoid", not a dietitian's judgement of a person. An allergen answer rests on a
published ingredient list: the dish on a given table may differ, and nobody with an allergy should
rely on the system.

**The test set is small and uneven.** There are 30 measured dishes, and for fat and salt nearly all
are *medium*; all are *low* in sugars. Always answering with the most frequent level reaches an
accuracy of {{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Fat acc.}} on fat and
{{rq1_levels|Test set=30 Arab test dishes|Model=Most frequent level|Salt acc.}} on salt. M1 reaches
{{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Fat acc.}} and
{{rq1_levels|Test set=30 Arab test dishes|Model=M1 (R-GCN)|Trained with FNDDS=yes|Salt acc.}}: it is
not a usable predictor of salt, and its gain in macro-F1 on fat rests on a few dishes.

**Training labels are calculated.** Three of the four nutrients of the Arab training dishes come
from our calculator, which applies current USDA values to the recipes of one book from 1970. The typed recipes were not all checked by a second person.

**Measured does not mean exact.** Each laboratory value is one mean over five kitchens' samples, and
the Lebanese University samples are restaurant food, not home cooking;
the ingredient lists are generic recipes for the dish, not those kitchens' own. "Fat" is total fatty
acids, slightly below total fat.

**The cutoffs are British**, made for packaged food, and apply per 100 g.

**Extraction errors stay in the graph.** We measured them (section 3.6) and did not repair them by
hand. M1 finds injected wrong ingredients with an AUC of
{{rq1_errors|Triples=Injected corruptions, all|Value}}, and
{{rq1_errors|Triples=Injected corruptions, similar ingredient|Value}} when the wrong ingredient is
similar to the right one, which is chance. On the real errors of the labeled sample it does better
(AUC {{rq1_errors|Triples=Real extraction errors*|Metric=AUC|Value}}) and catches
{{rq1_errors|Triples=Real extraction errors*|Metric=Wrong triples caught|Value}} wrong facts, but
only {{rq1_errors|Triples=Real extraction errors*|Metric=Caught triples fixed|Value}} of them get
the right replacement, and it also removes
{{rq1_errors|Triples=Real extraction errors*|Metric=Correct triples removed|Value}} correct facts.

**The language model is the weakest step.** Most wrong answers come from the language model
misreading facts it was given (section 8), and Arabic dish names are sometimes not linked to the
graph, so the system gains nothing over text retrieval on Arabic questions.

**How the evaluation was run.** The test questions were written by two members from the sources.
They were planned to be frozen before any model was trained, but were merged later than that; no
model was tuned on them. A third member answered 40 of the questions again from the sources alone,
without seeing the references, the graph or the test files; all
40 agree with the references (decision log D58), so no reference was changed. The link between
questions and the graph facts that answer them was checked by one person, the same who wrote part of
the questions. At the end, Amen, Moussa and Jad took over some tasks of other members; where that
removed an independent check, the decision log says so.

**v2 came after the first evaluation.** It was designed from v1's errors on test set 1, so its
number there is optimistic; its settings were chosen on training-dish questions and its result is
measured on test set 2, made and locked before it ran. Test set 2 is about the same 30 dishes, its
questions are worded from templates (simpler than test set 1's), and its references share the
verdict guide's rules with v2's answer step: it tests whether the right facts are found and read
correctly, not whether the rules are right. v2 cannot answer "I don't know" for a dish whose
ingredient list is incomplete, because the graph does not record that a list is incomplete. The text passages the rule reader compares with are generated from the same tables in fixed
sentences, so text equals the graph there only in this best case; real text would be harder to read. A first version of the text
reader was tried once on the test sets while the comparison was designed; the final one only adds the
guide's other six allergen groups and reads each number separately (decision log D67).

**Two test dishes slipped into the FNDDS training foods.** A late check found three FNDDS training
foods that are the test dishes warak enab ("Grape leaves stuffed with rice") and mujaddara ("Rice,
white, with lentils"); our filter missed them because the words come in another order (decision log
D48). Nothing was re-run. Without these two dishes, M1's macro-F1 on the test dishes moves by less
than three hundredths, up on two nutrients and down on one, so the leak did not raise the results.

**The comparison with text retrieval is not perfectly even.** The text passages hold the same recipes,
values, rules and cutoffs as the graph, but no sentence says which allergen group an ingredient is
in, and they give sodium while the cutoff is stated for salt. The language model must know both by
itself there, while the graph states them.

## References (Jad's sources: paste into the shared list)

- Hoteit M, Zoghbi E, Al Iskandarani M, et al. Nutritional value of the Middle Eastern diet: analysis of total sugar, salt, and iron in Lebanese traditional dishes. *F1000Research* 2020, 9:1254 (CC BY 4.0). doi:10.12688/f1000research.26278.1
- Hoteit M, Zoghbi E, Rady A, Shankiti I, Al-Jawaldeh A. Fatty acids quality in Middle Eastern traditional dishes, Arabic sweets and market foods frequently consumed in Lebanon. *Nutrients* 2021;13(7):2462 (CC BY). doi:10.3390/nu13072462
- Pellett PL, Shadarevian S. *Food Composition: Tables for Use in the Middle East*. 2nd ed. Beirut: American University of Beirut; 1970.
- U.S. Department of Agriculture, Agricultural Research Service. *Food and Nutrient Database for Dietary Studies (FNDDS) 2021–2023*. FoodData Central, October 2024 release. https://fdc.nal.usda.gov
- U.S. Department of Agriculture, Agricultural Research Service. *SR Legacy*, April 2018. FoodData Central. https://fdc.nal.usda.gov
- Department of Health (UK). *Guide to creating a front of pack (FoP) nutrition label for pre-packed products sold through retail outlets*. https://assets.publishing.service.gov.uk/media/5a80cd03ed915d74e33fc7c5/FoP_Nutrition_labelling_UK_guidance.pdf
- World Health Organization. *Guideline: Sugars intake for adults and children*. Geneva: WHO; 2015.
- World Health Organization. *Guideline: Sodium intake for adults and children*. Geneva: WHO; 2012.
- World Health Organization. *Saturated fatty acid and trans-fatty acid intake for adults and children: WHO guideline*. Geneva: WHO; 2023.
- World Health Organization. *Total fat intake for the prevention of unhealthy weight gain in adults and children: WHO guideline*. Geneva: WHO; 2023.
- American Diabetes Association Professional Practice Committee. *Standards of Care in Diabetes 2026*, section 5 (nutrition therapy). *Diabetes Care* 2026. https://pmc.ncbi.nlm.nih.gov/articles/PMC12690188
- Lichtenstein AH, Appel LJ, Vadiveloo M, et al. 2021 Dietary guidance to improve cardiovascular health: a scientific statement from the American Heart Association. *Circulation* 2021;144:e472–e487.
- Kidney Disease: Improving Global Outcomes (KDIGO) CKD Work Group. KDIGO 2024 clinical practice guideline for the evaluation and management of chronic kidney disease. *Kidney International* 2024;105(4S):S117–S314.
- Regulation (EU) No 1169/2011 of the European Parliament and of the Council of 25 October 2011 on the provision of food information to consumers, Annex II. *Official Journal of the European Union* L 304, 22.11.2011.
- Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2024.
- Wang L, Yang N, Huang X, Yang L, Majumder R, Wei F. Multilingual E5 text embeddings: a technical report. arXiv:2402.05672, 2024.
