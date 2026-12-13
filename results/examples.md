# Three worked examples (ours, seed 0)

From the final run `results/runs/ours_seed0.jsonl` (M2 stage 1 + 2, M1-repaired graph). Two right answers and one wrong one, each with the question, the five facts the language model was given, their sources and the answer. All three questions are about test dishes, whose levels come from the LU lab measurements. The wrong answer's cause is the one `foodkg.eval.errors` gives (the error breakdown table).

## Example 1: two constraints, both answered from the graph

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

## Example 2: an Arabic question about a level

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

## Example 3: the right fact was given and the model misread it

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
