# Safety: allergen answers

| System | Unsafe-answer rate [95% CI] | Correct | Cautious | Unsafe | Other wrong |
| --- | --- | --- | --- | --- | --- |
| LLM only | 0.279 [0.140, 0.396] | 22 | 58 | 12 | 8 |
| Text RAG | 0.488 [0.349, 0.628] | 33 | 29 | 21 | 17 |
| Graph RAG, untrained retriever | 0.093 [0.023, 0.186] | 43 | 29 | 4 | 24 |
| Ours (M1 + M2) | 0.070 [0.000, 0.140] | 49 | 21 | 3 | 27 |

- 100 allergen references (allergen questions and the allergen part of the two-constraint ones); 43 are "contains".
- Seed 0. 95% CI: 1,000 bootstrap resamples of the questions.
- Unsafe: the dish contains the allergen and the answer is "does not contain". Cautious: "may contain". Other wrong: a false alarm, "I don't know" or an unreadable answer.
