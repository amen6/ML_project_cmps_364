# The systems on test set 2, by the reader of the facts

| Answer step | System | Seed | Accuracy [95% CI] | Only the reference right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| language model (Qwen) | LLM only | 0 | 0.325 [0.256, 0.400] | 58 | 21 | < 0.001 |
| language model (Qwen) | Text RAG | 0 | 0.356 [0.281, 0.431] | 54 | 22 | < 0.001 |
| language model (Qwen) | Graph RAG, untrained retriever | 0 | 0.463 [0.394, 0.531] | 37 | 22 | 0.067 |
| language model (Qwen) | Ours v1 (M1 + M2) | 0 | 0.556 [0.475, 0.631] | – | – | – |
| rule table | Text RAG + rule reader, top 5 | 0 | 0.550 [0.481, 0.625] | 50 | 7 | < 0.001 |
| rule table | Graph + rule reader, untrained retriever top 5 | 0 | 0.475 [0.400, 0.562] | 55 | 0 | < 0.001 |
| rule table | Graph + rule reader, M2 top 5 | 0 | 0.769 [0.700, 0.831] | 23 | 15 | 0.256 |
| rule table | Text RAG + rule reader, every passage of the dish | 0 | 0.819 [0.769, 0.875] | 0 | 0 | 1.000 |
| rule table | Graph + rule reader, every fact of the dish | 0 | 0.819 [0.769, 0.875] | 0 | 0 | 1.000 |
| rule table | Ours v2 (M2 top 5 + complete facts) | 0 | 0.819 [0.769, 0.875] | – | – | – |
| rule table | Ours v2 (M2 top 5 + complete facts) | 1 | 0.819 [0.769, 0.875] | – | – | – |
| rule table | Ours v2 (M2 top 5 + complete facts) | 2 | 0.819 [0.769, 0.875] | – | – | – |
| rule table | Ours v2, mean ± SD over seeds | 0, 1, 2 | 0.819 ± 0.000 | – | – | – |

- 160 questions; exact match; 95% CI: bootstrap of the questions.
- McNemar's exact test within a block only: against ours v1 (language-model block) and against ours v2, seed 0 (rule-table block).
- Rule table: the verdict the facts give under the phase-1 rules (D65, D67). Text passages are generated from the same tables in fixed sentences: a best case for text.
- Test set 2 was made and locked before v2 and the rule-reader systems ran (D64).
