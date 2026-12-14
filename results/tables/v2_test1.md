# The systems on test set 1, by the reader of the facts

| Answer step | System | Seed | Accuracy [95% CI] | Only the reference right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| language model (Qwen) | LLM only | 0 | 0.325 [0.265, 0.385] | 70 | 28 | < 0.001 |
| language model (Qwen) | Text RAG | 0 | 0.410 [0.340, 0.480] | 65 | 40 | 0.019 |
| language model (Qwen) | Graph RAG, untrained retriever | 0 | 0.420 [0.355, 0.490] | 50 | 27 | 0.012 |
| language model (Qwen) | Ours v1 (M1 + M2) | 0 | 0.535 [0.470, 0.610] | – | – | – |
| rule table | Text RAG + rule reader, top 5 | 0 | 0.825 [0.775, 0.875] | 27 | 2 | < 0.001 |
| rule table | Graph + rule reader, untrained retriever top 5 | 0 | 0.575 [0.510, 0.640] | 75 | 0 | < 0.001 |
| rule table | Graph + rule reader, M2 top 5 | 0 | 0.825 [0.775, 0.870] | 28 | 3 | < 0.001 |
| rule table | Text RAG + rule reader, every passage of the dish | 0 | 0.950 [0.915, 0.980] | 0 | 0 | 1.000 |
| rule table | Graph + rule reader, every fact of the dish | 0 | 0.950 [0.915, 0.980] | 0 | 0 | 1.000 |
| rule table | Ours v2 (M2 top 5 + complete facts) | 0 | 0.950 [0.915, 0.980] | – | – | – |
| rule table | Ours v2 (M2 top 5 + complete facts) | 1 | 0.950 [0.915, 0.980] | – | – | – |
| rule table | Ours v2 (M2 top 5 + complete facts) | 2 | 0.950 [0.915, 0.980] | – | – | – |
| rule table | Ours v2, mean ± SD over seeds | 0, 1, 2 | 0.950 ± 0.000 | – | – | – |

- 200 questions; exact match; 95% CI: bootstrap of the questions.
- McNemar's exact test within a block only: against ours v1 (language-model block) and against ours v2, seed 0 (rule-table block).
- Rule table: the verdict the facts give under the phase-1 rules (D65, D67). Text passages are generated from the same tables in fixed sentences: a best case for text.
- Test set 1 shaped v2: these numbers are post-hoc.
