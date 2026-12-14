# v2 and the v1 systems on test set 2

| System | Seed | Accuracy [95% CI] | Only v2 right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- |
| LLM only | 0 | 0.325 [0.256, 0.400] | 80 | 1 | < 0.001 |
| Text RAG | 0 | 0.356 [0.281, 0.431] | 75 | 1 | < 0.001 |
| Graph RAG, untrained retriever | 0 | 0.463 [0.394, 0.531] | 67 | 10 | < 0.001 |
| Ours v1 (M1 + M2) | 0 | 0.556 [0.475, 0.631] | 51 | 9 | < 0.001 |
| Ours v2 (rule verdict) | 0 | 0.819 [0.769, 0.875] | – | – | – |
| Ours v2 (rule verdict) | 1 | 0.819 [0.769, 0.875] | – | – | – |
| Ours v2 (rule verdict) | 2 | 0.819 [0.769, 0.875] | – | – | – |
| Ours v2, mean ± SD over seeds | 0, 1, 2 | 0.819 ± 0.000 | – | – | – |

- 160 questions; exact match; 95% CI: bootstrap of the questions.
- McNemar's exact test against ours v2, seed 0.
- v2 was designed after v1's error analysis on test set 1 and chosen on the validation set (D65). Test set 2 was made and locked before v2 ran (D64).
