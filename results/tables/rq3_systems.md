# RQ3: the four systems on the test questions

| System | Seed | Accuracy [95% CI] | Answers parsed | Only ours right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| LLM only | 0 | 0.325 [0.265, 0.385] | 1.000 | 70 | 28 | < 0.001 |
| Text RAG | 0 | 0.410 [0.340, 0.480] | 1.000 | 65 | 40 | 0.019 |
| Graph RAG, untrained retriever | 0 | 0.420 [0.355, 0.490] | 1.000 | 50 | 27 | 0.012 |
| Ours (M1 + M2) | 0 | 0.535 [0.470, 0.610] | 1.000 | – | – | – |
| Ours (M1 + M2) | 1 | 0.560 [0.495, 0.630] | 1.000 | – | – | – |
| Ours (M1 + M2) | 2 | 0.535 [0.470, 0.610] | 1.000 | – | – | – |
| Ours, mean ± SD over seeds | 0, 1, 2 | 0.543 ± 0.014 | – | – | – | – |

- 200 questions. An answer that did not parse counts as wrong.
- 95% CI: 1,000 bootstrap resamples of the questions.
- McNemar's exact test against ours, seed 0; it uses only the questions one of the two systems got right and the other did not.
