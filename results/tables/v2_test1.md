# v2 and the v1 systems on test set 1

| System | Seed | Accuracy [95% CI] | Only v2 right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- |
| Ours v2 (rule verdict) | 0 | 0.950 [0.915, 0.980] | – | – | – |
| Ours v2 (rule verdict) | 1 | 0.950 [0.915, 0.980] | – | – | – |
| Ours v2 (rule verdict) | 2 | 0.950 [0.915, 0.980] | – | – | – |
| Ours v2, mean ± SD over seeds | 0, 1, 2 | 0.950 ± 0.000 | – | – | – |

- 200 questions; exact match; 95% CI: bootstrap of the questions.
- McNemar's exact test against ours v2, seed 0.
- v2 was designed after v1's error analysis on test set 1 and chosen on the validation set (D65). On test set 1 this is a post-hoc number.
