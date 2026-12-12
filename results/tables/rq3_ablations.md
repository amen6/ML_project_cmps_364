# What each part adds: ablations and the oracle

| System | Seed | Accuracy [95% CI] | Accuracy, questions with gold paths (n = 167) | Answers parsed | Only ours right | Only this one right | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours (M1 + M2) | 0 | 0.535 [0.470, 0.610] | 0.545 [0.467, 0.617] | 1.000 | – | – | – |
| Ours, graph before repair | 0 | 0.545 [0.480, 0.620] | 0.539 [0.461, 0.611] | 1.000 | 4 | 6 | 0.754 |
| Ours, M2 stage 1 only | 0 | 0.545 [0.480, 0.620] | 0.533 [0.455, 0.605] | 1.000 | 5 | 7 | 0.774 |
| Ours, M1's predicted levels | 0 | 0.390 [0.325, 0.460] | 0.359 [0.293, 0.431] | 1.000 | 39 | 10 | < 0.001 |
| Oracle (gold paths given) | 0 | 0.520 [0.450, 0.590] | 0.533 [0.461, 0.611] | 1.000 | 12 | 9 | 0.664 |

- 95% CI: 1,000 bootstrap resamples of the questions.
- McNemar's exact test against ours with the same seed.
- The oracle gets the facts that decide the reference. A reference of "does not contain" or "I don't know" has no such fact, so the oracle gets an empty list there and its accuracy on all questions is not an upper bound; on the questions with gold paths it is.
