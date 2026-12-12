# RQ1: wrong ingredient links found by M1

| Triples | Seed | Metric | Value | Size |
| --- | --- | --- | --- | --- |
| Injected corruptions, all | 0 | AUC | 0.616 | 81 wrong, 815 correct |
| Injected corruptions, random ingredient | 0 | AUC | 0.720 | – |
| Injected corruptions, similar ingredient | 0 | AUC | 0.503 | – |
| Real extraction errors (hand-labeled triples) | 0 | AUC | 0.752 | 37 wrong, 163 correct |
| Real extraction errors (hand-labeled triples) | 0 | Wrong triples caught | 22 of 37 | 37 wrong, 163 correct |
| Real extraction errors (hand-labeled triples) | 0 | Correct triples removed | 30 of 163 | 37 wrong, 163 correct |
| Real extraction errors (hand-labeled triples) | 0 | Caught triples fixed | 6 of 22 | 37 wrong, 163 correct |

- Every triple is scored by the fold model that did not train on it. AUC 0.5 = chance.
