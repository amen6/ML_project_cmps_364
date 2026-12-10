# RQ1: wrong ingredient links found by M1

| Triples | Seed | Metric | Value | Size |
| --- | --- | --- | --- | --- |
| Injected corruptions, all | 0 | AUC | 0.616 | 81 wrong, 815 correct |
| Injected corruptions, random ingredient | 0 | AUC | 0.720 | – |
| Injected corruptions, similar ingredient | 0 | AUC | 0.503 | – |
| Real extraction errors (hand-labeled triples) | – | AUC | pending | pending |
| Real extraction errors (hand-labeled triples) | – | Wrong triples caught | pending | pending |
| Real extraction errors (hand-labeled triples) | – | Correct triples removed | pending | pending |
| Real extraction errors (hand-labeled triples) | – | Caught triples fixed | pending | pending |

- Every triple is scored by the fold model that did not train on it. AUC 0.5 = chance.
- Pending: triples_labeled.csv is not there yet (Member 1, #19).
