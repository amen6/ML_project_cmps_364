# Rule-reader systems by question type on test set 2 (seed 0)

| System | level | allergen | suitability | two_constraint |
| --- | --- | --- | --- | --- |
| Text RAG + rule reader, top 5 | 0.750 | 0.500 | 0.525 | 0.425 |
| Graph + rule reader, untrained retriever top 5 | 0.500 | 0.550 | 0.525 | 0.325 |
| Graph + rule reader, M2 top 5 | 1.000 | 0.475 | 1.000 | 0.600 |
| Text RAG + rule reader, every passage of the dish | 1.000 | 0.550 | 1.000 | 0.725 |
| Graph + rule reader, every fact of the dish | 1.000 | 0.550 | 1.000 | 0.725 |
| Ours v2 (M2 top 5 + complete facts) | 1.000 | 0.550 | 1.000 | 0.725 |

- Accuracy per type, seed 0.
