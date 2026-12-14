# Rule-reader systems by question type on test set 1 (seed 0)

| System | level | allergen | suitability | two_constraint |
| --- | --- | --- | --- | --- |
| Text RAG + rule reader, top 5 | 0.880 | 0.860 | 0.840 | 0.720 |
| Graph + rule reader, untrained retriever top 5 | 0.420 | 0.940 | 0.660 | 0.280 |
| Graph + rule reader, M2 top 5 | 0.940 | 0.780 | 0.980 | 0.600 |
| Text RAG + rule reader, every passage of the dish | 0.940 | 0.960 | 0.980 | 0.920 |
| Graph + rule reader, every fact of the dish | 0.940 | 0.960 | 0.980 | 0.920 |
| Ours v2 (M2 top 5 + complete facts) | 0.940 | 0.960 | 0.980 | 0.920 |

- Accuracy per type, seed 0.
