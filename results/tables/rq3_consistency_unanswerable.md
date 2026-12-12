# Consistency and unanswerable questions

| System | Same verdict on 3 rewordings (n = 30) | "I don't know" when unanswerable (n = 20) |
| --- | --- | --- |
| LLM only | 0.500 [0.333, 0.667] | 0.150 [0.000, 0.300] |
| Text RAG | 0.567 [0.400, 0.733] | 0.600 [0.400, 0.800] |
| Graph RAG, untrained retriever | 0.567 [0.367, 0.733] | 0.750 [0.550, 0.900] |
| Ours (M1 + M2) | 0.800 [0.667, 0.933] | 0.750 [0.550, 0.900] |

- Seed 0. 95% CI: 1,000 bootstrap resamples of the questions.
- Consistent does not mean right: the three verdicts only have to be the same.
