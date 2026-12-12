# RQ2: Recall@5 by question type and language

| Retriever | Seeds | Level | Allergen | Suitability | Two-constraint | English | Arabic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Keywords (BM25) | 0 | 0.420 | 0.941 | 0.640 | 0.560 | 0.537 | 0.705 |
| Untrained encoder | 0 | 0.220 | 0.941 | 0.640 | 0.420 | 0.431 | 0.614 |
| M2 stage 1 | 0, 1, 2 | 0.940 ± 0.000 | 1.000 ± 0.000 | 0.960 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.886 ± 0.000 |
| M2 stage 1 + 2 | 0, 1, 2 | 0.940 ± 0.000 | 1.000 ± 0.000 | 0.953 ± 0.012 | 0.960 ± 0.035 | 0.981 ± 0.019 | 0.886 ± 0.000 |

- Questions with a gold path: Level 50, Allergen 17, Suitability 50, Two-constraint 50, English 123, Arabic 44.
- A hit needs every gold path of the question in the top 5. Mean ± SD over the seeds.
