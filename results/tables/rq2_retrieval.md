# RQ2: Recall@5 of the retrievers

| Retriever | Seeds | Recall@5 | Recall@5, first seed [95% CI] |
| --- | --- | --- | --- |
| Keywords (BM25) | 0 | 0.581 | 0.581 [0.509, 0.659] |
| Untrained encoder | 0 | 0.479 | 0.479 [0.401, 0.551] |
| M2 stage 1 | 0, 1, 2 | 0.970 ± 0.000 | 0.970 [0.940, 0.988] |
| M2 stage 1 + 2 | 0, 1, 2 | 0.956 ± 0.014 | 0.964 [0.934, 0.988] |

- 167 of 200 questions have a gold path; the others are left out.
- A hit needs every gold path of the question in the top 5.
- Mean ± SD over the seeds; the CI is for the first seed. 95% CI: 1,000 bootstrap resamples of the questions.
