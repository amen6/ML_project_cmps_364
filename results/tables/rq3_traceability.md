# Traceability: do the cited facts support the answer?

| System | Cited numbers exist | Verdict follows from the cited facts | Answers rated | Supported: yes | Supported: partly | Supported: no |
| --- | --- | --- | --- | --- | --- | --- |
| LLM only | – | – | 50 | 0.140 | 0.000 | 0.860 |
| Text RAG | 1.000 [1.000, 1.000] | – | 50 | 0.100 | 0.280 | 0.620 |
| Graph RAG, untrained retriever | 0.995 [0.985, 1.000] | 0.335 [0.270, 0.400] | 50 | 0.420 | 0.360 | 0.220 |
| Ours (M1 + M2) | 1.000 [1.000, 1.000] | 0.440 [0.370, 0.505] | 50 | 0.540 | 0.120 | 0.340 |

- Seed 0. 95% CI: 1,000 bootstrap resamples of the questions.
- Verdict follows: foodkg.verdict applied to the cited facts alone gives the stated verdict. It does not say the verdict is right.
- –: LLM only has no facts; text RAG cites free text, judged by people only.
- 20 answers were rated twice: agreement 0.850, Cohen's kappa 0.707.
