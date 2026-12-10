# RQ1: predicting the hidden ingredients of Arab dishes

| Model | Trained with FNDDS | Seeds | MRR | Hits@10 |
| --- | --- | --- | --- | --- |
| M1 (R-GCN) | yes | 0, 1, 2 | 0.133 ± 0.005 | 0.143 ± 0.004 |
| DistMult alone | yes | 0, 1, 2 | 0.027 ± 0.002 | 0.092 ± 0.012 |

- 163 hidden Arab contains edges, each ranked among 1160 ingredients (filtered).
- Mean ± SD over the seeds listed.
