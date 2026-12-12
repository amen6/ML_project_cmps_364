# Why ours is wrong: one cause per wrong answer

| Cause | Wrong answers | Share | Level | Allergen | Suitability | Two-constraint | Oracle gets it right |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reference error | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| linking | 4 | 0.043 | 3 | 0 | 1 | 0 | 3 |
| missing fact | 11 | 0.118 | 0 | 6 | 0 | 5 | 1 |
| retrieval miss | 0 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| LLM reasoning | 78 | 0.839 | 2 | 13 | 26 | 37 | 5 |

- 93 wrong answers of 200 (ours, seed 0). The first cause that applies counts, in the order of the rows.
- Reference errors are found by people and fixed before scoring (data/test/README.md), so none is counted here automatically.
