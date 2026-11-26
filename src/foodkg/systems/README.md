# foodkg.systems: the four systems, the ablations and the oracle (Member 4)

Every system calls **the same LLM with the same prompt and the same JSON output**
(`foodkg.qa.prompt`, `foodkg.qa.answer`). They differ only in the facts they are given, so
any difference in the scores comes from retrieval and the graph.

| System name (in run files) | Facts given | Graph |
|---|---|---|
| `llm_only` | none | none |
| `text_rag` | top 5 passages, untrained encoder | none |
| `graph_rag_untrained` | top 5 paths, untrained encoder | repaired |
| `ours` | top 5 paths, M2 (stage 1 + 2) | repaired |
| `ours_before_repair` (ablation) | top 5 paths, M2 | graph v0 (`edges`) |
| `ours_m2_stage1_only` (ablation) | top 5 paths, M2 stage 1 | repaired |
| `ours_predicted_levels` (ablation) | top 5 paths, M2; test dishes' table levels hidden, M1's predicted levels used | repaired |
| `oracle_gold_paths` | the gold paths | repaired |

| Planned module | Does |
|---|---|
| `llm_only.py` | the question alone (working on the 20 dev questions in phase 1) |
| `text_rag.py` | `text_rag.index.search` → prompt |
| `graph_rag.py` | `qa.retrieve` with a ranker, a graph version and a levels source as parameters; covers untrained, ours, the ablations and the oracle |

Script: `scripts/11_run_systems.py --system ... --graph ... --levels ... --seed ...` writes
`run_file` (format in DATA_CONTRACTS §8). Ours runs with seeds 0, 1, 2; all at temperature 0.

Gate 2 decision: if more than 5% of answers fail to parse, or answers are weak, **all four
systems** switch together to a paid API with a spending cap.
