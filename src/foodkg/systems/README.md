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

| Module | Does |
|---|---|
| [`runs.py`](runs.py) | loads the test sets, asks the LLM (`qa.answer.answer_many`) and writes the run-file lines; every system goes through it |
| [`llm_only.py`](llm_only.py) | the question alone |
| [`text_rag.py`](text_rag.py) | `text_rag.index.search` → 5 passages as facts |
| [`graph_rag.py`](graph_rag.py) | `qa.retrieve` with a ranker, a graph version and a levels source as parameters (`SPECS` is the table above in code); `with_predicted_levels` swaps the test dishes' measured levels for M1's predictions; `run_oracle` passes the checked gold paths |

Script: `scripts/11_run_systems.py --system ... --graph ... --levels ... --seed ...` writes
`run_file` (format in DATA_CONTRACTS §8). Ours runs with seeds 0, 1, 2; all at temperature 0.

Gate 2 decision: if more than 5% of answers fail to parse, or answers are weak, **all four
systems** switch together to a paid API with a spending cap.

**The oracle and empty gold paths.** A reference "does not contain" or "I don't know" has no
fact that decides it, so the oracle gets an empty list there. The ablation table therefore also
gives every system's accuracy on the questions that have gold paths.

`--graph`, `--levels` and `--ranker` change a system on the dev questions only. The systems that
use M2 run on a test set only when `configs/m2.yaml` has the final checkpoints.

**If M2 is late** (playbook, "If late"): `m2_stand_in` in `configs/eval.yaml` (`untrained` or
`stage1`) replaces stage 2 in `ours`, `ours_before_repair` and `ours_predicted_levels` together.
`ours_m2_stage1_only` has no stand-in and stays `pending`. Script 12 marks these systems with †
and a footnote in every table, and stops if the run files do not fit the setting. With
`untrained`, `ours` is the same system as `graph_rag_untrained`, so it says nothing about M2.
Write a row in `docs/DECISIONS.md` when it is used.
