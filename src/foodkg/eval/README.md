# foodkg.eval: every number in the report (Member 4)

| Module | Does |
|---|---|
| [`sheet_to_jsonl.py`](sheet_to_jsonl.py) | **written.** Converts the CSV exports of the sheet (one per tab: `questions.csv`, `consistency.csv`, `unanswerable.csv`, `allergen_table.csv`) to `questions.jsonl` / `consistency.jsonl` / `unanswerable.jsonl` / `allergen_table.csv` (or `--dev`: `data/dev/questions.jsonl`), checking every field and **computing** the references (level and suitability from the sources with `foodkg.levels` / `foodkg.verdict`; allergen parts from the allergen table); lists every problem at once and prints the verdict balance per type. Run: `python -m foodkg.eval.sheet_to_jsonl --sheet-dir <folder>` (`--out-dir` for a dry run) |
| [`score.py`](score.py) | accuracy (`verdict.verdicts_match`; both parts for two-constraint) by type and language, parse rate, consistency (same verdict on all 3 rewordings), "I don't know" on the unanswerable questions, unsafe-answer rate and allergen split (correct / cautious / unsafe / other wrong). An answer that did not parse counts as wrong |
| [`traceability.py`](traceability.py) | the automatic check on all answers: every cited number was a fact given to the LLM, and `foodkg.verdict` applied to the cited facts alone gives the stated verdict (text RAG: only the first part; LLM only: not applicable). `--export sheet.csv`: 50 shuffled, blinded answers per system for the ratings sheet (Member 4 also rates Member 1's 50, D47; nobody rates an answer twice), the key to `ratings_key`; summary of the ratings and agreement on the 20 double-rated answers |
| [`bootstrap.py`](bootstrap.py) | 95% CIs with 1,000 resamples of the questions |
| [`stats.py`](stats.py) | McNemar's exact test for ours (seed 0) vs each system (needs the `eval` extra) |
| [`errors.py`](errors.py) | one cause per wrong answer of ours: linking, missing graph fact, retrieval miss, LLM reasoning; how many of them the oracle gets right. Needs `gold_edge_ids` |
| [`tables.py`](tables.py) | the RQ1 tables (levels next to most-frequent, links next to DistMult, error detection with `pending` rows until `triples_labeled` lands); `write()` saves a table to `tables_dir` (Markdown + CSV), byte-identical for the same input |
| [`run_tables.py`](run_tables.py) | every other table: retrieval, systems with CIs and McNemar, splits, ablations + oracle, safety, consistency + unanswerable, traceability, error breakdown, extraction quality, graph statistics. Marks a stand-in for M2 with † and a footnote (`m2_stand_in` in `configs/eval.yaml`) |
| [`gold.py`](gold.py) | `--propose out.csv`: the gold paths of every test question for the sheet "P12 gold"; `--apply checked.csv`: writes `gold_edge_ids` and `missing` into the test questions once every row is checked (by Member 4 on Member 1's behalf, D44) |

Script: `scripts/12_make_tables.py` reads only result files and never calls a model, so it
runs in seconds on a laptop and must reproduce every table from a clean session at gate 3.

Settings: [`configs/eval.yaml`](../../../configs/eval.yaml). Statistics in plain language:
[docs/PROJECT.md](../../../docs/PROJECT.md#evaluation-rq3-member-4).
