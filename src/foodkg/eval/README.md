# foodkg.eval: every number in the report (Member 4)

| Module | Does |
|---|---|
| [`sheet_to_jsonl.py`](sheet_to_jsonl.py) | **written.** Converts the CSV exports of the sheet (one per tab: `questions.csv`, `consistency.csv`, `unanswerable.csv`, `allergen_table.csv`) to `questions.jsonl` / `consistency.jsonl` / `unanswerable.jsonl` / `allergen_table.csv` (or `--dev`: `data/dev/questions.jsonl`), checking every field and **computing** the references (level and suitability from the sources with `foodkg.levels` / `foodkg.verdict`; allergen parts from the allergen table); lists every problem at once and prints the verdict balance per type. Run: `python -m foodkg.eval.sheet_to_jsonl --sheet-dir <folder>` (`--out-dir` for a dry run) |
| `score.py` *(to write)* | accuracy (`verdict.verdicts_match`; both parts for two-constraint), consistency (same verdict on all 3 rewordings), unsafe-answer rate and allergen split (correct / cautious / unsafe / other wrong), splits by English, Arabic, two-constraint |
| `traceability.py` *(to write)* | the automatic check on all answers: every cited fact was given to the LLM, and `foodkg.verdict` derives the stated verdict from the cited facts; export 50 shuffled, blinded answers per system to the ratings sheet; agreement on the 20 double-rated answers |
| `bootstrap.py` *(to write)* | 95% CIs with 1,000 resamples of the questions |
| `stats.py` *(to write)* | McNemar's test for ours (seed 0) vs each system |
| `errors.py` *(to write)* | error breakdown of every wrong answer of ours: linking, missing/wrong graph fact, retrieval miss, LLM reasoning, reference error (mostly automatic from run logs and the oracle run) |
| `tables.py` *(to write)* | write every report table to `tables_dir` (Markdown + CSV) |

Script: `scripts/12_make_tables.py` reads only result files and never calls a model, so it
runs in seconds on a laptop and must reproduce every table from a clean session at gate 3.

Settings: [`configs/eval.yaml`](../../../configs/eval.yaml). Statistics in plain language:
[docs/PROJECT.md](../../../docs/PROJECT.md#evaluation-rq3-member-4).
