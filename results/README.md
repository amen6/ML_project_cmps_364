# results/: every number in the report comes from a file here

Small text files, committed, so any result can be traced back and regenerated.

| Path | What | Written by | Owner |
|---|---|---|---|
| `runs/{system}_seed{k}.jsonl` | one answer per test question per system/seed (verdict, reason, cited facts, the facts given, raw LLM output) | `11_run_systems.py` | 4 |
| `runs/retrieval_{variant}_seed{k}.jsonl` | ranked paths per test question for each ranker | `10_eval_retrieval.py` | 3 |
| `m1/m1_levels.json`, `m1_links.json`, `m1_errors.json` | M1 and baseline metrics per seed and setting | `06_train_m1.py`, `07_detect_repair.py` | 2 |
| `tables/` | one `.md` + `.csv` per report table | `12_make_tables.py` | 4 |
| `ratings/traceability_ratings.csv` | blinded human traceability ratings | ratings sheet export | 4 |
| `examples.md` | three worked examples, one a failure with its cause | by hand | 1 |

Formats: [docs/DATA_CONTRACTS.md §8](../docs/DATA_CONTRACTS.md#8-results-reporesults).

## Rules

- **Frozen at tag `gate3-results` (Tue Dec 8).** After that, a bug fix means rerunning
  everything it touches; open an issue first.
- Tables are **generated**, never edited by hand: fix the script, rerun it.
- Report negative results as they are; the measured comparison is the result.
- Run files are small (200 lines). Checkpoints and embeddings are not results: they go to Drive.
