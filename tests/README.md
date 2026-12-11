# tests/: pytest

```bash
pytest -q            # everything (a few seconds, no GPU, no Drive, no torch)
pytest -q -k verdict # only tests whose name contains "verdict"
```

CI runs these on Python 3.10 and 3.12 on every pull request. A red X means don't merge.

| File | Tests |
|---|---|
| `test_shared.py` | `schema` (ids, edge ids frozen, GNN-graph rule, `validate_edge` on the toy graph), `levels` (cutoffs, missing values), `verdict` (worst rule wins, missing levels, allergen, two-constraint, normalisation) |
| `test_config.py` | `config.path` fills placeholders and honours `FOODKG_DATA_ROOT`; every config loads; every path name is documented in `docs/DATA_CONTRACTS.md` |
| `test_llm.py` | `llm` cache key is stable, a cache file holds no prompt, a cache hit never loads the model, batching and order, `generate_json` finds JSON in text and retries once (fake LLM) |
| `test_sheet_to_jsonl.py` | the question sheet → JSONL converter: computed references, every problem listed at once (invented questions) |
| `test_systems.py` | the systems on the toy graph with a fake LLM: facts given, no annotation leaks into a prompt, predicted levels replace every measured one, gold paths → oracle |
| `test_eval.py`, `test_tables.py` | scores, CIs, McNemar, traceability (citing the gold paths gives the graph's verdict), error causes, every table (invented answers) |
| `test_passages.py` | the text RAG passages on invented recipes: one per dish and kind, sub-recipes expanded, a test dish's book recipe never used, same levels as the graph |
| `test_quality.py` | the triples sheets, the blind second sheet, the import of the labels, agreement, M1's replacements |
| `test_demo.py` | the demo on the toy graph with a fake LLM: cited facts, sources, "predicted" badge, dropdowns; its examples are about training dishes |
| `test_report_fill.py` | the marks of the report drafts are filled from tables, pending stays visible, no score is typed by hand |
| `test_gen_questions.py` | M2 training questions: 50 templates (12/12/13/13), paraphrase parsing, slots filled in the question's language, verdicts and gold paths from the graph, split by dish, **no test dish** (fixture: 1 test and 2 training dishes, fake LLM) |
| `test_m2_train.py` | M2 stage 1: Recall@5 (all gold paths in the top 5, no-gold questions counted), `evaluate` by question type, training examples (prefixes, hard negatives, padding, stale graph), `M2Stage1Ranker` (fake encoder); stage 2: path nodes, M1 means, the numpy MLP, `M2Stage2Ranker`, and (with torch only) training puts the gold path first; script 10: `retrieval_run` rows, final checkpoints in `m2.yaml`, test questions refused without them; S16: misses, gold rank, miss reasons, picking 20 misses |
| `fixtures/toy_graph/` | a tiny graph with **invented** ids and values ([README](fixtures/README.md)) |

## Adding tests

- Test anything another member depends on: formats, ids, verdicts, the split, "no test dish
  in training data".
- Tests must run without a GPU, Drive or internet. Tests that need torch or PyG start with
  `torch = pytest.importorskip("torch")` so CI skips them instead of failing.
- Use the toy graph or a tiny fixture you add in `fixtures/`, never real data from Drive.
- Name files `test_<module>.py`; a fake LLM (a function returning a fixed JSON string) is
  enough to test the answer step.
