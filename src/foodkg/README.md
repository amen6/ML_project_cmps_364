# src/foodkg/: the Python package

All logic lives here. Scripts in `scripts/` only parse arguments, call these functions and
write files; notebooks only run scripts. Install once with `pip install -e .` from the
repository root, then `import foodkg` works everywhere (on Colab see
[docs/COLAB.md](../../docs/COLAB.md) for the one-line `sys.path` fix).

## Shared modules (ready; everyone imports them)

| Module | What it gives you | Owner |
|---|---|---|
| [`config.py`](config.py) | `path("name", seed=0)` for every file, `load_config("m1")` for settings, `data_root()` | 4 |
| [`schema.py`](schema.py) | id helpers (`dish_id`, `ing_id`, `level_id`, `allergen_id`, `cond_id`), `RELATIONS`, `CONDITIONS`, `ALLERGENS`, `edge_id()`, `in_gnn_graph()`, `validate_edge()`, column lists | 1 |
| [`levels.py`](levels.py) | `NUTRIENTS`, `LEVELS`, `CUTOFFS`, `level_of()`, `sodium_to_salt()`, `sodium_mg_to_salt_g()`, `cutoff_sentences()` | 1 |
| [`verdict.py`](verdict.py) | the verdict vocabulary, `condition_verdict()`, `allergen_verdict()`, `two_constraint_verdict()`, `normalize()`, `verdicts_match()` | 4 |
| [`llm.py`](llm.py) | the one LLM wrapper: `generate()`, `generate_json(required_keys=...)` (one retry), `set_fake()` for tests, `unload()`; Qwen2.5-7B 4-bit, temperature 0, batched, disk cache without prompts | 4 |

```python
from foodkg import schema, levels, verdict
from foodkg.config import path, load_config

schema.dish_id("tabbouleh")                    # 'dish:arab:tabbouleh'
schema.edge_id("dish:arab:tabbouleh", "contains", "ing:123", "llm")
levels.level_of("sugars", 12.0)                 # 'medium'
verdict.condition_verdict({"sugars": "high"}, rules, "diabetes")   # 'avoid' / 'limit' / 'fine' / "I don't know"
```

**Never re-implement these.** If one is wrong or missing something, open a PR on it that
everyone can see (with a test), not a private copy in your folder.

## Subpackages

| Folder | Part | Owner |
|---|---|---|
| [`data/`](data/README.md) | USDA (SR Legacy, FNDDS) and Arab-table loaders; the recipe calculator (`calc.py`, written) | 1 (`fndds.py`: 2) |
| [`extraction/`](extraction/README.md) | LLM ingredient extraction and USDA linking | 1 |
| [`graph/`](graph/README.md) | build the graph (1), PyG conversion (2), path listing (3) | 1, 2, 3 |
| [`m1/`](m1/README.md) | the GNN, its baselines, error detection, repair | 2 |
| [`m2/`](m2/README.md) | training questions, rankers, retriever training | 3 |
| [`qa/`](qa/README.md) | entity linking, retrieval, prompt, answer step | 3 |
| [`text_rag/`](text_rag/README.md) | passage index for the text RAG system | 4 |
| [`systems/`](systems/README.md) | the four systems, ablations, oracle | 4 |
| [`eval/`](eval/README.md) | scoring, statistics, traceability, tables | 4 |

Each folder's README lists the modules planned for it, their inputs and outputs, and what to
test. Module names there are a proposal: the owner may change them, but must update the README.

## Rules for code here

- Import heavy libraries (`torch`, `transformers`, `torch_geometric`) **inside** the
  modules that need them, never in `__init__.py`, so `import foodkg` stays light and CI
  (which has no torch) keeps working.
- Functions take paths or data as arguments; only scripts decide which files to use (through
  `config.path`). That keeps everything testable on the toy graph.
- Brief docstrings: what it does, inputs, outputs.
