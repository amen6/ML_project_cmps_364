# foodkg.graph: the knowledge graph, three ways

One graph, stored as two CSV files (`nodes`, `edges`), read three ways by three owners:

| Planned module | Does | Owner |
|---|---|---|
| `build.py` (written by Jouni for Jad, help PR; tests `tests/test_build.py`) | `build(Inputs)` → nodes, edges, graph_stats, skipped: builds what its inputs allow (partial graph, J15) and says what it skipped; combine the manual CSVs, extraction, USDA, calculator values and FNDDS into `nodes.csv` and `edges.csv` (script 04); dish levels by `label_source`, never from a `calculator_only` row. Every row passes `schema.validate_edge` | 1 |
| `io.py` | **written and tested** (`tests/test_io.py`): `load_graph(version="v0" / "repaired" / "toy", drop_removed=True)` → a `Graph` (nodes frame indexed by `node_id`, edges frame with float `confidence`; `out()`, `into()`, `name()`, `to_networkx()`); the one loader everyone uses | 1 |
| `passages.py` | **written and tested** (`tests/test_passages.py`): `build(...)` → the text RAG passages (219: a recipe and a table row per Arab dish, 13 rules, 4 cutoffs) from the same sources as the graph; `problems`, and `level_mismatches` (the label values must give the levels in graph v0). Never reads `data/test/`. Script 04 `--passages-only` | 1 |
| `to_pyg.py` (done) | `build(graph, features, split, fndds_dishes, cfg, hide_edges=, hide_label_dishes=, drop_fndds=)` → `M1Data`; `arab_test_labels(graph, split, m1)` for metrics only. Tests: `tests/test_to_pyg.py`. Builds the PyTorch Geometric graph for M1: only edges where `schema.in_gnn_graph()` is true, plus reverse edges (6 relation types); dish levels become **labels with masks**, never edges | 2 |
| `paths.py` (done) | `candidate_paths(graph, entities, max_hops=3, cap=300)`: every schema path of up to 3 hops from the linked dish (7 shapes, removed edges skipped, predicted ones marked), each as a sentence that keeps its edge ids (the *path* object in DATA_CONTRACTS §9); `gold_paths(graph, q)`: the paths that decide a question's reference (used for M2 training questions and the test questions' `gold_edge_ids`); `reference(graph, q)` gives the verdict with them. Tests: `tests/test_paths.py` | 3 |

No graph database: CSV + networkx for paths + PyG for training.

## The schema (details in [docs/DATA_CONTRACTS.md §5](../../../docs/DATA_CONTRACTS.md#5-the-knowledge-graph-datagraph))

```
dish --contains--> ingredient --in_group--> allergen
dish --has_level--> level <--has_level-- ingredient
level --limit_for / avoid_for--> condition
dish --may_contain--> ingredient          (M1 prediction, shown as predicted)
```

Path examples `paths.py` must produce:
- dish contains ingredient in_group allergen → *"Hummus contains tahini. Tahini is in the sesame group."*
- dish has_level level limit_for condition → *"Kibbeh has saturated fat: high. Saturated fat: high is a limit for heart disease."*

## Watch out

- **Never** put dish `has_level` edges into the PyG graph (`schema.in_gnn_graph` says no).
- Link prediction removes held-out `contains` edges **and** their reverses.
- Repair never deletes rows: it sets `status=removed`. Systems drop removed rows when answering.
- Build everything first on the toy graph in `tests/fixtures/toy_graph/`.
