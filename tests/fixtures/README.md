# tests/fixtures/: tiny files for tests

## `toy_graph/`

A two-dish graph (`tabbouleh`, `hummus`) in the exact `nodes.csv` / `edges.csv` format of
[docs/DATA_CONTRACTS.md §5](../../docs/DATA_CONTRACTS.md#5-the-knowledge-graph-datagraph).
Every edge passes `schema.validate_edge` (tested), and it has one edge of each kind:
`contains` (train and test dish), `may_contain` (M1-predicted), dish and ingredient
`has_level`, `in_group`, `limit_for`.

**The ingredient ids (`ing:9000xx`) and all values are invented, and the toy's train/test
roles do not follow `split.json`** (in the real split both dishes are test dishes). Never copy
them into real data. Use the toy graph to build and test code (path listing, the PyG conversion, the
walking skeleton) before graph v0 exists.

Members 1 and 3 may grow it to the 10-dish toy graph the plan mentions; keep it valid and
keep the values obviously fake.
