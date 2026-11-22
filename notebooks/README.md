# notebooks/: thin Colab launchers

Notebooks here only **set up a session and run scripts**. No logic lives in a notebook: it
cannot be reviewed, tested or reused. If you write a useful function in a notebook, move it
to `src/foodkg/` in your next PR.

Suggested notebooks (one per owner, create them when you need them):

| Notebook | Runs | Owner |
|---|---|---|
| `m1_data_and_graph.ipynb` | 03, 04 | 1 |
| `m2_gnn.ipynb` | 01, 02, 05, 06, 07 | 2 |
| `m3_retriever.ipynb` | LLM check, 08, 09, 10 | 3 |
| `m4_systems_eval.ipynb` | 11, 12 | 4 |

Every notebook starts with the setup cells in [docs/COLAB.md](../docs/COLAB.md), then calls
scripts with `!python scripts/NN_name.py --seed 0`.

**Before committing a notebook:** *Edit → Clear all outputs* (outputs can hold tokens, data
and megabytes of logs), and never commit a notebook that contains a token.
