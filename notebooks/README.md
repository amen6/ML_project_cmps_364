# notebooks/: thin Colab launchers

Notebooks here only **set up a session and run scripts**. No logic lives in a notebook: it
cannot be reviewed, tested or reused. If you write a useful function in a notebook, move it
to `src/foodkg/` in your next PR.

Suggested notebooks (one per owner, create them when you need them):

| Notebook | Runs | Owner |
|---|---|---|
| `jad_data.ipynb` (written) | 03, 03b, 04, 04b, the demo (J12–J28) | Jad (1); parts 7–10 run by Amen (D39) |
| `jouni_m1.ipynb` | 02, 05, 06, 07 | Jouni (2) |
| `moussa_m2.ipynb` | 08, 09, 10 | Moussa (3) |
| `amen_systems_eval.ipynb` | 00, the LLM check, 11, 12 | Amen (4) |

Every notebook starts with the setup cells in [docs/COLAB.md](../docs/COLAB.md), then calls
scripts with `!python scripts/NN_name.py --seed 0`.

**Before committing a notebook:** *Edit → Clear all outputs* (outputs can hold tokens, data
and megabytes of logs), and never commit a notebook that contains a token.
