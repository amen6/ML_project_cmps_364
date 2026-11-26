# configs/: every setting, in one place

Code never hard-codes a path or a hyperparameter. It reads them from here:

```python
from foodkg.config import load_config, path

cfg = load_config("m1")            # dict from configs/m1.yaml
edges = path("edges")              # absolute path of a named file (from paths.yaml)
ckpt = path("m1_model", seed=0)    # placeholders filled by keyword
```

| File | What | Owner | Frozen? |
|---|---|---|---|
| [`paths.yaml`](paths.yaml) | the name and location of every file; `{repo}` = this repository, `{data}` = the Drive folder `P12-data` | 4 (everyone adds their files by PR) | names are; add new ones freely |
| [`m1.yaml`](m1.yaml) | M1: node features, R-GCN, heads, training, grid, splits, evaluation | 2 | no |
| [`m2.yaml`](m2.yaml) | M2: entity linking, candidate paths, training questions, stage 1, stage 2, final checkpoints | 3 | checkpoints filled on Sun Dec 6 |
| [`llm.yaml`](llm.yaml) | the one LLM every step and system uses | 4 | **yes, from Thu Nov 26** (only the gate-2 switch to a paid API) |
| [`eval.yaml`](eval.yaml) | system names, ablations, seeds, bootstrap, test-set sizes | 4 | no |

## Conventions

- Values from Plan.pdf are marked `[plan]`; starting values we chose are marked `[ours]`.
  When you change an `[ours]` value because validation says so, log it in
  [docs/DECISIONS.md](../docs/DECISIONS.md). Never tune on test data ([LEAKAGE.md](../docs/LEAKAGE.md)).
- **Data root:** the default is `/content/drive/MyDrive/P12-data` (Colab). Override it on a
  laptop or on Kaggle with the environment variable `FOODKG_DATA_ROOT`.
- **Adding a file:** add a name to `paths.yaml` and a section to
  [docs/DATA_CONTRACTS.md](../docs/DATA_CONTRACTS.md) in the same PR (a test checks this).
- Command-line flags may override a config value for one run (e.g. `--seed`), but the
  default always comes from here.
