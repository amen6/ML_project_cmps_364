# scripts/: one script per pipeline step

Run from the **repository root**, in number order, e.g.:

```bash
python scripts/00_check_env.py
python scripts/04_build_graph.py --seed 0
python scripts/06_train_m1.py --model rgcn --mode main --seed 0
python scripts/11_run_systems.py --system ours --seed 0
```

Scripts 00–07 are written (03, 03b and 04b by Member 1; 04 by Member 2 for Member 1, D30); the others may still be stubs: its docstring says exactly what it reads,
writes and must watch out for; its owner replaces the body of `main()` following their
playbook ([docs/members/](../docs/members/README.md)). Script 03b's
calculation is already written and tested in `src/foodkg/data/calc.py`; only the wiring is left. Run any script with
`--help` to see its options.

| # | Script | Owner | Reads (path names) | Writes (path names) | Due |
|---|---|---|---|---|---|
| 00 | `00_check_env.py` | 4 | configs | nothing (prints a report) | **ready** |
| 01 | `01_prepare_usda.py` | 1 | `usda_raw_dir`, `fndds_raw_dir`, `fndds_ingredient_values` | `usda_foods` | Thu Nov 26 |
| 02 | `02_prepare_recipes.py` | 2 | `fndds_raw_dir`, `usda_foods`, `aliases`, `arab_dishes` | `fndds_dishes`, `fndds_excluded` | Fri Nov 27 |
| 03 | `03_extract_arab.py` | 1 | `arab_recipes`, `arab_dishes`, `book_dishes`, `usda_foods` | `arab_extracted`, `usda_links` | gate 1, then frozen |
| 03b | `03b_calc_values.py` | 1 | `arab_recipes`, `usda_links`, `calc_link_overrides`, `usda_foods`, `arab_dish_nutrients` | `calc_values` | gate 1 |
| 04 | `04_build_graph.py` | 1 | manual CSVs, `split`, 01–03b outputs | `nodes`, `edges`, `graph_stats`, `passages` (`--passages-only`: the passages alone, from `arab_recipes` and `calc_values`, without touching the frozen graph v0) | gate 1 |
| 04b | `04b_triples_sheet.py` | 1 | `nodes`, `edges`, `usda_links`; `m1_errors_json` (J27) | the rows of "P12 triples" (`--out`) and of the second labeler's sheet (`--double-out`); the two exports → `triples_labeled` (`--first`, `--second`), checked (`--check`); M1's replacements to mark (`--replacements-out`, `--replacements-check`) | phase 2 |
| 05 | `05_node_features.py` | 2 | `nodes`, `usda_foods` | `node_features` | gate 1 |
| 06 | `06_train_m1.py` | 2 | `nodes`, `edges`, `node_features`, `split` | `m1_model`, `m1_node_embeddings`, `m1_cv_dir`, `m1_*_json` | gates 1–3 |
| 06b | `06b_m1_figures.py` | 2 | `m1_levels_json`, `m1_level_predictions`, `edges`, `split` | `figures_dir`: `m1_macro_f1.png`, `m1_confusion.png` | gate 3 |
| 07 | `07_detect_repair.py` | 2 | `edges`, CV runs, main seed 0 | `m1_triple_scores`, `edges_repaired`, `m1_level_predictions` | gates 2–3 |
| 08 | `08_gen_m2_data.py` | 3 | `nodes` + `edges_repaired` (or `edges`, `--graph v0`), `split`, `aliases`, `arab_dishes`, LLM (T4) | `m2_train`, `m2_val` | **ready** |
| 09 | `09_train_m2.py` | 3 | `m2_train`, `m2_val`, `m1_node_embeddings` (seed 0) | `m2_encoder` (stage 1: **ready**), `m2_fusion` (stage 2: **ready**); prints Recall@5 on `m2_val` | gates 2–3 |
| 10 | `10_eval_retrieval.py` | 3 | `m2_val` or `test_questions`, `nodes` + `edges_repaired`, M2 | prints Recall@5; `retrieval_run` (test questions only, after the final checkpoints); `--misses 20`: `retrieval_misses` (S16) | **ready** |
| 11 | `11_run_systems.py` | 4 | test sets (or `dev_questions`), graph, M1 predictions, M2, LLM | `run_file` | gates 2–3 |
| 12 | `12_make_tables.py` | 4 | all result files | `tables_dir` | gate 3 |

Path names are defined in `configs/paths.yaml` and described in
[docs/DATA_CONTRACTS.md](../docs/DATA_CONTRACTS.md).

## How to write a script

```python
"""06: ... (keep the docstring: owner, inputs, outputs, notes)"""
import argparse

from foodkg.config import load_config, path
from foodkg.m1 import train            # logic lives in the package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config("m1")
    train.run(cfg, edges=path("edges"), out_dir=path("m1_dir", seed=args.seed, mkdir=True),
              seed=args.seed)


if __name__ == "__main__":
    main()
```

- No logic in scripts beyond wiring: functions go in `src/foodkg/` where they can be tested.
- Inputs and outputs through `foodkg.config.path`; never type a path.
- Print what you wrote and how many rows, so a gate-day run is easy to check.
- Long jobs: checkpoint to Drive and support `--resume` (docs/COLAB.md).
