# foodkg.m1: M1, the graph neural network (Member 2)

One R-GCN encoder with two heads:
- a **level head** predicts each dish's four nutrient levels (low/medium/high) from its ingredients;
- a **DistMult link head** scores `contains` triples, to remove wrong ones and propose missing ones.

Plain-language explanation and the research question it answers (RQ1): [docs/PROJECT.md](../../../docs/PROJECT.md#m1-the-gnn-member-2).
Settings: [`configs/m1.yaml`](../../../configs/m1.yaml).

| Module | Does |
|---|---|
| `features.py` (done) | node features for script 05: `"passage: " + name` through multilingual-e5-small (384) and log1p USDA fat, saturated fat, sugars, salt for ingredient nodes (4); tests in `tests/test_to_pyg.py` |
| `model.py` (done) | `RGCNEncoder` (2 × `RGCNConv`, hidden 128, ReLU, dropout 0.2), `LevelHead` (MLP → 4 × 3 logits), `DistMultHead` (score = sum(head × relation × tail)) |
| `baselines.py` (done) | most-frequent level; **MLP** on the mean of the ingredients' features (same inputs, no graph); **DistMult alone** (no GNN layers). The **USDA calculator** baseline comes from `calc_values` (script 03b, `foodkg/data/calc.py`) |
| `folds.py` (done) | the 5 folds: error-detection folds over each Arab dish's extracted triples (all 101 dishes), level folds over the 71 training dishes only (DECISIONS R8, D15); corruption injection (10% swapped for random and for similar ingredients) |
| `train.py` (done) | training loop: Adam, class-weighted cross-entropy per nutrient with missing labels masked, Arab dishes ~20% of the level loss, 5 random-ingredient negatives per edge, early stopping on validation macro-F1, checkpoint every 10 epochs, `--resume` |
| `metrics.py` (done) | accuracy and macro-F1 per nutrient (over the classes present), class counts, filtered MRR and Hits@10, AUC |
| `grid.py` (done) | G8: the 8 settings of `grid` in `m1.yaml` (hidden × layers × lr), seed 0, picked by **validation** macro-F1 (ties: first in grid order); writes `hidden`, `layers`, `lr` into `m1.yaml` and prints the `docs/DECISIONS.md` row; tests in `tests/test_m1_grid.py` |
| `figures.py` (done) | G17: the two RQ1 figures (`m1_macro_f1.png`: per-nutrient macro-F1 of each model on the three level sets, mean ± SD over seeds, most-frequent as a dashed line; `m1_confusion.png`: M1 `main_seed0` on the 30 test dishes, fat and salt) into `figures_dir`, PNG under 300 KB; matplotlib is imported only inside the plot functions; tests in `tests/test_m1_figures.py` |
| `repair.py` (done) | threshold = best F1 on corruptions; mark low triples `removed`; add strong replacements (`predicted`) and top missing ingredients (`may_contain`); write predicted levels |

Scripts: `05_node_features.py`, `06_train_m1.py`, `07_detect_repair.py`.
Tests: `tests/test_to_pyg.py`, `tests/test_m1_train.py`, `tests/test_m1_metrics.py`, `tests/test_m1_folds.py`, `tests/test_m1_repair.py`, `tests/test_m1_grid.py`, `tests/test_m1_figures.py` (toy graph via `tests/m1_toy.py`).

## Runs you will make

| Run | Command | Used for |
|---|---|---|
| baselines | `06_train_m1.py --model most_frequent / mlp / distmult` | RQ1 comparisons (run these **first**) |
| grid | `06_train_m1.py --mode grid --seed 0` | G8: choose hidden, layers, lr on validation (before main; commit `m1.yaml`) |
| main | `06_train_m1.py --mode main --seed k` (k = 0, 1, 2) | levels on the 30 test dishes and the FNDDS hold-out, link prediction, **the embeddings M2 uses (seed 0)**, the system's predicted levels |
| CV | `06_train_m1.py --mode cv --fold f` (f = 0..4) | out-of-fold triple scores (error detection) and cross-validated levels over the 71 training dishes |
| Arab only | `06_train_m1.py --mode arab_only` | "how much does FNDDS help?" |
| figures | `06b_m1_figures.py` | G17: the two RQ1 figures (after the final 06 runs; commit `results/figures/`) |

## Watch out (leakage, docs/LEAKAGE.md)

- Dish levels are **labels, never edges** (`schema.in_gnn_graph`).
- Test-dish levels are hidden in **every** run, CV included. Validation = 10% of FNDDS + 10 Arab
  training dishes; the FNDDS test 10% is never used for training or tuning.
- The 30 test dishes are 89% majority class: always report accuracy **and** macro-F1 next to
  most-frequent, and sugars on the Arab test as single-class (DECISIONS D8).
- Tune (the 8-setting grid, the threshold) on validation and corruptions only, never on
  `triples_labeled` or test dishes.
- Give M2 **only** `m1_node_embeddings` from the main run, seed 0; never a CV fold.
- If M1 does not beat the MLP on Arab dishes, report it honestly: it measures how far learning
  from USDA foods transfers. Error detection still uses the GNN.

Tests to add (skip without torch: `pytest.importorskip("torch")`): the PyG graph has no dish
`has_level` edges; held-out edges and their reverses are gone; a 2-epoch run on the toy
graph lowers the loss; a checkpoint saved and resumed gives the same weights.
