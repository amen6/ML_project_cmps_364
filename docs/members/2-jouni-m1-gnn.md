# Jouni · Member 2 · M1, the graph neural network · branch `m1-gnn`

**Read this whole page once before you start.** It is your complete plan: every task, in
order, with its inputs, the code to write, the output, how to check it, and who gets it.
Using an AI agent? Tell it: *"Read AGENTS.md and docs/members/2-jouni-m1-gnn.md, then do
task G6."*

## At a glance

| | |
|---|---|
| Mission | show that message passing over ingredients predicts Arab dishes' nutrient levels and finds wrong ingredient facts better than the baselines (**RQ1**) |
| Branch / label | `m1-gnn` / `member-2` |
| Your PRs are reviewed by | **Moussa** (he uses your embeddings) |
| You review | **Jad's** PRs (you use his graph), within 24 h; and **Amen's test-set PR** (Sun Nov 29) |
| Gate duty | **Gate 3 captain** (Tue Dec 8, 8 pm) |
| Your result | RQ1: levels on the 30 measured dishes (+ CV, + FNDDS hold-out), link prediction, error detection and repair |
| Report | 4 M1: the GNN; 7 results RQ1 |
| Slides | 6–7 |
| Colab extras | `pip install -e ".[gnn,llm,dev]"` (llm brings sentence-transformers) |
| `checked_by` code | `M2` |

## Rules that apply to you (LEAKAGE.md)

- **Dish levels are labels, never edges** (rule 5): build M1's graph only from edges where
  `schema.in_gnn_graph(head, relation)` is true.
- **The 30 test dishes' levels reach no run** (rule 6): main, CV, Arab-only and every baseline.
  They live in a separate tensor that only the evaluation function reads.
- **FNDDS gram weights and food nutrient values are never inputs** (rule 10): `fndds_dishes`
  keeps ingredient ids and the four levels only.
- **No FNDDS food may be an Arab dish** (rule 15); **the FNDDS test 10% is never used for
  training or tuning** (rule 19).
- **Tuning on validation only** (rule 11): the 8-setting grid, early stopping and the repair
  threshold never look at the test dishes, the FNDDS test split or `triples_labeled.csv`.
- **Error-detection scores come out of fold** (rule 7): each triple is scored by the CV model
  that did not train on it.
- **M2 gets only the main run's seed-0 embeddings** (rule 9), never a CV fold.
- **You write test questions** (allergen and two-constraint) in the sheet only: never in your
  branch, your PRs (Moussa reviews them and must not see them), issues or the team chat.
  Talk about them only in the "P12 test set" chat (rule 20).

## Your files (only you edit them)

`src/foodkg/data/fndds.py`, `src/foodkg/graph/to_pyg.py`, `src/foodkg/m1/` (all modules),
`configs/m1.yaml`, scripts `02`, `05`, `06`, `07`, `results/m1/`, `results/figures/m1_*`.

## What others need from you (your hand-offs)

| When | What | To | Where |
|---|---|---|---|
| **Thu Nov 26, 2 pm** | FNDDS CSV + ARS file downloaded | Jad | Drive `fndds_raw_dir`, `fndds_ingredient_values` |
| Fri Nov 27 | `fndds_dishes`, `fndds_excluded` (+ match list reviewed with Jad) | Jad | Drive |
| Sun Nov 29, noon | allergen table + ~50 allergen + ~50 two-constraint questions | Amen | sheet "P12 test questions" |
| **Tue Dec 1** | first `m1_node_embeddings` (seed 0); first `m1_level_predictions` | Moussa; Amen | Drive |
| Wed Dec 2 | first `edges_repaired` (from the 5-fold runs) | Amen | Drive |
| **Fri Dec 4, 10 pm** | **final** seed-0 outputs: embeddings, `edges_repaired`, `m1_level_predictions` | Moussa, Amen | Drive |
| Sun Dec 6 | every `m1_*.json` (all seeds, baselines, eval sets) | Amen | merged |
| Sat Dec 5 | list of removed `wrong` triples and their replacements | Jad | message |

## What you need from others

| When | What | From | If late |
|---|---|---|---|
| Thu | `usda_foods` | Jad | write 02 against a fixture; run when it lands |
| Fri 6 pm | `foodkg.graph.io.load_graph` | Jad | read the toy-graph CSVs with pandas in one function; swap later |
| Sat noon | partial graph (FNDDS part) | Jad | build on the toy graph; real data Sunday |
| Sun 4 pm | graph v0 (with the Arab dishes) | Jad | keep training on the FNDDS part |
| Mon 8 pm | `triples_labeled.csv` | Jad | report error detection on corruptions first |
| Fri | `rules.csv` final (for two-constraint references) | Amen | write the questions; the converter computes references later |

---

## Setup (Thu morning, 30 minutes)

```bash
git checkout main && git pull
git checkout -b m1-gnn && git push -u origin m1-gnn
```
Laptop setup: [GIT_WORKFLOW §1](../GIT_WORKFLOW.md#1-one-time-setup). Colab: §2 with
`BRANCH = "m1-gnn"`. Every setting this page uses is in `configs/m1.yaml` (your file),
including `link_loss_weight`, `may_contain_top_k` and `may_contain_min_prob`. Change a value
only when validation says so, and log it in `docs/DECISIONS.md`.

---

## Phase 1: Thu Nov 26 – Sun Nov 29 (gate 1)

### G1 · Thu by 2 pm · Downloads
**Issue:** `Download FNDDS 2021-2023 (CSV) and the ARS ingredient values into P12-data/raw (Thu)`

```python
%cd /content/drive/MyDrive/P12-data/raw
!wget -q https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip
!unzip -q FoodData_Central_survey_food_csv_2024-10-31.zip -d fndds_2021_2023
!rm FoodData_Central_survey_food_csv_2024-10-31.zip
!mkdir -p fndds_ars
!wget -q -O fndds_ars/ingredient_nutrient_values.xlsx "https://www.ars.usda.gov/ARSUserFiles/80400530/apps/2021-2023%20FNDDS%20At%20A%20Glance%20-%20Ingredient%20Nutrient%20Values.xlsx"
!ls fndds_2021_2023/*/          # food.csv, input_food.csv, survey_fndds_food.csv, ...
```
Post *"FNDDS + ARS are in P12-data/raw"* (Jad needs them for `usda_foods`).

### G2 · Thu–Fri · FNDDS as M1's labeled dish set
**Issue:** `02_prepare_recipes.py: fndds_dishes.parquet + fndds_excluded.csv (FNDDS 2021-2023)`
The script docstring is the spec; [DECISIONS D16](../DECISIONS.md) the rules. Write
`src/foodkg/data/fndds.py`:

```python
def read_tables(raw_dir: Path) -> dict[str, pd.DataFrame]
    # food, survey_fndds_food, input_food, food_nutrient, nutrient, wweia_food_category
    # (find each with raw_dir.rglob; print the header of each once)
def ingredient_lists(t, usda_ndbs: set[int]) -> dict[int, tuple[list[int], int]]
    # food_code -> (sorted unique NDB numbers, number of dropped ingredient codes)
def food_levels(t) -> pd.DataFrame
    # food_code, fat_level, saturated_fat_level, sugars_level, salt_level
def exclusions(t, lists, aliases, arab_dishes, min_ingredients) -> pd.DataFrame
    # food_code, description, reason (beverage / few_ingredients / arab_dish_match), detail
def split(food_codes: list[int], seed: int, val: float, test: float) -> dict[int, str]
    # train / val / test, 80/10/10
def build(raw_dir, usda_foods, aliases, arab_dishes, cfg) -> tuple[pd.DataFrame, pd.DataFrame]
```

- **Tables:** `survey_fndds_food` links `fdc_id` ↔ `food_code` and `wweia_category_code`;
  `input_food` (per food `fdc_id`): `sr_code` is the ingredient code. If a column name differs
  from these, adapt it and write the real name in the docstring.
- **Ingredients:** an `sr_code` that is an 8-digit FNDDS food code ("as ingredient") is
  replaced by that food's own ingredients, recursively (reuse `foodkg.data.calc.expand` with
  `Line(grams=1, sub_recipe=code)` or a small recursive function; only the keys are kept).
  Drop single-nutrient / composite codes and codes with no row in `usda_foods`; count them in
  `n_dropped_ingredients`.
- **Levels:** the food's own values in `food_nutrient` (select by `nutrient.nutrient_nbr`
  with `usda.NUTRIENTS`: 204, 606, 269, 307) through `levels.level_of`; salt from sodium with
  `levels.sodium_mg_to_salt_g`. Missing → empty level, never a guess.
- **Drops** (one row each in `fndds_excluded`):
  - `beverage`: WWEIA category code in 1002–1008, 1202–1208, 1402–1404 (milks and dairy
    drinks), 7002–7804 (all beverages, alcohol, water), 9402–9406 (infant formulas). Print the
    count: it should be close to **605** (the FNDDS documentation). If not, look at
    `wweia_food_category.csv`, adjust, and write the final list in the docstring.
  - `few_ingredients`: fewer than `fndds_min_ingredients` (2) after expansion.
  - `arab_dish_match`: the description contains an `en` or `translit` alias of **any** Arab
    dish as whole words, case-insensitive (`detail` = the alias). Review the list with Jad.
- **Split** by food code with `split_seed` (42): 80/10/10 → `split` column.
- **Never** keep gram weights or the food's nutrient values as columns (rule 10).
- Output columns: [DATA_CONTRACTS §4](../DATA_CONTRACTS.md#4-processed-files-dataprocessed).
  Print the level counts per split and nutrient.

Tests: `tests/test_fndds.py` on a five-food fixture made in code (a food with an "as
ingredient" code, a beverage, a single-ingredient food, an Arab-dish match, a normal dish).
Run `python scripts/02_prepare_recipes.py`; check about 5,432 foods read, ~605 beverages
dropped; the kept count printed. PR (reviewer Moussa), paste the `arab_dish_match` list and
Jad's approval of it.

### G3 · Thu–Fri · Your recipe quarter
**Issue:** `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`
Type **photos 8–14** (recipes 29–55; skip 32 and 50) in "P12 recipes", then check **Moussa's
photos 15–22** line by line (`checked_by = M2`). How: [DATA_CONTRACTS §3](../DATA_CONTRACTS.md#3-raw-downloads-dataraw).

### G4 · Fri–Sat · Node features
**Issue:** `05_node_features.py: e5-small embeddings for every node`
For every row of `nodes` (partial graph first, graph v0 on Sunday):
- text = `"passage: " + name` (`feature_prefix` in `m1.yaml`; English name, e.g. `fat high`,
  `sesame`, `Falafel`), encoded with `intfloat/multilingual-e5-small` through
  sentence-transformers (`normalize_embeddings=True`, batch 256) → `x` [N, 384];
- `usda` [N, 4]: for ingredient nodes, `log1p` of fat, saturated fat, sugars, salt per 100 g
  from `usda_foods` (missing → 0); zeros for every other node.
- Save `torch.save({"node_ids", "x", "usda", "encoder"}, path("node_features"))`.
The MLP baseline gets exactly the same inputs. Takes about a minute on a T4.

### G5 · Fri–Sat · The PyG graph
**Issue:** `to_pyg.py: PyG graph with reverse edges and masks (dish levels are labels only)`
`src/foodkg/graph/to_pyg.py`:

```python
REL = ["contains", "has_level", "in_group", "rev_contains", "rev_has_level", "rev_in_group"]

@dataclass
class M1Data:
    data: "torch_geometric.data.Data"     # x [N, 388] (= 384 + 4), edge_index [2, E], edge_type [E]
    node_ids: list[str]
    index: dict[str, int]
    dish: torch.Tensor                    # node indices of all dishes (FNDDS + Arab)
    y: torch.Tensor                       # [num_dishes, 4] in {0,1,2}, -1 = missing; Arab TEST rows are always -1
    masks: dict[str, torch.Tensor]        # over dishes: fndds_train, fndds_val, fndds_test, arab_train, arab_val
    contains: torch.Tensor                # [2, C] (dish, ingredient) index pairs of every contains edge, with edge_ids
    contains_edge_ids: list[str]

def build(graph, features, split, fndds_dishes, cfg, *, hide_edges: set[str] = frozenset(),
          hide_label_dishes: set[str] = frozenset(), drop_fndds: bool = False) -> M1Data
def arab_test_labels(graph, split) -> tuple[torch.Tensor, torch.Tensor]
    # (dish indices, labels) of the 30 test dishes: ONLY metrics code calls this
```

- Edges: only `in_gnn_graph(head, relation)` rows with status ≠ `removed`, plus a reverse edge
  for each (types 3–5). `hide_edges` (edge ids) are left out **with their reverses** (link
  hold-out, CV folds). Nodes without GNN edges (conditions) are still indexed.
- Labels from dish `has_level` edges (they never become edges): FNDDS from `fndds`, Arab
  training dishes from `aub`/`calc`. **Arab test dishes: -1.** `hide_label_dishes` sets more
  rows to -1 (CV folds).
- Masks: FNDDS by `fndds_dishes.split`; Arab: `val_arab_dishes` (10) of the 71 training
  dishes chosen with `split_seed` → `arab_val`, the rest `arab_train`.
- `drop_fndds=True` removes FNDDS dishes and their edges (the Arab-only run).

Tests (`tests/test_to_pyg.py`, start with `torch = pytest.importorskip("torch")`, on the toy
graph): no dish `has_level` edge in `edge_index`; a hidden edge and its reverse are both gone;
test-dish rows of `y` are -1; edge types 0–5 only.

### G6 · Sat–Sun · Baselines first, then the R-GCN
**Issue:** `Baselines (most-frequent, MLP) + first R-GCN training with --resume`
`src/foodkg/m1/`:

```python
# model.py
class RGCNEncoder(nn.Module):   # RGCNConv(388 -> hidden), ReLU, dropout, (layers - 1) x RGCNConv(hidden -> hidden); 6 relations
class LevelHead(nn.Module):     # Linear(hidden, hidden) -> ReLU -> Linear(hidden, 12) -> view(-1, 4, 3)
class DistMultHead(nn.Module):  # one relation vector r (hidden); score(h_d, h_i) = (h_d * r * h_i).sum(-1)
class M1(nn.Module):            # encoder + both heads; forward(data) -> h
# baselines.py
def most_frequent(y_train) -> per-nutrient majority class
class MLPBaseline(nn.Module):   # dish input = mean of its ingredients' [x; usda]; 2 layers; same LevelHead output
class DistMultOnly(nn.Module):  # learned node embeddings (Linear from features), no message passing; link head only
def calculator_levels(calc_values, published) -> per-dish levels of the 20 calculator_only rows
# train.py
def run(cfg, m1data, *, model: str, seed: int, out_dir: Path, resume: bool) -> dict
# metrics.py
def level_metrics(y_true, y_pred) -> {"accuracy", "macro_f1", "n_labels", "class_counts"}   # per nutrient
def filtered_ranks(scores_fn, held_out, known) -> MRR, Hits@10
def auc(scores, labels)
```

**Training** (`train.run`, full batch, one forward per epoch):
- level loss = per nutrient, class-weighted cross-entropy (inverse class frequency on the
  training labels; `ignore_index = -1`), averaged as `(1 - w) · FNDDS-train + w · Arab-train`
  with `w = arab_loss_weight` (0.2; FNDDS only if no Arab dishes);
- link loss = binary cross-entropy of DistMult on training `contains` pairs vs
  `negatives_per_edge` (5) random ingredients per pair, resampled every epoch;
- total = level loss + `link_loss_weight` × link loss; Adam, `lr`;
- early stopping on **validation macro-F1** (mean over nutrients, FNDDS val + Arab val),
  patience 20, at most 200 epochs; keep the best weights;
- checkpoint every 10 epochs to `path("m1_model", seed=…)` (`state_dict`, `optimizer`,
  `epoch`, `config`); `--resume` continues ([COLAB.md §3](../COLAB.md#3-rules-that-save-you-from-losing-work));
- set the seeds of `random`, `numpy`, `torch`, `torch.cuda` from `--seed`.

`scripts/06_train_m1.py --model {most_frequent,mlp,distmult,rgcn} --mode {main,cv,arab_only}
[--fold k] --seed s [--resume]`. Each run appends one object per evaluation set to
`results/m1/m1_levels.json` (a JSON list; format in DATA_CONTRACTS §8, **always with the
most-frequent numbers on the same set**), and links/errors to `m1_links.json` /
`m1_errors.json`. Accuracy and macro-F1 per nutrient; macro-F1 over the classes present in
the true labels; sugars on `arab_test` is single-class: accuracy only (`eval.yaml`).

**Sunday's first run:** FNDDS part only: `--model most_frequent`, `--model mlp`, then
`--model rgcn --mode main --seed 0`; check `--resume` by stopping and restarting. Tests: a
2-epoch run on the toy graph lowers the loss; save → resume gives the same weights.

### G7 · Fri–Sun · Allergen table and your test questions
**Issue:** `Test set: ~50 allergen + ~50 two-constraint questions and the hand-read allergen table of the 30 test dishes`
Read [VERDICT_GUIDE.md](../VERDICT_GUIDE.md) first. In the sheet **"P12 test questions"**
(Amen shares it with you only):
1. Tab `allergen_table`: for each of the 30 test dishes × 12 groups (not sulphites, lupin):
   `dish_slug, allergen, verdict, evidence, notes`, read **by hand** from the LU list in
   F1000Research 2020 Table 1. 360 rows: fill each dish in one go.
2. Tab `questions`, ~50 `allergen` and ~50 `two_constraint` questions, about 25 of them in
   Arabic: `qid` (`q101`–`q200`; Amen uses `q001`–`q100`), `question`, `lang`, `type`, `dish`
   (`dish:arab:<slug>`), `condition`, `allergen`. The converter computes the references; you
   check them. Balance: no verdict above 60% within a type.
3. Cross-check Amen's ~100 questions; he checks yours. Hand over by **Sun noon**; review his
   test-set PR at 6 pm (all 200 + consistency + unanswerable + `allergen_table.csv`).

---

## Phase 2: Mon Nov 30 – Thu Dec 3 (gate 2)

### G8 · Mon–Tue · The joint graph and the grid
**Issue:** `M1 on joint graph with 8-setting grid, USDA features, Arab loss weight`
On graph v0 (FNDDS + 101 Arab dishes): the 8 settings of `grid` in `m1.yaml` (hidden 64/128 ×
layers 1/2 × lr 1e-3/3e-4), seed 0, picked by **validation** macro-F1. Write the chosen
setting into `m1.yaml` (top-level `hidden`, `layers`, `lr`) and log the grid in
`docs/DECISIONS.md` (one row) in your PR.

### G9 · Tue Dec 1 · First outputs for Moussa and Amen
**Issue:** `First node_embeddings.pt to Member 3`
From the main run, seed 0: `m1_node_embeddings` (`{"node_ids", "emb"}`, the encoder output
for every node) and `m1_level_predictions` rows with `model = main_seed0` for all 101 Arab
dishes (`p_low, p_medium, p_high` from the softmax). Post both paths.

### G10 · Tue · Link prediction
**Issue:** `Link prediction: MRR and Hits@10 vs DistMult alone`
Hide 20% of Arab `contains` edges (`link_holdout_fraction`, `split_seed`) **with their
reverses** (`hide_edges`); train; for each hidden `(dish, ingredient)` rank the true
ingredient among all ingredients, filtering the dish's other true ingredients (filtered MRR,
Hits@10). Same for `--model distmult`. Write `m1_links.json`.

### G11 · Tue–Wed · Five folds: error detection and CV levels
**Issue:** `Error detection with 5 folds (m1_triple_scores.csv) + CV level predictions`
`src/foodkg/m1/folds.py` (DECISIONS R8, D15):
- **Triple folds:** every LLM-extracted Arab `contains` edge (all 101 dishes) gets a fold 0–4,
  assigned *within each dish* (a dish keeps ~80% of its ingredients in every run).
- **Level folds:** the 71 training dishes get a fold 0–4 (test dishes never: always hidden).
- **Corruptions:** in fold k's triples, replace 10% (`corruption_fraction`) of the
  ingredients, half with a random ingredient and half with the most similar one by name
  embedding; these are labeled "wrong" for the AUC and the threshold.
Run `--mode cv --fold k` for k = 0..4: hide fold k's triples (`hide_edges`) and fold k's
training-dish labels (`hide_label_dishes`); then score fold k's triples and corruptions with
the link head. Write `m1_triple_scores.csv` (`edge_id, fold, score`), the CV level
predictions (`model = cv_fold<k>`), AUC on corruptions, and (when Jad's labels are in) AUC on
`triples_labeled.csv` in `m1_errors.json`.

### G12 · Wed · Repair the graph
**Issue:** `07_detect_repair.py: edges_repaired.csv, may_contain, m1_level_predictions.csv`
`src/foodkg/m1/repair.py`, `scripts/07_detect_repair.py`:
1. **Threshold** τ = the score that maximises F1 for finding the corruptions (out-of-fold).
   Write it into `m1.yaml` (`repair_threshold`).
2. Every extracted Arab triple with out-of-fold score < τ → `status = removed` (never delete
   a row).
3. **Replacement:** for a removed triple, score the mention's other USDA candidates (from
   `usda_links.candidates`) with the same fold model; the best one ≥ τ is added as `contains`,
   `source = m1`, `status = predicted`, evidence = the original mention.
4. **may_contain:** with the main seed-0 model, for each Arab dish, the allergen-bearing
   ingredients (those with an `in_group` edge) it does not contain, scored; keep the top
   `may_contain_top_k` with sigmoid(score) ≥ `may_contain_min_prob` → `may_contain`,
   `source = m1`, `status = predicted`.
5. Write `edges_repaired` (all rows of `edges` + changes + new rows; columns as `edges`) and
   `m1_level_predictions`. Print counts: removed, replaced, may_contain. Post to Amen.

### G13 · Thu · Calculator baseline
**Issue:** `Calculator baseline numbers on the 20 test dishes vs LU measurements`
`baselines.calculator_levels`: the `calculator_only` rows of `calc_values` → levels with
`levels.level_of` (salt from sodium) → compare with the LU levels of the same 20 dishes →
`m1_levels.json` entry with `"model": "calculator", "eval": "calculator"`. Add M1's numbers on
the same 20 dishes next to it.

---

## Phase 3: Fri Dec 4 – Tue Dec 8 (gate 3)

### G14 · Fri Dec 4, 10 pm · Final seed-0 outputs
**Issue:** `Final M1 outputs (seed 0) to Member 4 by Fri Dec 4`
With the chosen setting: the main run seed 0, the 5 CV runs, then script 07 →
final `m1_node_embeddings` (seed 0), `edges_repaired`, `m1_level_predictions`. Post: *"final
M1 outputs are on Drive"*. Moussa trains stage 2 on these; Amen runs every system on them.
**Don't change them after this** (if a bug forces it, tell Moussa and Amen at once).

### G15 · Sat–Sun · Every run for RQ1
**Issue:** `Final M1 + baselines, seeds 0-2, with and without FNDDS, on the three level sets`
Seeds 0, 1, 2 for: `rgcn` main (with FNDDS), `rgcn --mode arab_only` (without FNDDS),
`mlp`, `distmult` (links), `most_frequent`; evaluated on `arab_test`, `arab_cv`, `fndds_test`
(arab_only: no fndds_test). Merge all `m1_*.json` by **Sun Dec 6**. Kaggle's GPU hours are the
backup machine ([COLAB.md §4](../COLAB.md#4-gpu-notes)).

### G16 · Mon · Errors caught and fixed
**Issue:** `Count real extraction errors caught and fixed; CV levels; M1 vs USDA calculator`
On `triples_labeled.csv`: AUC of the out-of-fold scores (label `wrong` = positive); **caught** =
`wrong` triples M1 removed; **false alarms** = `correct` triples it removed. Send Jad the list
of removed `wrong` triples with M1's replacements: he marks each replacement right or wrong
(rule 12), and **fixed** = the right ones. Write all into `m1_errors.json`.

### G17 · Mon–Tue · RQ1 tables and figures
**Issue:** `RQ1 tables and figures`
Amen's `12_make_tables.py` renders your JSON files into the tables; check them. Make two
figures with `src/foodkg/m1/figures.py` into `figures_dir` (PNG, < 300 KB each): per-nutrient
macro-F1 of each model on the three sets with the most-frequent line; the confusion matrix of
M1 on the 30 test dishes for fat and salt.

### G18 · Tue by 2 pm · 55 ratings
**Issue:** `Rate 55 traceability answers (each member)` (sheet "P12 ratings").

### G19 · Tue Dec 8 · Gate 3 captain
**Issue:** `Gate 3 captain: regenerate every table in a fresh Colab, pytest, tag gate3-results`
At 6 pm Amen's tables are merged. New Colab session (no old files): clone `main`, `pytest -q`,
`python scripts/12_make_tables.py`; `git status` must show **no change** in `results/tables/`
(the tables are reproduced exactly). Then tag `gate3-results`
([GIT_WORKFLOW §11](../GIT_WORKFLOW.md#11-tags-gate-captains-only)) and run the 8 pm call.

---

## Phase 4: report and slides (Wed Dec 9 – Mon Dec 14)

- **4 M1: the GNN** (1.5 pages): the graph M1 sees (which edges, why dish levels are labels),
  node features, R-GCN + level head + DistMult head in plain words (the "town" analogy of
  PROJECT.md), training (loss, weights, early stopping), the 5 folds, repair.
- **7 Results, RQ1**: levels table (accuracy and macro-F1 next to most-frequent, three sets,
  mean ± spread over seeds), calculator comparison, link prediction vs DistMult alone, error
  detection (AUC on corruptions and on real labels; caught, fixed, false alarms), the two
  figures. Say plainly where M1 does not beat a baseline.
- **Slides 6–7**: M1 in one picture; the RQ1 headline numbers.
- Fri Dec 11: review Moussa's sections (related work, M2, RQ2).

## Team tasks you share with everyone

- `Transcribe and check a quarter of the AUB book recipes (Thu Nov 26 - Fri Nov 27)`: see phase 1.
- `Run your review partner's scripts once from a fresh Colab session (backup)`: by Thu Dec 3,
  run Jad's `04_build_graph.py` (graph v0 from the Drive inputs) from a clean session, so two people know how to run every step. Report
  anything that only works on their machine as an issue.
- `Rate 55 traceability answers (each member)`: Tue Dec 8 by 2 pm.
- `Draft report sections (each owner)`: Thu Dec 10. `Review another member's section; rehearse`:
  review Moussa's sections on Fri Dec 11; rehearsal Sun Dec 13.

## Reviewing Jad's PRs (what to look for)

`edges.csv` columns and ids match DATA_CONTRACTS §5; every Arab `contains` edge is `llm` /
`extracted` with evidence; test dishes' `contains` edges come only from their LU list; no
`calculator_only` value appears as an edge; `validate_edge` passes; `load_graph` works on
the toy graph (run its test).
